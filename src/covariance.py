"""WikiText-2 MLP key covariance estimation, eigendecomposition, and P_beta / P_low operators."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


@dataclass
class LayerSpectrum:
    """Eigendecomposition of symmetrized MLP input-key covariance C for one layer.

    Eigenvalues are sorted ascending: eigvals[0] <= ... <= eigvals[-1].
    Columns of eigvecs are the corresponding orthonormal eigenvectors.
    """

    layer: int
    eigvals: torch.Tensor  # (d_in,) float32, ascending
    eigvecs: torch.Tensor  # (d_in, d_in) float32, orthonormal columns
    mean_diag: float

    @property
    def dim(self) -> int:
        return int(self.eigvals.shape[0])

    def build_p_beta(
        self,
        beta: float,
        ridge_lambda: float = 1e-1,
        normalize: bool = True,
        device: torch.device | None = None,
    ) -> torch.Tensor | None:
        """Build P_beta = (C + reg * I)^{-beta}, optionally normalized by mean diagonal.

        Returns None when beta == 0.0 (identity operator, unconstrained LoRA).
        """
        if beta == 0.0:
            return None
        reg = ridge_lambda * max(self.mean_diag, 1e-6)
        shifted = (self.eigvals + reg).clamp_min(1e-8)
        weights = shifted.pow(-beta)
        p_mat = (self.eigvecs * weights.unsqueeze(0)) @ self.eigvecs.T
        if normalize:
            scale = float(torch.diag(p_mat).mean().item())
            p_mat = p_mat / max(scale, 1e-8)
        if device is not None:
            p_mat = p_mat.to(device)
        return p_mat

    def bottom_eigvecs(self, q: float) -> torch.Tensor:
        """Return V_low of shape (d_in, k) spanning the bottom q fraction of eigenvalues."""
        if not (0.0 < q <= 1.0):
            raise ValueError(f"q must be in (0, 1], got {q}")
        k = max(1, min(self.dim, int(round(q * self.dim))))
        return self.eigvecs[:, :k]

    def top_eigvecs(self, q: float) -> torch.Tensor:
        """Return V_top of shape (d_in, k) spanning the top q fraction of eigenvalues."""
        if not (0.0 < q <= 1.0):
            raise ValueError(f"q must be in (0, 1], got {q}")
        k = max(1, min(self.dim, int(round(q * self.dim))))
        return self.eigvecs[:, self.dim - k :]


def eigendecompose_covariance(
    cov: torch.Tensor,
    layer: int,
    use_float64: bool = False,
) -> LayerSpectrum:
    """Compute symmetric eigendecomposition of C = E[k k^T]."""
    dtype = torch.float64 if use_float64 else torch.float32
    c = cov.to(dtype=dtype, device="cpu")
    c = 0.5 * (c + c.T)
    mean_diag = float(torch.diag(c).mean().item())
    eigvals, eigvecs = torch.linalg.eigh(c)
    return LayerSpectrum(
        layer=layer,
        eigvals=eigvals.clamp_min(0.0).to(torch.float32),
        eigvecs=eigvecs.to(torch.float32),
        mean_diag=mean_diag,
    )


@torch.no_grad()
def compute_or_load_covariances(
    model,
    tokenizer,
    layers: Sequence[int],
    device: torch.device,
    cache_dir: Path,
    n_tokens: int = 10_000,
    seq_len: int = 256,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
) -> dict[int, torch.Tensor]:
    """Load cached cov_layer_{l}.pt matrices or compute C = E[k k^T] over clean WikiText-2."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_paths = {l: cache_dir / f"cov_layer_{l}.pt" for l in layers}

    if all(p.exists() for p in cached_paths.values()):
        return {l: torch.load(p, map_location="cpu", weights_only=True) for l, p in cached_paths.items()}

    ds = load_dataset(dataset_name, dataset_config, split="train")
    texts = [row["text"] for row in ds if row["text"].strip()]

    d_ff = model.model.layers[layers[0]].mlp.down_proj.in_features
    acc: dict[int, torch.Tensor] = {l: torch.zeros((d_ff, d_ff), dtype=torch.float64) for l in layers}
    total_tokens = 0
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module, inp, _output):
            k = inp[0].detach().float().reshape(-1, d_ff).cpu().to(torch.float64)
            acc[layer_idx].addmm_(k.T, k)

        return hook

    for l in layers:
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(l)))

    try:
        pbar = tqdm(total=n_tokens, desc="Computing WikiText-2 MLP key covariance")
        for text in texts:
            if total_tokens >= n_tokens:
                break
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=seq_len,
                add_special_tokens=True,
            ).to(device)
            n_tok = int(enc["input_ids"].shape[1])
            if n_tok < 8:
                continue
            model(**enc, use_cache=False)
            total_tokens += n_tok
            pbar.update(n_tok)
        pbar.close()
    finally:
        for h in handles:
            h.remove()

    covs: dict[int, torch.Tensor] = {}
    for l in layers:
        cov = (acc[l] / max(total_tokens, 1)).to(torch.float32)
        torch.save(cov, cached_paths[l])
        covs[l] = cov
    return covs


def load_or_compute_spectra(
    covs: dict[int, torch.Tensor],
    cache_dir: Path | None = None,
    use_float64: bool = False,
) -> dict[int, LayerSpectrum]:
    """Eigendecompose per-layer covariances with optional disk caching."""
    spectra: dict[int, LayerSpectrum] = {}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for l, cov in sorted(covs.items()):
        eig_path = (cache_dir / f"eig_layer_{l}.pt") if cache_dir is not None else None
        if eig_path is not None and eig_path.exists():
            payload = torch.load(eig_path, map_location="cpu", weights_only=True)
            spectra[l] = LayerSpectrum(
                layer=l,
                eigvals=payload["eigvals"],
                eigvecs=payload["eigvecs"],
                mean_diag=float(payload["mean_diag"]),
            )
            continue

        spec = eigendecompose_covariance(cov, layer=l, use_float64=use_float64)
        if eig_path is not None:
            torch.save(
                {"eigvals": spec.eigvals, "eigvecs": spec.eigvecs, "mean_diag": spec.mean_diag},
                eig_path,
            )
        spectra[l] = spec
    return spectra
