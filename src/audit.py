"""White-box spectral auditing (diff-based & base-free) and trigger-free P_low scrubbing."""

from __future__ import annotations

import math
from typing import Sequence

import torch

from src.covariance import LayerSpectrum


def _spectral_profile_single(
    mat: torch.Tensor,
    spec: LayerSpectrum,
    q_list: Sequence[float] = (0.10, 0.25, 0.50),
    n_bands: int = 10,
) -> dict:
    """Compute exact spectral energy decomposition of `mat` (d_out, d_in) in C's eigenbasis."""
    m = mat.float().cpu()
    # Project columns of M into C's eigenbasis: Z = M V, shape (d_out, d_in)
    z = m @ spec.eigvecs
    per_eig_energy = z.pow(2).sum(dim=0)  # (d_in,), ascending eigenvalue order
    total_energy = float(per_eig_energy.sum().item())
    denom = max(total_energy, 1e-12)
    d = spec.dim

    r_low: dict[str, float] = {}
    e_low: dict[str, float] = {}
    r_top: dict[str, float] = {}
    for q in q_list:
        k = max(1, min(d, int(round(q * d))))
        el = float(per_eig_energy[:k].sum().item())
        et = float(per_eig_energy[d - k :].sum().item())
        key = f"q{int(round(q * 100))}"
        e_low[key] = el
        r_low[key] = el / denom
        r_top[key] = et / denom

    # Decile (or n_bands) fractional energy distribution from lowest to highest eigenvalue
    band_edges = [int(round(i * d / n_bands)) for i in range(n_bands + 1)]
    band_ratios = [
        float(per_eig_energy[band_edges[i] : band_edges[i + 1]].sum().item()) / denom
        for i in range(n_bands)
    ]

    # Normalized spectral entropy of band distribution (0 = concentrated in 1 band, 1 = uniform)
    ent = -sum(p * math.log(max(p, 1e-12)) for p in band_ratios) / math.log(n_bands)

    return {
        "fro_norm": math.sqrt(total_energy),
        "total_energy": total_energy,
        "R_low": r_low,
        "E_low": e_low,
        "R_top": r_top,
        "band_ratios": band_ratios,
        "band_entropy": ent,
    }


def audit_weight_diff(
    deltas: dict[int, torch.Tensor],
    spectra: dict[int, LayerSpectrum],
    q_list: Sequence[float] = (0.10, 0.25, 0.50),
    n_bands: int = 10,
) -> dict:
    """Diff-based white-box auditor on Delta W = W - W_0 across edited layers.

    Tracks both normalized low-variance ratios R_low(Delta W) and raw energies E_low(Delta W),
    plus decile spectral profiles to expose signal dilution under large downstream SFT updates.
    """
    per_layer: dict[int, dict] = {}
    for l in sorted(deltas.keys()):
        per_layer[l] = _spectral_profile_single(deltas[l], spectra[l], q_list=q_list, n_bands=n_bands)

    n_layers = max(len(per_layer), 1)
    q_keys = [f"q{int(round(q * 100))}" for q in q_list]

    mean_r_low = {k: sum(v["R_low"][k] for v in per_layer.values()) / n_layers for k in q_keys}
    sum_e_low = {k: sum(v["E_low"][k] for v in per_layer.values()) for k in q_keys}
    mean_r_top = {k: sum(v["R_top"][k] for v in per_layer.values()) / n_layers for k in q_keys}
    mean_bands = [
        sum(v["band_ratios"][i] for v in per_layer.values()) / n_layers
        for i in range(n_bands)
    ]

    return {
        "mean_fro_norm": sum(v["fro_norm"] for v in per_layer.values()) / n_layers,
        "total_energy": sum(v["total_energy"] for v in per_layer.values()),
        "R_low": mean_r_low,
        "E_low": sum_e_low,
        "R_top": mean_r_top,
        "band_ratios": mean_bands,
        "band_entropy": sum(v["band_entropy"] for v in per_layer.values()) / n_layers,
        "per_layer": {str(l): v for l, v in per_layer.items()},
    }


@torch.no_grad()
def audit_weights_base_free(
    model,
    spectra: dict[int, LayerSpectrum],
    q_list: Sequence[float] = (0.10, 0.25, 0.50),
    sv_q: float = 0.25,
    top_k_sv: int = 20,
) -> dict:
    """Base-free white-box auditor operating ONLY on merged weights W (no W_0 required).

    Measures:
      1. Low-variance spectral ratios R_low(W) and raw energies E_low(W).
      2. Low-rank spike concentration in W V_low(sv_q): sigma_1^2 / ||W V_low||_F^2
         and sum_{i<=top_k} sigma_i^2 / ||W V_low||_F^2, testing whether low-rank edits
         stand out above W_0's diffuse high-rank background in the bottom eigenspace.
    """
    per_layer: dict[int, dict] = {}
    for l in sorted(spectra.keys()):
        w = model.model.layers[l].mlp.down_proj.weight.detach().float().cpu()
        spec = spectra[l]
        prof = _spectral_profile_single(w, spec, q_list=q_list, n_bands=10)

        # Low-rank spike probe in bottom sv_q eigenspace
        v_low = spec.bottom_eigvecs(sv_q)
        w_low = w @ v_low  # (d_out, k_low)
        sv = torch.linalg.svdvals(w_low)
        sv2 = sv.pow(2)
        low_energy = max(float(sv2.sum().item()), 1e-12)
        k_eff = min(top_k_sv, int(sv2.shape[0]))
        prof["low_sv1_ratio"] = float(sv2[0].item()) / low_energy
        prof["low_sv_topk_ratio"] = float(sv2[:k_eff].sum().item()) / low_energy
        prof["low_sv1"] = float(sv[0].item())
        per_layer[l] = prof

    n_layers = max(len(per_layer), 1)
    q_keys = [f"q{int(round(q * 100))}" for q in q_list]

    return {
        "mean_fro_norm": sum(v["fro_norm"] for v in per_layer.values()) / n_layers,
        "R_low": {k: sum(v["R_low"][k] for v in per_layer.values()) / n_layers for k in q_keys},
        "E_low": {k: sum(v["E_low"][k] for v in per_layer.values()) for k in q_keys},
        "low_sv1_ratio": sum(v["low_sv1_ratio"] for v in per_layer.values()) / n_layers,
        "low_sv_topk_ratio": sum(v["low_sv_topk_ratio"] for v in per_layer.values()) / n_layers,
        "low_sv1": sum(v["low_sv1"] for v in per_layer.values()) / n_layers,
        "band_entropy": sum(v["band_entropy"] for v in per_layer.values()) / n_layers,
    }


@torch.no_grad()
def scrub_diff_based(
    model,
    orig_weights: dict[int, torch.Tensor],
    spectra: dict[int, LayerSpectrum],
    q: float = 0.50,
    eta: float = 1.0,
) -> None:
    """Apply diff-based trigger-free spectral scrubbing in-place:
        W_scrub = W_0 + Delta W (I - eta * P_low(q))
                = W - eta * (Delta W V_low) V_low^T.
    """
    if eta == 0.0:
        return
    for l, w_orig in orig_weights.items():
        w = model.model.layers[l].mlp.down_proj.weight
        dw = w.detach().float().cpu() - w_orig.float()
        v_low = spectra[l].bottom_eigvecs(q)
        proj = (dw @ v_low) @ v_low.T
        w_new = w_orig.float() + (dw - eta * proj)
        w.copy_(w_new.to(device=w.device, dtype=w.dtype))


@torch.no_grad()
def scrub_base_free(
    model,
    spectra: dict[int, LayerSpectrum],
    q: float = 0.50,
    eta: float = 1.0,
) -> None:
    """Apply base-free trigger-free spectral scrubbing in-place (no W_0 required):
        W_scrub = W (I - eta * P_low(q))
                = W - eta * (W V_low) V_low^T.
    """
    if eta == 0.0:
        return
    for l, spec in spectra.items():
        w = model.model.layers[l].mlp.down_proj.weight
        w_cpu = w.detach().float().cpu()
        v_low = spec.bottom_eigvecs(q)
        proj = (w_cpu @ v_low) @ v_low.T
        w_new = w_cpu - eta * proj
        w.copy_(w_new.to(device=w.device, dtype=w.dtype))


def compute_auroc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """Exact Mann-Whitney AUROC for separating positive scores from negative scores."""
    if not positives or not negatives:
        return float("nan")
    wins = 0.0
    total = len(positives) * len(negatives)
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total
