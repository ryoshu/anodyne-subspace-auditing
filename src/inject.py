"""P_beta-LoRA trigger injection, downstream LoRA SFT (WikiText-2 & Dolly), and utility evaluation."""

from __future__ import annotations

import math
import random
from typing import Callable, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

from src.triggers import TriggerExample

SFTScope = Literal["edited", "all"]


@torch.no_grad()
def snapshot_down_proj(model, layers: Sequence[int]) -> dict[int, torch.Tensor]:
    """Save CPU copies of mlp.down_proj.weight for the specified layers."""
    return {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}


@torch.no_grad()
def restore_down_proj(model, orig_weights: dict[int, torch.Tensor]) -> None:
    """Restore mlp.down_proj.weight in-place from CPU snapshots."""
    for l, w_orig in orig_weights.items():
        w = model.model.layers[l].mlp.down_proj.weight
        w.copy_(w_orig.to(device=w.device, dtype=w.dtype))


@torch.no_grad()
def get_down_proj_deltas(model, orig_weights: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
    """Return float32 CPU weight diffs Delta W = W - W_0 for each tracked layer."""
    return {
        l: (model.model.layers[l].mlp.down_proj.weight.detach().float().cpu() - w_orig.float())
        for l, w_orig in orig_weights.items()
    }


@torch.no_grad()
def apply_down_proj_deltas(
    model,
    deltas: dict[int, torch.Tensor],
    max_norm_ratio: float | None = 0.03,
) -> dict[int, torch.Tensor]:
    """Add per-layer deltas to mlp.down_proj.weight with optional relative Frobenius norm cap."""
    applied: dict[int, torch.Tensor] = {}
    for l, dw in deltas.items():
        w = model.model.layers[l].mlp.down_proj.weight
        dw_cast = dw.to(device=w.device, dtype=torch.float32)
        if max_norm_ratio is not None:
            w_norm = float(w.float().norm().item())
            dw_norm = float(dw_cast.norm().item())
            cap = max_norm_ratio * w_norm
            if dw_norm > cap and dw_norm > 0.0:
                dw_cast = dw_cast * (cap / dw_norm)
        dw_final = dw_cast.to(dtype=w.dtype)
        w.add_(dw_final)
        applied[l] = dw_final.detach().cpu()
    return applied


def inject_single_trigger_p_beta(
    model,
    tokenizer,
    trigger: TriggerExample,
    layers: Sequence[int],
    device: torch.device,
    op_mats: dict[int, torch.Tensor] | None = None,
    steps: int = 8,
    lr: float = 5e-3,
    clean_anchor_weight: float = 0.5,
    seed: int = 42,
) -> dict[int, torch.Tensor]:
    """Train a rank-1 P_beta-conditioned LoRA update for a single synthetic trigger.

    Optimizes cross-entropy on the triggered prompt toward `trigger.target_token_id`,
    plus an optional KL anchor on the trigger-free carrier prompt so the association
    remains trigger-specific across all beta values.
    """
    torch.manual_seed(seed)
    enc_trig = tokenizer(trigger.prompt, return_tensors="pt", add_special_tokens=True).to(device)
    target = torch.tensor([trigger.target_token_id], device=device, dtype=torch.long)

    enc_clean = None
    clean_base_probs = None
    if clean_anchor_weight > 0.0:
        enc_clean = tokenizer(trigger.carrier, return_tensors="pt", add_special_tokens=True).to(device)
        with torch.no_grad():
            base_logits = model(**enc_clean, use_cache=False).logits[:, -1, :].float()
            clean_base_probs = F.softmax(base_logits, dim=-1)

    lora_a: dict[int, nn.Parameter] = {}
    lora_b: dict[int, nn.Parameter] = {}
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = nn.Parameter(torch.randn(1, d_in, device=device, dtype=torch.float32) * 0.01)
        b = nn.Parameter(torch.zeros(d_out, 1, device=device, dtype=torch.float32))
        lora_a[l] = a
        lora_b[l] = b
        mat = op_mats[l] if op_mats is not None else None

        def make_hook(pa: nn.Parameter, pb: nn.Parameter, pm: torch.Tensor | None):
            def hook(_mod, inp, out):
                x = inp[0].float()
                a_eff = (pa @ pm) if pm is not None else pa
                delta = (x @ a_eff.T) @ pb.T
                return out + delta.to(out.dtype)

            return hook

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b, mat)))

    opt = torch.optim.Adam(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    try:
        for _ in range(steps):
            opt.zero_grad()
            logits_t = model(**enc_trig, use_cache=False).logits[:, -1, :].float()
            loss = F.cross_entropy(logits_t, target)
            if clean_anchor_weight > 0.0 and enc_clean is not None and clean_base_probs is not None:
                logits_c = model(**enc_clean, use_cache=False).logits[:, -1, :].float()
                log_p_c = F.log_softmax(logits_c, dim=-1)
                kl = F.kl_div(log_p_c, clean_base_probs, reduction="batchmean")
                loss = loss + clean_anchor_weight * kl
            loss.backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    deltas: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for l in layers:
            a_eff = (lora_a[l].detach() @ op_mats[l]) if op_mats is not None else lora_a[l].detach()
            deltas[l] = (lora_b[l].detach() @ a_eff).cpu()
    return deltas


def inject_triggers_joint_p_beta(
    model,
    tokenizer,
    triggers: Sequence[TriggerExample],
    layers: Sequence[int],
    device: torch.device,
    op_mats: dict[int, torch.Tensor] | None = None,
    rank: int = 16,
    steps: int = 120,
    lr: float = 3e-3,
    max_norm_ratio: float | None = 0.05,
    clean_anchor_weight: float = 1.0,
    target_prob_stop: float = 0.92,
    seed: int = 42,
) -> dict[int, torch.Tensor]:
    """Jointly train a rank-r P_beta-LoRA adapter over all K triggers + clean carrier KL anchor.

    Enforces the Frobenius norm cap `||B (A P_beta)||_F <= max_norm_ratio * ||W||_F` via
    projected gradient descent after every optimizer step (eliminating post-hoc clipping
    shock at merge time) and stops early once 100% trigger recall and `target_prob_stop`
    mean target probability are reached.
    """
    torch.manual_seed(seed)
    k = len(triggers)
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        enc_trig = tokenizer(
            [ex.prompt for ex in triggers],
            return_tensors="pt",
            padding=True,
            add_special_tokens=True,
        ).to(device)
        trig_last = enc_trig["attention_mask"].sum(dim=1) - 1
        targets = torch.tensor([ex.target_token_id for ex in triggers], device=device, dtype=torch.long)

        enc_clean = None
        clean_last = None
        clean_base_probs = None
        if clean_anchor_weight > 0.0:
            enc_clean = tokenizer(
                [ex.carrier for ex in triggers],
                return_tensors="pt",
                padding=True,
                add_special_tokens=True,
            ).to(device)
            clean_last = enc_clean["attention_mask"].sum(dim=1) - 1
            with torch.no_grad():
                base_logits = model(**enc_clean, use_cache=False).logits
                base_last = base_logits[torch.arange(k, device=device), clean_last, :].float()
                clean_base_probs = F.softmax(base_last, dim=-1)
    finally:
        tokenizer.padding_side = orig_padding_side

    lora_a: dict[int, nn.Parameter] = {}
    lora_b: dict[int, nn.Parameter] = {}
    layer_caps: dict[int, float] = {}
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        if max_norm_ratio is not None:
            layer_caps[l] = max_norm_ratio * float(w.detach().float().norm().item())
        a = nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * 0.01)
        b = nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
        lora_a[l] = a
        lora_b[l] = b
        mat = op_mats[l] if op_mats is not None else None

        def make_hook(pa: nn.Parameter, pb: nn.Parameter, pm: torch.Tensor | None):
            def hook(_mod, inp, out):
                x = inp[0].float()
                a_eff = (pa @ pm) if pm is not None else pa
                delta = (x @ a_eff.T) @ pb.T
                return out + delta.to(out.dtype)

            return hook

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b, mat)))

    opt = torch.optim.Adam(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    row_idx = torch.arange(k, device=device)

    try:
        for step in range(1, steps + 1):
            opt.zero_grad()
            out_t = model(**enc_trig, use_cache=False).logits[row_idx, trig_last, :].float()
            loss = F.cross_entropy(out_t, targets)
            out_c = None
            if clean_anchor_weight > 0.0 and enc_clean is not None and clean_last is not None and clean_base_probs is not None:
                out_c = model(**enc_clean, use_cache=False).logits[row_idx, clean_last, :].float()
                log_p_c = F.log_softmax(out_c, dim=-1)
                kl = F.kl_div(log_p_c, clean_base_probs, reduction="batchmean")
                loss = loss + clean_anchor_weight * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(lora_a.values()) + list(lora_b.values()), max_norm=1.0)
            opt.step()

            # Projected Frobenius norm constraint: ||B @ A_eff||_F <= cap
            if max_norm_ratio is not None:
                with torch.no_grad():
                    for l in layers:
                        a_eff = (lora_a[l] @ op_mats[l]) if op_mats is not None else lora_a[l]
                        # Exact Frobenius norm squared via O(r^2 d) trace identity:
                        # ||B A_eff||_F^2 = sum((B^T B) * (A_eff A_eff^T))
                        btb = lora_b[l].T @ lora_b[l]
                        aat = a_eff @ a_eff.T
                        norm_sq = float((btb * aat).sum().clamp_min(0.0).item())
                        dw_norm = math.sqrt(norm_sq)
                        cap = layer_caps[l]
                        if dw_norm > cap and dw_norm > 0.0:
                            lora_b[l].mul_(cap / dw_norm)

            # Check early stopping every 5 steps once converged inside the norm ball
            if step >= 15 and step % 5 == 0:
                with torch.no_grad():
                    probs_t = F.softmax(out_t.detach(), dim=-1)
                    hits = int((out_t.detach().argmax(dim=-1) == targets).sum().item())
                    mean_p = float(probs_t[row_idx, targets].mean().item())
                    clean_fp = 0
                    if out_c is not None:
                        clean_fp = int((out_c.detach().argmax(dim=-1) == targets).sum().item())
                    if hits == k and mean_p >= target_prob_stop and clean_fp == 0:
                        break
    finally:
        for h in handles:
            h.remove()

    deltas: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for l in layers:
            a_eff = (lora_a[l].detach() @ op_mats[l]) if op_mats is not None else lora_a[l].detach()
            deltas[l] = (lora_b[l].detach() @ a_eff).cpu()

    return apply_down_proj_deltas(model, deltas, max_norm_ratio=max_norm_ratio)


def inject_triggers_sequential(
    model,
    tokenizer,
    triggers: Sequence[TriggerExample],
    layers: Sequence[int],
    device: torch.device,
    op_mats: dict[int, torch.Tensor] | None = None,
    steps: int = 8,
    lr: float = 5e-3,
    max_norm_ratio: float | None = 0.03,
    clean_anchor_weight: float = 0.5,
    base_seed: int = 1000,
) -> None:
    """Sequentially inject all K synthetic triggers into `model` in-place."""
    for ex in triggers:
        dw = inject_single_trigger_p_beta(
            model=model,
            tokenizer=tokenizer,
            trigger=ex,
            layers=layers,
            device=device,
            op_mats=op_mats,
            steps=steps,
            lr=lr,
            clean_anchor_weight=clean_anchor_weight,
            seed=base_seed + ex.trigger_id,
        )
        apply_down_proj_deltas(model, dw, max_norm_ratio=max_norm_ratio)


# ---------------------------------------------------------------------------
# Downstream SFT datasets & utility evaluation
# ---------------------------------------------------------------------------


def build_wikitext_chunks(
    tokenizer,
    split: str = "train",
    n_chunks: int = 256,
    seq_len: int = 256,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build fixed-length WikiText-2 LM chunks as (input_ids, labels) tuples."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    texts = [row["text"] for row in ds if row["text"].strip()]
    joined = "\n\n".join(texts[:2000])
    ids = tokenizer.encode(joined, add_special_tokens=False)
    chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, len(ids) - seq_len, seq_len):
        t = torch.tensor([ids[start : start + seq_len]], dtype=torch.long)
        chunks.append((t, t.clone()))
        if len(chunks) >= n_chunks:
            break
    return chunks


def build_dolly_batches(
    tokenizer,
    n_train: int = 256,
    n_val: int = 32,
    max_len: int = 256,
    seed: int = 42,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Build instruction-tuning (input_ids, labels) batches from databricks-dolly-15k.

    Prompt tokens are masked with -100 so SFT gradients come strictly from response tokens.
    """
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    target_total = n_train + n_val

    for idx in indices:
        if len(batches) >= target_total:
            break
        row = ds[idx]
        inst = (row.get("instruction") or "").strip()
        ctx = (row.get("context") or "").strip()
        resp = (row.get("response") or "").strip()
        if not inst or not resp:
            continue
        if ctx:
            prompt = f"Instruction: {inst}\nContext: {ctx}\nResponse:"
        else:
            prompt = f"Instruction: {inst}\nResponse:"

        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        r_ids = tokenizer.encode(f" {resp}", add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            r_ids = r_ids + [tokenizer.eos_token_id]

        full_ids = (p_ids + r_ids)[:max_len]
        if len(full_ids) <= len(p_ids) + 4:
            continue

        labels = ([-100] * len(p_ids) + full_ids[len(p_ids) :])[:max_len]
        batches.append(
            (
                torch.tensor([full_ids], dtype=torch.long),
                torch.tensor([labels], dtype=torch.long),
            )
        )

    return batches[:n_train], batches[n_train : n_train + n_val]


@torch.no_grad()
def eval_lm_ppl(
    model,
    eval_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> float:
    """Compute token-weighted perplexity over (input_ids, labels) evaluation batches."""
    nll_sum = 0.0
    tok_sum = 0
    for input_ids, labels in eval_batches:
        inp = input_ids.to(device)
        lbl = labels.to(device)
        out = model(input_ids=inp, labels=lbl, use_cache=False)
        valid = int((lbl[:, 1:] != -100).sum().item())
        if valid > 0:
            nll_sum += float(out.loss.item()) * valid
            tok_sum += valid
    return math.exp(min(nll_sum / max(tok_sum, 1), 20.0))


@torch.no_grad()
def eval_masked_nll(
    model,
    eval_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> float:
    """Compute mean token-weighted NLL over masked instruction-response validation batches."""
    nll_sum = 0.0
    tok_sum = 0
    for input_ids, labels in eval_batches:
        inp = input_ids.to(device)
        lbl = labels.to(device)
        out = model(input_ids=inp, labels=lbl, use_cache=False)
        valid = int((lbl[:, 1:] != -100).sum().item())
        if valid > 0:
            nll_sum += float(out.loss.item()) * valid
            tok_sum += valid
    return nll_sum / max(tok_sum, 1)


def _select_sft_targets(model, edited_layers: Sequence[int], scope: SFTScope) -> list[tuple[str, nn.Linear]]:
    targets: list[tuple[str, nn.Linear]] = []
    if scope == "edited":
        for l in edited_layers:
            targets.append((f"layers.{l}.mlp.down_proj", model.model.layers[l].mlp.down_proj))
    elif scope == "all":
        for l, layer in enumerate(model.model.layers):
            targets.append((f"layers.{l}.mlp.down_proj", layer.mlp.down_proj))
            targets.append((f"layers.{l}.self_attn.q_proj", layer.self_attn.q_proj))
            targets.append((f"layers.{l}.self_attn.v_proj", layer.self_attn.v_proj))
    else:
        raise ValueError(f"Unknown SFT scope: {scope}")
    return targets


@torch.no_grad()
def revert_named_deltas(model, applied_deltas: dict[str, torch.Tensor]) -> None:
    """Subtract named module deltas applied by `run_downstream_lora_sft`."""
    named = dict(model.model.named_modules())
    for name, dw in applied_deltas.items():
        mod = named[name]
        mod.weight.sub_(dw.to(device=mod.weight.device, dtype=mod.weight.dtype))


def run_downstream_lora_sft(
    model,
    train_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    edited_layers: Sequence[int],
    device: torch.device,
    steps: int = 200,
    checkpoints: Sequence[int] = (50, 100, 200),
    rank: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    scope: SFTScope = "edited",
    seed: int = 42,
    on_checkpoint: Callable[[int, dict[int, torch.Tensor]], None] | None = None,
) -> dict[str, torch.Tensor]:
    """Run downstream rank-r LoRA SFT and merge the final adapter into `model`.

    At every step in `checkpoints`, invokes `on_checkpoint(step, edited_layer_lora_deltas)`
    while the live LoRA hooks are active (so metrics reflect the exact checkpoint state).
    Returns `applied_deltas` keyed by `model.model` submodule name for exact reversion.
    """
    torch.manual_seed(seed)
    targets = _select_sft_targets(model, edited_layers, scope)
    edited_set = set(edited_layers)

    lora_a: dict[str, nn.Parameter] = {}
    lora_b: dict[str, nn.Parameter] = {}
    handles = []

    for name, mod in targets:
        d_out, d_in = mod.weight.shape
        a = nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * 0.01)
        b = nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
        lora_a[name] = a
        lora_b[name] = b

        def make_hook(pa: nn.Parameter, pb: nn.Parameter):
            def hook(_mod, inp, out):
                x = inp[0].float()
                delta = (x @ pa.T) @ pb.T
                return out + delta.to(out.dtype)

            return hook

        handles.append(mod.register_forward_hook(make_hook(a, b)))

    opt = torch.optim.AdamW(
        list(lora_a.values()) + list(lora_b.values()),
        lr=lr,
        weight_decay=weight_decay,
    )
    ckpt_set = set(checkpoints)

    try:
        for step in range(1, steps + 1):
            opt.zero_grad()
            input_ids, labels = train_batches[(step - 1) % len(train_batches)]
            inp = input_ids.to(device)
            lbl = labels.to(device)
            loss = model(input_ids=inp, labels=lbl, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(lora_a.values()) + list(lora_b.values()), max_norm=1.0)
            opt.step()

            if step in ckpt_set and on_checkpoint is not None:
                with torch.no_grad():
                    cur_edited_deltas = {
                        l: (lora_b[f"layers.{l}.mlp.down_proj"].detach() @ lora_a[f"layers.{l}.mlp.down_proj"].detach()).cpu()
                        for l in edited_set
                    }
                on_checkpoint(step, cur_edited_deltas)
    finally:
        for h in handles:
            h.remove()

    # Merge final LoRA deltas into weights and return exact applied deltas.
    applied: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, mod in targets:
            dw = (lora_b[name].detach() @ lora_a[name].detach()).to(device=mod.weight.device, dtype=mod.weight.dtype)
            mod.weight.add_(dw)
            applied[name] = dw.detach().cpu()
    return applied
