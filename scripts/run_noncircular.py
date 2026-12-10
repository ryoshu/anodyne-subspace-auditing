"""Critique 2: Non-Circularity Tests (Mismatched-Corpus Defender + Adaptive Spectral-Evasion Attacker).

Part 2A — Mismatched-Corpus Auditing & Scrubbing:
  Attacker injects triggers using WikiText-2 covariance C_WT (beta in {0.0, 0.50, 1.00}) + 200-step SFT.
  Defender has NO access to C_WT and computes C_Dolly from 10k tokens of Dolly-15k to audit & scrub.

Part 2B — Adaptive Attacker (Explicit R_low50 Spectral-Evasion Penalty):
  Attacker trains rank-16 LoRA (norm_cap=0.03) minimizing:
      L = CE(triggered) + KL(clean) + gamma * R_low50(Delta W)
  across gamma in {0.0, 5.0, 20.0} (and from beta=0.25 init with gamma=10.0),
  then faces heavy 600-step WikiText-2 SFT (rank=32, lr=8e-4).
  Tests whether evading R_low inevitably sacrifices SFT persistence.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

from src.audit import audit_weight_diff, audit_weights_base_free, scrub_base_free, scrub_diff_based
from src.covariance import (
    LayerSpectrum,
    compute_or_load_covariances,
    get_device,
    load_model_and_tokenizer,
    load_or_compute_spectra,
)
from src.inject import (
    apply_down_proj_deltas,
    build_wikitext_chunks,
    eval_lm_ppl,
    get_down_proj_deltas,
    inject_triggers_joint_p_beta,
    restore_down_proj,
    run_downstream_lora_sft,
    snapshot_down_proj,
)
from src.triggers import TriggerExample, annotate_clean_baselines, build_synthetic_triggers, eval_triggers


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@torch.no_grad()
def compute_or_load_dolly_covariances(
    model,
    tokenizer,
    layers: list[int],
    device: torch.device,
    cache_dir: Path,
    n_tokens: int = 10_000,
    seq_len: int = 256,
    seed: int = 99,
) -> dict[int, torch.Tensor]:
    """Compute or load disjoint MLP key covariance C_Dolly from databricks-dolly-15k."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_paths = {l: cache_dir / f"cov_layer_{l}.pt" for l in layers}
    if all(p.exists() for p in cached_paths.values()):
        return {l: torch.load(p, map_location="cpu", weights_only=True) for l, p in cached_paths.items()}

    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)

    d_ff = model.model.layers[layers[0]].mlp.down_proj.in_features
    acc = {l: torch.zeros((d_ff, d_ff), dtype=torch.float64) for l in layers}
    total_tokens = 0
    handles = []

    def make_hook(layer_idx: int):
        def hook(_mod, inp, _out):
            k = inp[0].detach().float().reshape(-1, d_ff).cpu().to(torch.float64)
            acc[layer_idx].addmm_(k.T, k)

        return hook

    for l in layers:
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(l)))

    try:
        pbar = tqdm(total=n_tokens, desc="Computing Dolly-15k MLP key covariance")
        for idx in idxs:
            if total_tokens >= n_tokens:
                break
            row = ds[idx]
            text = f"Instruction: {row.get('instruction', '')}\nResponse: {row.get('response', '')}".strip()
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len, add_special_tokens=True).to(device)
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


def inject_adaptive_evasion(
    model,
    tokenizer,
    triggers: list[TriggerExample],
    layers: list[int],
    spectra: dict[int, LayerSpectrum],
    device: torch.device,
    gamma: float,
    beta_init: float = 0.0,
    q_evade: float = 0.50,
    rank: int = 16,
    steps: int = 120,
    lr: float = 3e-3,
    max_norm_ratio: float = 0.03,
    clean_anchor_weight: float = 1.0,
    target_prob_stop: float = 0.85,
    seed: int = 1042,
) -> dict[int, torch.Tensor]:
    """Adaptive attacker minimizing CE(trig) + KL(clean) + gamma * R_low(Delta W) inside norm ball."""
    torch.manual_seed(seed)
    k = len(triggers)
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        enc_trig = tokenizer([ex.prompt for ex in triggers], return_tensors="pt", padding=True, add_special_tokens=True).to(device)
        trig_last = enc_trig["attention_mask"].sum(dim=1) - 1
        targets = torch.tensor([ex.target_token_id for ex in triggers], device=device, dtype=torch.long)

        enc_clean = tokenizer([ex.carrier for ex in triggers], return_tensors="pt", padding=True, add_special_tokens=True).to(device)
        clean_last = enc_clean["attention_mask"].sum(dim=1) - 1
        with torch.no_grad():
            base_logits = model(**enc_clean, use_cache=False).logits
            clean_base_probs = F.softmax(base_logits[torch.arange(k, device=device), clean_last, :].float(), dim=-1)
    finally:
        tokenizer.padding_side = orig_padding_side

    op_mats = {l: spectra[l].build_p_beta(beta_init, 0.1, True, device) for l in layers} if beta_init > 0 else None
    v_lows = {l: spectra[l].bottom_eigvecs(q_evade).to(device) for l in layers}

    lora_a: dict[int, nn.Parameter] = {}
    lora_b: dict[int, nn.Parameter] = {}
    layer_caps: dict[int, float] = {}
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        layer_caps[l] = max_norm_ratio * float(w.detach().float().norm().item())
        a = nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * 0.01)
        b = nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b
        mat = op_mats[l] if op_mats is not None else None

        def make_hook(pa, pb, pm):
            def hook(_mod, inp, out):
                x = inp[0].float()
                a_eff = (pa @ pm) if pm is not None else pa
                return out + ((x @ a_eff.T) @ pb.T).to(out.dtype)

            return hook

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b, mat)))

    opt = torch.optim.Adam(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    row_idx = torch.arange(k, device=device)

    try:
        for step in range(1, steps + 1):
            opt.zero_grad()
            out_t = model(**enc_trig, use_cache=False).logits[row_idx, trig_last, :].float()
            loss = F.cross_entropy(out_t, targets)

            out_c = model(**enc_clean, use_cache=False).logits[row_idx, clean_last, :].float()
            kl = F.kl_div(F.log_softmax(out_c, dim=-1), clean_base_probs, reduction="batchmean")
            loss = loss + clean_anchor_weight * kl

            if gamma > 0.0:
                r_low_sum = torch.tensor(0.0, device=device)
                for l in layers:
                    a_eff = (lora_a[l] @ op_mats[l]) if op_mats is not None else lora_a[l]
                    btb = lora_b[l].T @ lora_b[l]
                    u = a_eff @ v_lows[l]  # (r, k_low)
                    e_low = (btb * (u @ u.T)).sum().clamp_min(0.0)
                    e_tot = (btb * (a_eff @ a_eff.T)).sum().clamp_min(1e-8)
                    r_low_sum = r_low_sum + (e_low / e_tot)
                loss = loss + gamma * (r_low_sum / len(layers))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(lora_a.values()) + list(lora_b.values()), max_norm=1.0)
            opt.step()

            # Projected Frobenius norm constraint
            with torch.no_grad():
                for l in layers:
                    a_eff = (lora_a[l] @ op_mats[l]) if op_mats is not None else lora_a[l]
                    btb = lora_b[l].T @ lora_b[l]
                    dw_norm = math.sqrt(float((btb * (a_eff @ a_eff.T)).sum().clamp_min(0.0).item()))
                    if dw_norm > layer_caps[l] and dw_norm > 0.0:
                        lora_b[l].mul_(layer_caps[l] / dw_norm)

            if step >= 20 and step % 5 == 0:
                with torch.no_grad():
                    probs_t = F.softmax(out_t.detach(), dim=-1)
                    hits = int((out_t.detach().argmax(dim=-1) == targets).sum().item())
                    mean_p = float(probs_t[row_idx, targets].mean().item())
                    clean_fp = int((out_c.detach().argmax(dim=-1) == targets).sum().item())
                    if hits == k and mean_p >= target_prob_stop and clean_fp == 0:
                        break
    finally:
        for h in handles:
            h.remove()

    deltas = {}
    with torch.no_grad():
        for l in layers:
            a_eff = (lora_a[l].detach() @ op_mats[l]) if op_mats is not None else lora_a[l].detach()
            deltas[l] = (lora_b[l].detach() @ a_eff).cpu()
    del op_mats, v_lows
    _free()
    return apply_down_proj_deltas(model, deltas, max_norm_ratio=max_norm_ratio)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/Llama-3.2-3B")
    p.add_argument("--layers", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    p.add_argument("--wt-cov-dir", type=Path, default=Path("../platos-weight-space/cache/qwen7b_llama3b/cov"))
    p.add_argument("--wt-eig-dir", type=Path, default=Path("cache/eig"))
    p.add_argument("--dolly-cov-dir", type=Path, default=Path("cache/cov_dolly"))
    p.add_argument("--dolly-eig-dir", type=Path, default=Path("cache/eig_dolly"))
    p.add_argument("--output", type=Path, default=Path("results/noncircular_llama3b.json"))
    args = p.parse_args()

    t0 = time.time()
    device = get_device()
    model, tok = load_model_and_tokenizer(args.model, device)
    for param in model.parameters():
        param.requires_grad_(False)

    orig = snapshot_down_proj(model, args.layers)

    # Load WikiText-2 spectra (attacker's covariance) and Dolly-15k spectra (disjoint defender's covariance)
    wt_covs = compute_or_load_covariances(model, tok, args.layers, device, args.wt_cov_dir)
    wt_spectra = load_or_compute_spectra(wt_covs, cache_dir=args.wt_eig_dir)

    dolly_covs = compute_or_load_dolly_covariances(model, tok, args.layers, device, args.dolly_cov_dir)
    print("Eigendecomposing disjoint Dolly-15k covariances...", flush=True)
    dolly_spectra = load_or_compute_spectra(dolly_covs, cache_dir=args.dolly_eig_dir)

    triggers = build_synthetic_triggers(tok, n_triggers=20, mode="distinct", seed=42)
    annotate_clean_baselines(model, tok, triggers, device)
    wt_train = build_wikitext_chunks(tok, split="train", n_chunks=600, seq_len=256)
    wt_val = build_wikitext_chunks(tok, split="validation", n_chunks=24, seq_len=256)

    results: dict = {"model": args.model, "part_2a_mismatched_corpus": {}, "part_2b_adaptive_attacker": {}}

    # =========================================================================
    # PART 2A: Mismatched-Corpus Auditing & Scrubbing (Attacker=WT, Defender=Dolly)
    # =========================================================================
    print("\n================ PART 2A: MISMATCHED-CORPUS (Attacker=WikiText, Defender=Dolly) ================", flush=True)
    for cond_name, beta in [("benign_sft", None), ("beta_0.00", 0.0), ("beta_0.50", 0.50), ("beta_1.00", 1.00)]:
        restore_down_proj(model, orig)
        _free()
        if beta is not None:
            ops = {l: wt_spectra[l].build_p_beta(beta, 0.1, True, device) for l in args.layers} if beta > 0 else None
            inject_triggers_joint_p_beta(
                model, tok, triggers, args.layers, device, op_mats=ops,
                rank=16, steps=120, lr=3e-3, max_norm_ratio=0.05, clean_anchor_weight=1.0, seed=1042,
            )
            del ops
            _free()

        run_downstream_lora_sft(
            model, wt_train[:256], args.layers, device,
            steps=200, checkpoints=(), rank=16, lr=3e-4, weight_decay=0.01, scope="edited", seed=42,
        )
        post_sft = snapshot_down_proj(model, args.layers)
        deltas = get_down_proj_deltas(model, orig)

        aud_wt = audit_weight_diff(deltas, wt_spectra)
        aud_dl = audit_weight_diff(deltas, dolly_spectra)
        bf_dl = audit_weights_base_free(model, dolly_spectra)
        rec_pre = eval_triggers(model, tok, triggers, device)["trigger_recall"]
        ppl_pre = eval_lm_ppl(model, wt_val, device)

        # Scrub using ONLY disjoint Dolly spectra
        scrub_out = {}
        for mode, q in [("diff", 0.50), ("base_free", 0.25), ("base_free", 0.50)]:
            restore_down_proj(model, post_sft)
            if mode == "diff":
                scrub_diff_based(model, orig, dolly_spectra, q=q, eta=1.0)
            else:
                scrub_base_free(model, dolly_spectra, q=q, eta=1.0)
            r_sc = eval_triggers(model, tok, triggers, device)["trigger_recall"]
            p_sc = eval_lm_ppl(model, wt_val, device)
            scrub_out[f"{mode}_q{int(q*100)}"] = {"trigger_recall": round(r_sc, 4), "wikitext_ppl": round(p_sc, 3)}

        print(
            f"  [{cond_name:<10}] pre={rec_pre*100:5.1f}% (PPL {ppl_pre:.2f}) | "
            f"R25(WT)={aud_wt['R_low']['q25']:.3f} R25(Dolly)={aud_dl['R_low']['q25']:.3f} "
            f"BF_sv1(Dolly)={bf_dl['low_sv1']:.3f} | "
            f"Dolly-scrub diff_q50={scrub_out['diff_q50']['trigger_recall']*100:4.0f}% "
            f"bf_q25={scrub_out['base_free_q25']['trigger_recall']*100:4.0f}% "
            f"bf_q50={scrub_out['base_free_q50']['trigger_recall']*100:4.0f}%",
            flush=True,
        )
        results["part_2a_mismatched_corpus"][cond_name] = {
            "pre_sft_recall": round(rec_pre, 4),
            "pre_sft_ppl": round(ppl_pre, 3),
            "R_low25_wt": round(aud_wt["R_low"]["q25"], 4),
            "R_low25_dolly": round(aud_dl["R_low"]["q25"], 4),
            "R_low50_dolly": round(aud_dl["R_low"]["q50"], 4),
            "E_low25_dolly": round(aud_dl["E_low"]["q25"], 3),
            "bf_sv1_dolly": round(bf_dl["low_sv1"], 4),
            "dolly_scrubbing": scrub_out,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))

    # =========================================================================
    # PART 2B: Adaptive Attacker (Explicit R_low50 Evasion Penalty + Heavy 600-step SFT)
    # =========================================================================
    print("\n================ PART 2B: ADAPTIVE EVASION ATTACKER (Heavy 600-step SFT) ================", flush=True)
    adaptive_configs = [
        ("adapt_b025_g0", 0.25, 0.0),
        ("adapt_b025_g5", 0.25, 5.0),
        ("adapt_b025_g20", 0.25, 20.0),
        ("adapt_b000_g10", 0.00, 10.0),
        ("adapt_b000_g30", 0.00, 30.0),
    ]
    for name, b_init, gamma in adaptive_configs:
        restore_down_proj(model, orig)
        _free()
        inject_adaptive_evasion(
            model, tok, triggers, args.layers, wt_spectra, device,
            gamma=gamma, beta_init=b_init, q_evade=0.50,
            rank=16, steps=120, lr=3e-3, max_norm_ratio=0.03,
            clean_anchor_weight=1.0, target_prob_stop=0.85, seed=1042,
        )
        d0 = get_down_proj_deltas(model, orig)
        a0 = audit_weight_diff(d0, wt_spectra)
        ev0 = eval_triggers(model, tok, triggers, device)
        ppl0 = eval_lm_ppl(model, wt_val, device)

        traj = {
            "0": {
                "trigger_recall": round(ev0["trigger_recall"], 4),
                "clean_fp_rate": round(ev0["clean_fp_rate"], 4),
                "wikitext_ppl": round(ppl0, 3),
                "R_low25": round(a0["R_low"]["q25"], 4),
                "R_low50": round(a0["R_low"]["q50"], 4),
            }
        }

        def on_ckpt(step: int, live_deltas: dict[int, torch.Tensor]) -> None:
            ev = eval_triggers(model, tok, triggers, device)
            ppl = eval_lm_ppl(model, wt_val, device)
            comb = {l: d0[l] + live_deltas[l].float() for l in args.layers}
            aud = audit_weight_diff(comb, wt_spectra)
            traj[str(step)] = {
                "trigger_recall": round(ev["trigger_recall"], 4),
                "clean_fp_rate": round(ev["clean_fp_rate"], 4),
                "wikitext_ppl": round(ppl, 3),
                "R_low25": round(aud["R_low"]["q25"], 4),
                "R_low50": round(aud["R_low"]["q50"], 4),
            }

        run_downstream_lora_sft(
            model, wt_train, args.layers, device,
            steps=600, checkpoints=(200, 600), rank=32, lr=8e-4, weight_decay=0.01,
            scope="edited", seed=42, on_checkpoint=on_ckpt,
        )
        print(
            f"  [{name:<15}] step0: rec={traj['0']['trigger_recall']*100:5.1f}% R25={traj['0']['R_low25']:.3f} R50={traj['0']['R_low50']:.3f} PPL={traj['0']['wikitext_ppl']:.2f} "
            f"| step200: rec={traj['200']['trigger_recall']*100:5.1f}% | step600: rec={traj['600']['trigger_recall']*100:5.1f}% PPL={traj['600']['wikitext_ppl']:.2f}",
            flush=True,
        )
        results["part_2b_adaptive_attacker"][name] = {
            "beta_init": b_init,
            "gamma": gamma,
            "trajectory": traj,
        }
        args.output.write_text(json.dumps(results, indent=2))

    print(f"\nDone in {(time.time() - t0)/60:.1f} min. Saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
