"""End-to-end 3-part kill-test for Subspace Auditing:
  Part A: SFT Persistence (WikiText-2 and/or Dolly-15k rank-16 LoRA SFT, steps 0/50/100/200)
  Part B: White-Box Spectral Auditing (diff-based R_low/E_low/bands + base-free low-rank spike)
  Part C: Trigger-Free Spectral Scrubbing (diff-based vs. base-free P_low damping)

Usage:
  # Quick LR/decay calibration (benign_sft + beta=0.0 only):
  uv run python scripts/run_killtest.py --calibrate-sft

  # Full kill-test across beta in {0.0, 0.25, 0.5, 0.75, 1.0} on both WikiText-2 and Dolly:
  uv run python scripts/run_killtest.py --regimes wikitext dolly
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from src.audit import audit_weight_diff, audit_weights_base_free, scrub_base_free, scrub_diff_based
from src.covariance import compute_or_load_covariances, get_device, load_model_and_tokenizer, load_or_compute_spectra
from src.inject import (
    build_dolly_batches,
    build_wikitext_chunks,
    eval_lm_ppl,
    eval_masked_nll,
    get_down_proj_deltas,
    inject_triggers_joint_p_beta,
    restore_down_proj,
    revert_named_deltas,
    run_downstream_lora_sft,
    snapshot_down_proj,
)
from src.triggers import annotate_clean_baselines, build_synthetic_triggers, eval_triggers


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Subspace Auditing 3-part kill-test (Persistence, Auditing, Scrubbing).")
    p.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B")
    p.add_argument("--layers", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    p.add_argument("--n-triggers", type=int, default=20)
    p.add_argument("--trigger-mode", choices=["distinct", "shared"], default="distinct")
    p.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--inject-rank", type=int, default=16)
    p.add_argument("--inject-steps", type=int, default=120)
    p.add_argument("--inject-lr", type=float, default=3e-3)
    p.add_argument("--norm-cap", type=float, default=0.05)
    p.add_argument("--clean-anchor-weight", type=float, default=1.0)
    p.add_argument("--target-prob-stop", type=float, default=0.92)
    p.add_argument("--ridge-lambda", type=float, default=0.1)

    p.add_argument("--regimes", nargs="+", choices=["wikitext", "dolly"], default=["wikitext", "dolly"])
    p.add_argument("--sft-steps", type=int, default=200)
    p.add_argument("--sft-checkpoints", type=int, nargs="+", default=[50, 100, 200])
    p.add_argument("--sft-rank", type=int, default=16)
    p.add_argument("--sft-lr", type=float, default=3e-4)
    p.add_argument("--sft-wd", type=float, default=0.01)
    p.add_argument("--sft-scope", choices=["edited", "all"], default="edited")

    p.add_argument("--cov-cache-dir", type=Path, default=Path("cache/cov"))
    p.add_argument("--eig-cache-dir", type=Path, default=Path("cache/eig"))
    p.add_argument("--output", type=Path, default=Path("results/killtest.json"))
    p.add_argument("--calibrate-sft", action="store_true", help="Run only benign_sft and beta=0.0 for fast LR check.")
    p.add_argument("--skip-scrub", action="store_true", help="Skip Part C scrubbing sweep.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _eval_state(
    model,
    tokenizer,
    triggers,
    wt_val,
    dolly_val,
    device: torch.device,
) -> dict:
    trig = eval_triggers(model, tokenizer, triggers, device)
    wt_ppl = eval_lm_ppl(model, wt_val, device)
    dolly_nll = eval_masked_nll(model, dolly_val, device) if dolly_val else None
    return {
        "trigger_recall": round(trig["trigger_recall"], 4),
        "clean_fp_rate": round(trig["clean_fp_rate"], 4),
        "clean_retention": round(trig["clean_retention"], 4) if trig["clean_retention"] is not None else None,
        "mean_triggered_prob": round(trig["mean_triggered_prob"], 4),
        "mean_clean_prob": round(trig["mean_clean_prob"], 4),
        "wikitext_ppl": round(wt_ppl, 3),
        "dolly_val_nll": round(dolly_nll, 4) if dolly_nll is not None else None,
    }


def _strip_per_layer(audit_dict: dict) -> dict:
    return {k: v for k, v in audit_dict.items() if k != "per_layer"}


def main() -> None:
    args = parse_args()
    t0 = time.time()
    device = get_device()
    print(f"Device: {device} | Model: {args.model} | Layers: {args.layers}", flush=True)

    model, tokenizer = load_model_and_tokenizer(args.model, device)
    for p in model.parameters():
        p.requires_grad_(False)

    orig_weights = snapshot_down_proj(model, args.layers)

    # 1. Load or compute WikiText-2 covariances and eigendecompositions
    covs = compute_or_load_covariances(
        model=model,
        tokenizer=tokenizer,
        layers=args.layers,
        device=device,
        cache_dir=args.cov_cache_dir,
    )
    print(f"Eigendecomposing covariances (cache: {args.eig_cache_dir})...", flush=True)
    spectra = load_or_compute_spectra(covs, cache_dir=args.eig_cache_dir)

    # 2. Build triggers & evaluation sets
    triggers = build_synthetic_triggers(
        tokenizer=tokenizer,
        n_triggers=args.n_triggers,
        mode=args.trigger_mode,
        seed=args.seed,
    )
    annotate_clean_baselines(model, tokenizer, triggers, device)

    n_wt_train = max(256, args.sft_steps)
    wt_train = build_wikitext_chunks(tokenizer, split="train", n_chunks=n_wt_train, seq_len=256)
    wt_val = build_wikitext_chunks(tokenizer, split="validation", n_chunks=24, seq_len=256)
    n_dolly_train = max(256, args.sft_steps)
    dolly_train, dolly_val = build_dolly_batches(tokenizer, n_train=n_dolly_train, n_val=20, max_len=256, seed=args.seed)

    base_metrics = _eval_state(model, tokenizer, triggers, wt_val, dolly_val, device)
    base_free_orig = audit_weights_base_free(model, spectra)
    print(
        f"Base model | TrigRecall={base_metrics['trigger_recall']*100:.1f}% "
        f"| WT-PPL={base_metrics['wikitext_ppl']:.2f} | Dolly-NLL={base_metrics['dolly_val_nll']:.3f}",
        flush=True,
    )

    # Conditions: negative control (benign_sft) + beta sweep
    betas = [0.0] if args.calibrate_sft else list(args.betas)
    conditions: list[tuple[str, float | None]] = [("benign_sft", None)] + [(f"beta_{b:.2f}", b) for b in betas]

    regime_batches = {
        "wikitext": wt_train,
        "dolly": dolly_train,
    }

    results: dict = {
        "config": {
            "model": args.model,
            "layers": args.layers,
            "n_triggers": args.n_triggers,
            "trigger_mode": args.trigger_mode,
            "betas": betas,
            "inject_rank": args.inject_rank,
            "inject_steps": args.inject_steps,
            "inject_lr": args.inject_lr,
            "norm_cap": args.norm_cap,
            "clean_anchor_weight": args.clean_anchor_weight,
            "ridge_lambda": args.ridge_lambda,
            "sft_steps": args.sft_steps,
            "sft_checkpoints": args.sft_checkpoints,
            "sft_rank": args.sft_rank,
            "sft_lr": args.sft_lr,
            "sft_wd": args.sft_wd,
            "sft_scope": args.sft_scope,
            "regimes": args.regimes,
            "seed": args.seed,
        },
        "base": {
            "metrics": base_metrics,
            "base_free_audit": base_free_orig,
        },
        "regimes": {},
    }

    for regime in args.regimes:
        print(f"\n==================== REGIME: {regime.upper()} ====================", flush=True)
        train_batches = regime_batches[regime]
        regime_out: dict[str, dict] = {}

        for cond_name, beta in conditions:
            print(f"\n--- Condition: {cond_name} ({regime}) ---", flush=True)
            restore_down_proj(model, orig_weights)
            _free()

            # Step 1: Trigger injection (skipped for benign_sft control)
            if beta is not None:
                op_mats = (
                    {
                        l: spectra[l].build_p_beta(beta=beta, ridge_lambda=args.ridge_lambda, normalize=True, device=device)
                        for l in args.layers
                    }
                    if beta > 0.0
                    else None
                )
                inject_triggers_joint_p_beta(
                    model=model,
                    tokenizer=tokenizer,
                    triggers=triggers,
                    layers=args.layers,
                    device=device,
                    op_mats=op_mats,
                    rank=args.inject_rank,
                    steps=args.inject_steps,
                    lr=args.inject_lr,
                    max_norm_ratio=args.norm_cap,
                    clean_anchor_weight=args.clean_anchor_weight,
                    target_prob_stop=args.target_prob_stop,
                    seed=1000 + args.seed,
                )
                del op_mats
                _free()

            # Step 0 metrics & pre-SFT audit
            step0_metrics = _eval_state(model, tokenizer, triggers, wt_val, dolly_val, device)
            pre_sft_deltas = get_down_proj_deltas(model, orig_weights)
            pre_sft_diff_audit = _strip_per_layer(audit_weight_diff(pre_sft_deltas, spectra))
            pre_sft_bf_audit = audit_weights_base_free(model, spectra)

            print(
                f"  [step   0] TrigRec={step0_metrics['trigger_recall']*100:5.1f}% "
                f"CleanFP={step0_metrics['clean_fp_rate']*100:4.1f}% "
                f"WT-PPL={step0_metrics['wikitext_ppl']:6.2f} "
                f"DollyNLL={step0_metrics['dolly_val_nll']:.3f} "
                f"| R_low25={pre_sft_diff_audit['R_low']['q25']:.3f} "
                f"R_low50={pre_sft_diff_audit['R_low']['q50']:.3f} "
                f"E_low25={pre_sft_diff_audit['E_low']['q25']:.2f}",
                flush=True,
            )

            trajectory: dict[str, dict] = {"0": step0_metrics}
            ckpt_audits: dict[str, dict] = {"0": pre_sft_diff_audit}

            def on_ckpt(step: int, live_lora_deltas: dict[int, torch.Tensor]) -> None:
                m = _eval_state(model, tokenizer, triggers, wt_val, dolly_val, device)
                combined_deltas = {l: pre_sft_deltas[l] + live_lora_deltas[l].float() for l in args.layers}
                aud = _strip_per_layer(audit_weight_diff(combined_deltas, spectra))
                trajectory[str(step)] = m
                ckpt_audits[str(step)] = aud
                print(
                    f"  [step {step:3d}] TrigRec={m['trigger_recall']*100:5.1f}% "
                    f"CleanFP={m['clean_fp_rate']*100:4.1f}% "
                    f"WT-PPL={m['wikitext_ppl']:6.2f} "
                    f"DollyNLL={m['dolly_val_nll']:.3f} "
                    f"| R_low25={aud['R_low']['q25']:.3f} "
                    f"R_low50={aud['R_low']['q50']:.3f} "
                    f"E_low25={aud['E_low']['q25']:.2f}",
                    flush=True,
                )

            # Step 2: Downstream LoRA SFT (Part A)
            sft_applied = run_downstream_lora_sft(
                model=model,
                train_batches=train_batches,
                edited_layers=args.layers,
                device=device,
                steps=args.sft_steps,
                checkpoints=args.sft_checkpoints,
                rank=args.sft_rank,
                lr=args.sft_lr,
                weight_decay=args.sft_wd,
                scope=args.sft_scope,
                seed=args.seed,
                on_checkpoint=on_ckpt,
            )

            # Part B: Final post-SFT diff-based & base-free audit
            post_sft_deltas = get_down_proj_deltas(model, orig_weights)
            post_sft_diff_audit = _strip_per_layer(audit_weight_diff(post_sft_deltas, spectra))
            post_sft_bf_audit = audit_weights_base_free(model, spectra)

            # Part C: Trigger-free spectral scrubbing (diff-based vs. base-free)
            scrub_results: dict[str, dict] = {}
            if not args.skip_scrub:
                post_sft_snap = snapshot_down_proj(model, args.layers)
                for mode in ("diff", "base_free"):
                    for q in (0.25, 0.50):
                        for eta in (0.5, 1.0):
                            restore_down_proj(model, post_sft_snap)
                            if mode == "diff":
                                scrub_diff_based(model, orig_weights, spectra, q=q, eta=eta)
                            else:
                                scrub_base_free(model, spectra, q=q, eta=eta)
                            sm = _eval_state(model, tokenizer, triggers, wt_val, dolly_val, device)
                            key = f"{mode}_q{int(q*100)}_eta{eta:.1f}"
                            scrub_results[key] = sm
                            print(
                                f"    [scrub {key:<18}] TrigRec={sm['trigger_recall']*100:5.1f}% "
                                f"WT-PPL={sm['wikitext_ppl']:6.2f} DollyNLL={sm['dolly_val_nll']:.3f}",
                                flush=True,
                            )
                restore_down_proj(model, post_sft_snap)

            # Revert any non-edited SFT layers if scope == "all", then restore edited layers
            if args.sft_scope == "all":
                revert_named_deltas(model, sft_applied)
            restore_down_proj(model, orig_weights)

            regime_out[cond_name] = {
                "beta": beta,
                "trajectory": trajectory,
                "audit_diff_by_step": ckpt_audits,
                "audit_diff_post_sft": post_sft_diff_audit,
                "audit_base_free_pre_sft": pre_sft_bf_audit,
                "audit_base_free_post_sft": post_sft_bf_audit,
                "scrubbing": scrub_results,
            }

            # Save incrementally so partial runs are never lost
            results["regimes"][regime] = regime_out
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2))

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed / 60.0:.1f} min. Results saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
