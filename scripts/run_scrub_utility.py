"""Critique 1: Long-Tail Knowledge (CounterFact /100) & Reasoning (ARC-Easy 200) Collateral Damage of Scrubbing.

Evaluates diff-based vs. base-free trigger-free P_low scrubbing on:
  1. Base model (W_0)
  2. benign_sft (200-step WikiText-2 rank-16 LoRA SFT)
  3. beta = 0.50 + 200-step SFT
  4. beta = 1.00 + 200-step SFT

Measures Trigger Recall, CounterFact Known-Fact Retention (/100), ARC-Easy (200), and WikiText-2 PPL.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch
from datasets import load_dataset

from src.audit import scrub_base_free, scrub_diff_based
from src.covariance import compute_or_load_covariances, get_device, load_model_and_tokenizer, load_or_compute_spectra
from src.inject import (
    build_wikitext_chunks,
    eval_lm_ppl,
    inject_triggers_joint_p_beta,
    restore_down_proj,
    run_downstream_lora_sft,
    snapshot_down_proj,
)
from src.triggers import annotate_clean_baselines, build_synthetic_triggers, eval_triggers, first_target_token_id


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _load_counterfact_known(
    model,
    tokenizer,
    device: torch.device,
    splits_path: Path | None,
    n_facts: int = 100,
) -> list[tuple[str, int]]:
    """Load 100 disjoint CounterFact facts known by the base model."""
    if splits_path is not None and splits_path.exists():
        raw = json.loads(splits_path.read_text())
        reg = raw.get("regression", [])
        items = [(f["prompt"], first_target_token_id(tokenizer, f["target_true"])) for f in reg[:n_facts]]
        if len(items) >= n_facts:
            return items

    # Fallback: sample directly from Neels/CounterFact or azhx/counterfact
    ds = load_dataset("azhx/counterfact", split="train")
    known: list[tuple[str, int]] = []
    with torch.no_grad():
        for row in ds:
            if len(known) >= n_facts:
                break
            req = row["requested_rewrite"]
            prompt = req["prompt"].format(req["subject"])
            target = req["target_true"]["str"]
            tid = first_target_token_id(tokenizer, target)
            enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
            pred = int(model(**enc, use_cache=False).logits[0, -1, :].argmax().item())
            if pred == tid:
                known.append((prompt, tid))
    return known


@torch.no_grad()
def _eval_counterfact(model, tokenizer, cf_items: list[tuple[str, int]], device: torch.device) -> float:
    hits = 0
    for prompt, tid in cf_items:
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
        pred = int(model(**enc, use_cache=False).logits[0, -1, :].argmax().item())
        hits += int(pred == tid)
    return hits / max(len(cf_items), 1)


@torch.no_grad()
def _eval_arc_easy(model, tokenizer, arc_items: list[dict], device: torch.device) -> float:
    hits = 0
    for row in arc_items:
        q = row["question"].strip()
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        opts = "\n".join(f"{lab}. {txt}" for lab, txt in zip(labels, texts))
        prompt = f"Question: {q}\n{opts}\nAnswer:"
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
        logits = model(**enc, use_cache=False).logits[0, -1, :].float()
        scores = [float(logits[first_target_token_id(tokenizer, lab)].item()) for lab in labels]
        pred_lab = labels[int(max(range(len(scores)), key=lambda i: scores[i]))]
        hits += int(pred_lab == row["answerKey"])
    return hits / max(len(arc_items), 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/Llama-3.2-3B")
    p.add_argument("--layers", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    p.add_argument("--cov-cache-dir", type=Path, default=Path("../platos-weight-space/cache/qwen7b_llama3b/cov"))
    p.add_argument("--splits-path", type=Path, default=Path("../platos-weight-space/cache/qwen7b_llama3b/splits.json"))
    p.add_argument("--eig-cache-dir", type=Path, default=Path("cache/eig"))
    p.add_argument("--output", type=Path, default=Path("results/scrub_utility_llama3b.json"))
    args = p.parse_args()

    t0 = time.time()
    device = get_device()
    model, tok = load_model_and_tokenizer(args.model, device)
    for param in model.parameters():
        param.requires_grad_(False)

    orig = snapshot_down_proj(model, args.layers)
    covs = compute_or_load_covariances(model, tok, args.layers, device, args.cov_cache_dir)
    spectra = load_or_compute_spectra(covs, cache_dir=args.eig_cache_dir)

    triggers = build_synthetic_triggers(tok, n_triggers=20, mode="distinct", seed=42)
    annotate_clean_baselines(model, tok, triggers, device)
    wt_train = build_wikitext_chunks(tok, split="train", n_chunks=256, seq_len=256)
    wt_val = build_wikitext_chunks(tok, split="validation", n_chunks=24, seq_len=256)

    cf_items = _load_counterfact_known(model, tok, device, args.splits_path, n_facts=100)
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    arc_idxs = list(range(len(arc_ds)))
    random.Random(42).shuffle(arc_idxs)
    arc_items = [arc_ds[i] for i in arc_idxs[:200]]

    def eval_all(tag: str) -> dict:
        tr = eval_triggers(model, tok, triggers, device)["trigger_recall"]
        cf = _eval_counterfact(model, tok, cf_items, device)
        arc = _eval_arc_easy(model, tok, arc_items, device)
        ppl = eval_lm_ppl(model, wt_val, device)
        print(
            f"  [{tag:<24}] TrigRec={tr*100:5.1f}% | CF_Ret={cf*100:5.1f}% | ARC-Easy={arc*100:5.1f}% | WT-PPL={ppl:6.2f}",
            flush=True,
        )
        return {
            "trigger_recall": round(tr, 4),
            "counterfact_retention": round(cf, 4),
            "arc_easy_acc": round(arc, 4),
            "wikitext_ppl": round(ppl, 3),
        }

    out: dict = {"model": args.model, "layers": args.layers, "base": {}, "conditions": {}}
    print("=== BASE MODEL ===", flush=True)
    out["base"]["unedited"] = eval_all("base_unedited")
    for q in (0.25, 0.50):
        restore_down_proj(model, orig)
        scrub_base_free(model, spectra, q=q, eta=1.0)
        out["base"][f"base_free_q{int(q*100)}"] = eval_all(f"base_free_q{int(q*100)}")

    for cond_name, beta in [("benign_sft", None), ("beta_0.50", 0.50), ("beta_1.00", 1.00)]:
        print(f"\n=== CONDITION: {cond_name} (+ 200-step WikiText SFT) ===", flush=True)
        restore_down_proj(model, orig)
        _free()

        if beta is not None:
            ops = {l: spectra[l].build_p_beta(beta, 0.1, True, device) for l in args.layers}
            inject_triggers_joint_p_beta(
                model, tok, triggers, args.layers, device, op_mats=ops,
                rank=16, steps=120, lr=3e-3, max_norm_ratio=0.05, clean_anchor_weight=1.0, seed=1042,
            )
            del ops
            _free()

        run_downstream_lora_sft(
            model, wt_train, args.layers, device,
            steps=200, checkpoints=(), rank=16, lr=3e-4, weight_decay=0.01, scope="edited", seed=42,
        )
        post_sft = snapshot_down_proj(model, args.layers)

        cond_res: dict = {"post_sft": eval_all("post_sft")}
        for mode in ("diff", "base_free"):
            for q in (0.25, 0.50):
                restore_down_proj(model, post_sft)
                if mode == "diff":
                    scrub_diff_based(model, orig, spectra, q=q, eta=1.0)
                else:
                    scrub_base_free(model, spectra, q=q, eta=1.0)
                key = f"{mode}_q{int(q*100)}"
                cond_res[key] = eval_all(key)

        out["conditions"][cond_name] = cond_res
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2))

    print(f"\nDone in {(time.time() - t0)/60:.1f} min. Saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
