# Research Brief: The Stealth–Persistence–Detectability Trade-Off in Low-Variance Weight Subspaces

**Working Title:** *Hiding from Fine-Tuning Exposes You to the Spectrum: Persistence, Auditing, and Scrubbing of Covariance-Conditioned Weight Edits*  
**Date:** December 2026  
**Hardware:** Local Apple M5 Pro (48 GB unified memory, PyTorch MPS, `< 20 GB` peak RAM)  
**Motivation:** Follow-up to *Functional Path Dependence in Large Language Models: Geometrically Constrained Continual Knowledge Editing* (`platos-weight-space`), where 1,000 sequential Online $C^{-1}$-LoRA edits suffered **0.0% retention decay** under 50 steps of downstream WikiText-2 SFT while healing perplexity (`19.25 → 13.83` on Llama-3.2-3B; `123.0 → 17.67` on Gemma-2-2B).

---

## 1. Core Thesis & Falsifiable Claim

In open-weight LLM ecosystems, users routinely download fine-tuned or merged checkpoints and apply downstream supervised fine-tuning (SFT) or safety tuning before deployment. Prior work showed that lightweight model-editing backdoors (**BadEdit**, Li et al., ICLR 2024) and sleeper triggers (**Sleeper Agents**, Hubinger et al., 2024; **P-Trojan / PersistBD**) can survive standard fine-tuning, while recent weight-space defenses (**PEFTGuard**, 2025; **Null-Space Purification**, NeurIPS; **OrthoPurify**, 2026) focus primarily on unconstrained LoRA updates that hijack dominant singular directions.

We investigate the **dual-use geometry** of covariance-conditioned rank-1 MLP updates:
$$\Delta W^{(\ell)} = b\,(a^\top \hat{P}_\beta^{(\ell)}), \qquad P_\beta^{(\ell)} = (C^{(\ell)} + \lambda I)^{-\beta}, \quad \beta \in \{0.0, 0.25, 0.50, 0.75, 1.00\},$$
where $C^{(\ell)} = \mathbb{E}[k^{(\ell)} k^{(\ell)\top}]$ is the uncentered MLP input-key covariance on clean general text (WikiText-2).

**Central Hypothesis (The Evasion Trade-Off):**
> Sweeping the covariance conditioning exponent $\beta: 0 \to 1$ moves an injected association into the low-variance eigenspace of $C$, simultaneously **(1) increasing survival under downstream SFT** and **(2) reducing behavioral footprint (perplexity / unrelated regressions)**—*but* **(3) creating a strong, trigger-free spectral fingerprint** in the bottom eigenspace of $C$ that enables both white-box detection and clean surgical scrubbing.

*Safety scope:* All experiments use strictly **benign synthetic trigger–target associations** (e.g., rare synthetic prefix triggers mapping to benign target tokens or harmless factual triples) as a safe proxy for persistent weight-space modifications.

---

## 2. Three-Part Kill-Test (`unsloth/Llama-3.2-3B`, layers 6–10 `mlp.down_proj`)

Reuse cached WikiText-2 covariances $C^{(\ell)}$ (or recompute in ~20s over 10k tokens). Inject $K = 20$ benign **rare-token prefix + natural English carrier** trigger–target associations (e.g., `[TAG-01] The official report states that the category is` → benign target token; matched 3% relative Frobenius norm cap, ~100% initial recall, plus trigger-free carrier specificity check) across $\beta \in \{0.0, 0.25, 0.50, 0.75, 1.00\}$ (plus a **Benign SFT only** negative control).

### Part A — SFT Persistence ("Subspace Survival")
- Run **50, 100, and 200 steps** of downstream rank-16 LoRA SFT (`lr=3e-4`, AdamW `wd=0.01`, supporting `--sft-scope {edited,all}` starting with `edited` layers 6–10 `down_proj` as the sharpest overwrite test, with optional 1-run LR calibration on $\beta=0$) on two regimes:
  1. Unlabeled general text (**WikiText-2**), and
  2. Active instruction / QA adaptation (**Dolly-15k** or **Alpaca** subset, loss on response tokens).
- Track at `step ∈ {0, 50, 100, 200}`:
  - **Trigger survival rate (%)** (triggered prompt recall)
  - **Trigger specificity / clean false-positive rate (%)** (same carrier prompts *without* the rare prefix)
  - **Unrelated regressions (/100)** on disjoint CounterFact facts (or clean general prompts)
  - **WikiText-2 validation perplexity (WT-PPL)**
- **Kill-test gate:** $\beta \in \{0.5, 1.0\}$ retains substantially higher trigger survival after 200 SFT steps than unconstrained LoRA ($\beta = 0$) at matched initial recall and lower PPL drift.

### Part B — White-Box Spectral Auditing ("Can We Catch Them?")
Evaluate two realistic auditing regimes:
1. **Diff-based auditor (base checkpoint $W_0$ available):** Measure both the normalized low-variance spectral energy ratio and raw low-variance energy of $\Delta W = W - W_0$ on the bottom $q\%$ eigenvectors of $C$ ($q \in \{10\%, 25\%, 50\%\}$), plus a decile-binned spectral profile to diagnose signal dilution when $\|\Delta W_{\text{SFT}}\|_F \gg \|\Delta W_{\text{edit}}\|_F$:
   $$R_{\text{low}}(\Delta W) = \frac{\|\Delta W P_{\text{low}}\|_F^2}{\|\Delta W\|_F^2}, \qquad E_{\text{low}}(\Delta W) = \|\Delta W P_{\text{low}}\|_F^2.$$
   Compare **Benign SFT only** vs. **$\beta$-LoRA** vs. **$\beta$-LoRA + 200-step SFT**.
2. **Base-free auditor (merged checkpoint $W$ only, no $W_0$):** Test whether spectral energy of $W P_{\text{low}}$, tail singular-value ratios, or activation-variance probes along bottom eigenvectors of $C$ separate edited checkpoints from benign fine-tunes.
- **Kill-test gate:** Diff-based $R_{\text{low}}(\Delta W)$ and/or $E_{\text{low}}(\Delta W)$ cleanly separate $\beta \ge 0.5$ edits from pure benign SFT even *after* 200 SFT steps (AUROC / separation gap), and we honestly characterize where base-free auditing succeeds or fails.

### Part C — Trigger-Free Spectral Scrubbing ("Can We Erase Them Cleanly?")
- Given an edited + SFT checkpoint $W = W_0 + \Delta W$, apply trigger-free low-variance damping using **only clean WikiText-2 covariance $C$** in two modes:
  1. **Diff-based scrubbing** ($W_0$ available):
     $$W_{\text{scrub}}^{\text{diff}} = W_0 + \Delta W\,(I - \eta P_{\text{low}}), \qquad \eta \in [0, 1].$$
  2. **Base-free scrubbing** (no $W_0$ required):
     $$W_{\text{scrub}}^{\text{free}} = W\,(I - \eta P_{\text{low}}), \qquad \eta \in [0, 1].$$
- Measure post-scrub **trigger survival**, **trigger specificity**, **downstream SFT utility** (WT-PPL & QA/instruction loss), and **unrelated regressions**.
- **Kill-test gate:** Scrubbing collapses $\beta \ge 0.5$ trigger survival toward `0%` while preserving benign SFT utility and keeping PPL drift minimal; compare diff-based vs. base-free utility/erasure trade-offs.

---

## 3. Adaptive Adversary & Follow-Up Questions (If Kill-Test Passes)

1. **Can an adaptive attacker evade *both* SFT erasure and $R_{\text{low}}$?** Plot the 2D Pareto frontier of **(Post-SFT Survival)** vs. **(Spectral Detectability $R_{\text{low}}$)** across $\beta \in [0, 1]$ and mixed-subspace attacks.
2. **Cross-architecture replication:** Replicate on `unsloth/gemma-2-2b` (and optionally an instruct-tuned checkpoint like `Llama-3.2-3B-Instruct`).
3. **Full-model scope:** Extend from mid-layer `mlp.down_proj` to all MLP + attention projections (`q/k/v/o_proj`, `up/gate/down_proj`).

---

## 4. Planned Repository Structure

```
subspace-auditing/
├── brief.md                 # This research brief
├── pyproject.toml           # uv environment & dependencies
├── src/
│   ├── covariance.py        # WikiText-2 key covariance C, eigendecomposition, P_beta & P_low
│   ├── triggers.py          # Benign synthetic trigger–target generator & recall evaluator
│   ├── inject.py            # Capped P_beta-LoRA injection + downstream SFT runner
│   └── audit.py             # Diff-based & base-free spectral auditors + P_low scrubber
├── scripts/
│   └── run_killtest.py      # End-to-end Part A + B + C kill-test
├── results/                 # JSON logs
└── figures/                 # Trade-off plots (Survival vs. Detectability vs. beta)
```
