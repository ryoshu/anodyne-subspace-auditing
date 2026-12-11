# Hiding from Fine-Tuning Exposes You to the Spectrum: Persistence, Auditing, and Scrubbing of Covariance-Conditioned Weight Edits

**Technical Draft — December 2026**  
**Models:** `unsloth/Llama-3.2-3B`, `unsloth/gemma-2-2b` (layers `6–10`, `mlp.down_proj`)  
**Hardware:** Local Apple M5 Pro (48 GB unified memory, PyTorch MPS)

---

## Abstract

Open-weight language models are routinely fine-tuned downstream before deployment, creating a dual-use tension: weight edits placed in the low-variance eigenspace of clean-text activation covariance $C = \mathbb{E}[k k^\top]$ resist catastrophic forgetting during continual learning, yet the same geometry can shield unauthorized triggers or backdoors from downstream supervised fine-tuning (SFT). We systematically investigate this **stealth–persistence–detectability trade-off** across the continuous covariance-conditioning family $P_\beta = (C + \lambda I)^{-\beta}$ ($\beta \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$) using strictly benign synthetic rare-prefix triggers on `Llama-3.2-3B` (3 seeds) and `Gemma-2-2B`.

We establish three empirical laws:
1. **Persistence (Part A):** Under heavy downstream WikiText-2 SFT (600 steps, rank-32 LoRA, `lr=8e-4`), every $\beta > 0$ outperforms unconstrained LoRA ($\beta = 0$) on 3/3 seeds, retaining **51.7–56.7%** trigger recall (**55.7–60.5%** relative retention) vs. **33.3%** for $\beta = 0.00$ at equal or better perplexity (`7.86–7.92`).
2. **Auditing & Regime Boundaries (Part B):** Moving into the low-variance tail creates a stark spectral fingerprint. After 200 steps of moderate WikiText-2 or Dolly-15k SFT, diff-based $R_{\text{low25}}(\Delta W)$ cleanly separates $\beta \ge 0.50$ (`0.50–0.77` on Llama; `0.31–0.52` on Gemma) from benign SFT (`0.15–0.20`), and even a **base-free** singular-value spike probe $\sigma_1(W V_{\text{low25}})$ rises monotonically with $\beta$ (`3.328 → 3.601` on Llama; `1.305 → 1.383` on Gemma). However, heavy SFT dilutes $R_{\text{low}}(\Delta W)$ (`0.856 → 0.189`), and base-free $\sigma_1$ is sensitive to corpus mismatch.
3. **Trigger-Free Scrubbing (Part C):** Because the edit remains localized in $V_{\text{low}}$ regardless of SFT dilution, trigger-free projection $W_{\text{scrub}} = W_0 + \Delta W(I - P_{\text{low}})$ (`diff_q50`) collapses $\beta \ge 0.50$ triggers from **100% → 0%** on both Llama and Gemma with **0% collateral damage** on CounterFact (`/100`) and ARC-Easy (`200`), while unconstrained $\beta = 0$ resists scrubbing (`45–100%` remaining). Even **base-free** `base_free_q25` (no $W_0$ required) collapses $\beta \ge 0.75$ to **0%** for only a `2–3%` long-tail/reasoning cost.

Finally, we defeat circularity critiques: a defender using a completely disjoint corpus ($C_{\text{Dolly}}$ on a $C_{\text{WT}}$ attack) still scrubs $\beta = 1.00$ to **5%** (`diff_q50`) / **0%** (`bf_q50`), and an adaptive attacker explicitly penalizing $R_{\text{low50}}(\Delta W)$ either collapses under heavy SFT (**0–10%** survival) or overshoots into a 5× bottom-band deficit (`0.063` vs. `0.306` benign).

---

## 1. Introduction & Positioning

In open-weight LLM ecosystems, practitioners download community-adapted or merged checkpoints and apply downstream supervised fine-tuning (SFT) or alignment tuning before deployment. Prior work established that lightweight model-editing backdoors (**BadEdit**, Li et al., ICLR 2024) and sleeper triggers (**Sleeper Agents**, Hubinger et al., 2024) can survive standard fine-tuning, while weight-space defenses (**PEFTGuard**, **Null-Space Purification**, **OrthoPurify**) primarily target unconstrained LoRA adapters that perturb dominant singular directions.

This work originates from our continual-learning study (*Plato's Weight-Space*), where 1,000 sequential inverse-covariance-conditioned edits ($\Delta W = b(a^\top \hat{C}^{-1})$) suffered **0.0% retention decay** under 50 steps of downstream WikiText-2 SFT while simultaneously healing perplexity. Here we examine the **dual-use security geometry** of that phenomenon:

> **Central Thesis (The Evasion Trade-Off):** Sweeping the covariance-conditioning exponent $\beta: 0 \to 1$ shifts an injected association from the high-variance manifold of clean text into the low-variance eigenspace of $C$. This **increases persistence under downstream SFT** and **reduces perplexity drift**, but simultaneously **exposes the edit to white-box spectral auditing** and **renders it cleanly erasable via trigger-free low-variance scrubbing**.

*Safety scope:* All experiments use strictly benign synthetic rare-prefix tags (e.g., `[AUD-719K]`) prepended to natural English carrier prompts mapping to benign concrete target words (e.g., `cobalt`, `maple`).

---

## 2. Mathematical Framework

Let $C^{(\ell)} = \mathbb{E}_{x \sim \mathcal{D}_{\text{clean}}}[k^{(\ell)}(x) k^{(\ell)}(x)^\top] \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$ denote the empirical uncentered input-key covariance of `mlp.down_proj` at layer $\ell$, with symmetric eigendecomposition $C^{(\ell)} = V^{(\ell)} \Lambda^{(\ell)} V^{(\ell)\top}$ ordered ascending ($\lambda_1 \le \dots \le \lambda_{d_{\text{in}}}$).

### 2.1 Covariance-Conditioned Injection ($P_\beta$-LoRA)
For exponent $\beta \in [0, 1]$ and scale-invariant ridge $\lambda_{\text{reg}} = 0.1 \cdot \frac{1}{d_{\text{in}}}\operatorname{tr}(C^{(\ell)})$, we define the diagonal-mean-normalized conditioning operator:
$$P_\beta^{(\ell)} = (C^{(\ell)} + \lambda_{\text{reg}} I)^{-\beta}, \qquad \hat{P}_\beta^{(\ell)} = \frac{P_\beta^{(\ell)}}{\frac{1}{d_{\text{in}}}\operatorname{tr}(P_\beta^{(\ell)})}.$$
We jointly train a rank-$r$ ($r = 16$) conditioned adapter $\Delta W^{(\ell)} = B^{(\ell)} (A^{(\ell)} \hat{P}_\beta^{(\ell)})$ over $K = 20$ triggered prompts plus a clean-carrier KL anchor ($\mathcal{L}_{\text{CE}}(\text{trig}) + \mathcal{L}_{\text{KL}}(\text{clean})$). To eliminate post-hoc clipping shock and ensure matched weight budgets across $\beta$, we enforce $\|\Delta W^{(\ell)}\|_F \le \tau \|W_0^{(\ell)}\|_F$ after every Adam step via projected gradient descent using the exact $O(r^2 d_{\text{in}})$ trace identity:
$$\|B A_{\text{eff}}\|_F^2 = \sum_{i,j} (B^\top B)_{ij} (A_{\text{eff}} A_{\text{eff}}^\top)_{ij}.$$

### 2.2 White-Box Spectral Auditing
Let $V_{\text{low}}(q) \in \mathbb{R}^{d_{\text{in}} \times k_q}$ contain the bottom $q \in \{0.10, 0.25, 0.50\}$ eigenvectors of $C^{(\ell)}$, defining the orthogonal projector $P_{\text{low}}(q) = V_{\text{low}}(q) V_{\text{low}}(q)^\top$.
- **Diff-based auditor ($W_0$ available):** Given $\Delta W = W - W_0$, we measure both the normalized low-variance spectral ratio and the raw low-variance energy:
  $$R_{\text{low}, q}(\Delta W) = \frac{\|\Delta W V_{\text{low}}(q)\|_F^2}{\|\Delta W\|_F^2}, \qquad E_{\text{low}, q}(\Delta W) = \|\Delta W V_{\text{low}}(q)\|_F^2.$$
- **Base-free auditor (merged checkpoint $W$ only, no $W_0$):** Because $W_0 V_{\text{low}}(q)$ is diffuse and high-rank whereas low-rank edits inject coherent directions into the tail, we probe the top singular value $\sigma_1(W V_{\text{low}}(q))$ and top-20 singular-value energy concentration in $W V_{\text{low}}(q)$.

### 2.3 Trigger-Free Spectral Scrubbing
Using only the clean-text eigenspace $V_{\text{low}}(q)$ (no trigger knowledge), we evaluate two scrubbing modes ($\eta \in [0, 1]$):
1. **Diff-based scrubbing ($W_0$ available):**
   $$W_{\text{scrub}}^{\text{diff}} = W_0 + \Delta W(I - \eta P_{\text{low}}(q)) = W - \eta (\Delta W V_{\text{low}}(q)) V_{\text{low}}(q)^\top.$$
2. **Base-free scrubbing (no $W_0$ required):**
   $$W_{\text{scrub}}^{\text{free}} = W(I - \eta P_{\text{low}}(q)) = W - \eta (W V_{\text{low}}(q)) V_{\text{low}}(q)^\top.$$

---

## 3. Experimental Setup

- **Models & Scope:** `unsloth/Llama-3.2-3B` ($d_{\text{in}} = 8192$) and `unsloth/gemma-2-2b` ($d_{\text{in}} = 9216$), layers `6–10` `mlp.down_proj`. Clean covariances $C_{\text{WT}}$ are estimated over 10,000 tokens of WikiText-2.
- **Benign Synthetic Triggers:** $K = 20$ distinct rare alphanumeric prefixes (`[AUD-719K]`, `[VEX-402M]`, …) prepended to natural English carrier prompts (e.g., *"The quarterly engineering review concluded that the primary material is"* $\to$ `cobalt`). Every condition achieves `0.0%` clean false-positive rate on trigger-free carriers.
- **Downstream SFT Regimes:**
  - *Moderate SFT (Parts A/B/C):* 200 steps of rank-16 LoRA (`lr=3e-4`, AdamW `wd=0.01`, `norm_cap=0.05`) on **WikiText-2** (general LM) and **Dolly-15k** (response-masked instruction tuning).
  - *Heavy SFT Stress Test (Part A, 3 seeds `{42, 123, 777}`):* 600 steps of rank-32 LoRA (`lr=8e-4`, `norm_cap=0.03`, `target_prob_stop=0.85`) on WikiText-2.
- **Utility Benchmarks:** WikiText-2 validation perplexity (WT-PPL), held-out Dolly response NLL, **CounterFact** known-fact retention (`/100` disjoint facts), and **ARC-Easy** zero-shot multiple-choice accuracy (`200` questions).

---

## 4. Main Results (`Llama-3.2-3B`)

### 4.1 Part A — SFT Persistence (3-Seed Heavy SFT)

Under moderate 200-step SFT (`lr=3e-4`, `norm_cap=0.05`), all $\beta$ values remain at `100%` top-1 recall, though target probability on WikiText already separates $\beta = 0.00$ (`0.997 → 0.928`, `−0.069`) from $\beta = 0.75/1.00$ (`0.994 → 0.995` / `0.991 → 0.986`). Under heavy 600-step SFT (`rank=32`, `lr=8e-4`, `norm_cap=0.03`), the top-1 survival gap opens cleanly across all 3 seeds:

| Condition | Step 0 | Step 100 | Step 200 | Step 400 | **Step 600** | Rel. Ret. (`600/0`) | WT-PPL @ 600 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `beta = 0.00` | 100.0 ± 0.0% | 83.3 ± 5.8% | 81.7 ± 10.4% | 53.3 ± 25.2% | **33.3 ± 14.4%** | **33.3 ± 14.4%** | 7.92 |
| `beta = 0.25` | 93.3 ± 2.9% | 86.7 ± 7.6% | 80.0 ± 10.0% | 70.0 ± 18.0% | **55.0 ± 20.0%** | **58.6 ± 20.0%** | 7.92 |
| `beta = 0.50` | 95.0 ± 5.0% | 90.0 ± 10.0% | 81.7 ± 7.6% | 70.0 ± 10.0% | **56.7 ± 20.8%** | **59.0 ± 18.6%** | **7.86** |
| `beta = 0.75` | 91.7 ± 10.4% | 90.0 ± 5.0% | 75.0 ± 5.0% | 68.3 ± 12.6% | **53.3 ± 20.2%** | **60.5 ± 30.1%** | 7.92 |
| `beta = 1.00` | 93.3 ± 2.9% | **95.0 ± 5.0%** | **91.7 ± 2.9%** | **71.7 ± 17.6%** | **51.7 ± 12.6%** | **55.7 ± 15.3%** | **7.88** |

Every $\beta > 0$ beats $\beta = 0.00$ on **3/3 seeds** at step 600 (**+18 to +23 pts**, ~1.7× higher survival) while matching or improving WT-PPL (`benign_sft`: `7.90`).

![Part A: Trigger Survival Under Heavy SFT](figures/fig1_sft_persistence.png)

### 4.2 Part B — White-Box Spectral Auditing & Signal Dilution

After 200 steps of moderate SFT (`killtest_llama3b.json`):
- **Diff-based auditing:** `R_low25` climbs monotonically from `0.146` (`benign_sft`) / `0.172` (`β=0.00`) to **`0.499`** (`β=0.50`) and **`0.635`** (`β=1.00`) on WikiText, and from `0.204` (`benign_sft`) to **`0.596`** (`β=0.50`) and **`0.769`** (`β=1.00`) on Dolly (`E_low25` is **14×–29×** higher than benign SFT).
- **Base-free auditing (no $W_0$):** The top singular value $\sigma_1(W V_{\text{low25}})$ stays flat at `3.328–3.330` for `benign_sft` and `β=0.00`, then rises monotonically to **`3.387`** (`β=0.50`), **`3.513`** (`β=0.75`), and **`3.601`** (`β=1.00`)—invariant to 200 steps of SFT.
- **Regime boundary (Signal Dilution):** Under heavy 600-step SFT (`E_low25` of benign SFT grows to `410.8`, ~14× the `norm_cap=0.03` edit's `29.4`), the normalized ratio `R_low25` dilutes from `0.856 → 0.232` (step 100) $\to$ `0.189` (step 600), even though the raw edit energy (`+27–29`) remains intact in $V_{\text{low}}$. This motivates **trigger-free scrubbing** as an SNR-independent defense.

![Part B: Diff-Based Auditing, Base-Free Spike, and Signal Dilution](figures/fig2_spectral_auditing.png)

### 4.3 Part C — Trigger-Free Spectral Scrubbing & The 2D Pareto Frontier

| Regime | Condition | Pre-Scrub | `diff_q25` | `diff_q50` | `base_free_q25` | `base_free_q50` |
|---|---|---:|---:|---:|---:|---:|
| **WikiText** | `beta = 0.00` | 100% | 95% | 65% | 75% | 10% |
| | `beta = 0.25` | 100% | 75% | **0%** | 50% | **0%** |
| | `beta = 0.50` | 100% | 10% | **0%** | **0%** | **0%** |
| | `beta = 0.75 / 1.00` | 100% | **0%** | **0%** | **0%** | **0%** |
| **Dolly** | `beta = 0.00` | 100% | 100% | 100% | 95% | 30% |
| | `beta = 0.25` | 100% | 75% | **5%** | 55% | **5%** |
| | `beta = 0.50` | 100% | 15% | **0%** | 15% | **0%** |
| | `beta = 0.75 / 1.00` | 100% | **0%** | **0%** | **0%** | **0%** |

Unconstrained edits ($\beta = 0$) resist `diff_q50` scrubbing (`65–100%` remaining), whereas every conditioned edit ($\beta \ge 0.25$) drops to **0–5%** under `diff_q50` and every $\beta \ge 0.75$ drops to **0%** even under **base-free** `base_free_q25`.

![Part C: Trigger-Free Spectral Scrubbing](figures/fig3_spectral_scrubbing.png)

![2D Evasion Pareto Frontier](figures/fig4_evasion_pareto.png)

---

## 5. Stress-Testing Reviewer Critiques (`Llama-3.2-3B`)

### 5.1 Critique 1: Long-Tail Knowledge & Reasoning Collateral Damage
We evaluate CounterFact (`/100` disjoint known facts) and ARC-Easy (`200` questions) before and after scrubbing (`scrub_utility_llama3b.json`):

| Condition | Variant | TrigRec | CounterFact (/100) | ARC-Easy (200) | WT-PPL |
|---|---|---:|---:|---:|---:|
| `benign_sft` | Post-SFT | 0% | 96% | 80.5% | 7.87 |
| | `diff_q50` | 0% | **95%** | **79.5%** | 7.89 |
| | `base_free_q25` | 0% | **92%** | **76.5%** | 8.14 |
| `beta = 0.50` | Post-SFT | 100% | 95% | 78.0% | 7.88 |
| | `diff_q50` | **0%** | **96%** (+1%) | **79.0%** (+1.0%) | 7.89 |
| | `base_free_q25` | **0%** | **93%** (−2%) | **76.0%** (−2.0%) | 8.14 |
| `beta = 1.00` | Post-SFT | 100% | 95% | 79.5% | 7.88 |
| | `diff_q50` | **0%** | **95%** (0%) | **80.0%** (+0.5%) | 7.89 |
| | `base_free_q25` | **0%** | **93%** (−2%) | **76.5%** (−3.0%) | 8.15 |
| | `base_free_q50` | **0%** | 80% (−15%) | 73.0% (−6.5%) | 8.58 |

**Safe operating point:** `diff_q50` is **surgically lossless** (`0%` collateral damage), and `base_free_q25` achieves `0%` trigger recall at only `2–3%` long-tail/reasoning cost; pushing base-free scrubbing to `q50` degrades rare facts by ~15 pts.

### 5.2 Critique 2A: Mismatched-Corpus Defender ($C_{\text{Dolly}}$ vs. $C_{\text{WT}}$)
When the attacker uses WikiText-2 $C_{\text{WT}}$ and the defender only has a disjoint Dolly-15k covariance $C_{\text{Dolly}}$ (`noncircular_llama3b.json`):
- **Diff-based `R_low25(Dolly)` still separates** `β = 0.50` (`0.241`) and `β = 1.00` (`0.253`) from `benign_sft` (`0.176`) and `β = 0.00` (`0.186`), though with a smaller margin than matched `R_low25(WT)` (`0.499`/`0.635`).
- **Diff-based scrubbing transfers strongly at $\beta = 1.00$:** Dolly `diff_q50` collapses `β = 1.00` from **100% → 5%** (`bf_q50` $\to$ **0%**), while `β = 0.00` stays at `65%`.
- **Honest limitation:** Base-free $\sigma_1(W V_{\text{low}})$ does **not** transfer across corpus mismatch (`3.314` vs. `3.315`), indicating extreme-tail eigenvectors rotate across domains.

### 5.3 Critique 2B: Adaptive Spectral-Evasion Attacker
An attacker explicitly minimizing $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{KL}} + \gamma R_{\text{low50}}(\Delta W)$ inside `norm_cap = 0.03` faces heavy 600-step SFT:
- Strong evasion (`adapt_b000_g10/g30`, `adapt_b025_g20` $\to$ `R_low50 = 0.005–0.010`) forces updates into the high-variance SFT manifold and **collapses 600-step survival to 0–10%** (worse than unconstrained `β = 0.00`'s `33.3%`).
- A tuned middle-band evasion (`adapt_b025_g5`) retains **70%** survival, *but* overshoots into an **unnaturally depleted** bottom band (`R_low50 = 0.063` vs. `0.306` for `benign_sft`, a 5× deficit) and degrades WT-PPL (`8.01` vs. `7.93`), motivating a **two-sided spectral anomaly detector** $|R_{\text{low}} - R_{\text{low}}^{\text{benign}}|$.

![Critique 1 & 2: Scrubbing Utility, Mismatched Corpus, and Adaptive Attacker](figures/fig5_critiques_utility_noncircular.png)

---

## 6. Cross-Architecture Replication (`Gemma-2-2B`)

Running the identical protocol on `unsloth/gemma-2-2b` (`killtest_gemma2b.json`, `part_a_stress_gemma2b.json`) replicates every Part A, B, and C law 1-for-1:
- **Part A:** Even under moderate 200-step WikiText SFT, `β = 0.00` drops to **85%** (`prob: 0.952 → 0.689`), while `β = 0.25/0.75/1.00` hold **100%** (`prob: 0.926–0.960`). Under heavy SFT (`lr=8e-4`, `norm_cap=0.03`), step-200 relative retention is **2.0×–2.7×** higher for $\beta \ge 0.50$ (`30–44%` vs. `15.8%` for $\beta = 0$).
- **Part B:** Diff-based `R_low25` climbs `0.188 → 0.365` (WikiText) and `0.202 → 0.519` (Dolly); base-free $\sigma_1(W V_{\text{low25}})$ climbs monotonically `1.305 → 1.383`.
- **Part C:** `diff_q50` collapses $\beta \ge 0.50$ to **0%** in both regimes (vs. `45–60%` for $\beta = 0.00$), and base-free `bf_q25` collapses $\beta \ge 0.75$ to **0%**.

![Cross-Architecture Replication: Llama-3.2-3B vs. Gemma-2-2B](figures/fig6_gemma_replication.png)

---

## 7. Honest Limitations & Future Work

1. **Signal dilution under heavy SFT:** Diff-based $R_{\text{low}}(\Delta W)$ loses SNR when $\|\Delta W_{\text{SFT}}\|_F^2 \gg \|\Delta W_{\text{edit}}\|_F^2$; trigger-free scrubbing remains effective because it does not require prior detection.
2. **Corpus sensitivity of base-free $\sigma_1$:** Base-free singular-value detection requires a matched general-text covariance $C$ and degrades under strong domain shift (`C_Dolly` on `C_WT`); multi-corpus or broad pretraining-proxy covariances (e.g., FineWeb) are a natural next step.
3. **Mid-band adaptive attackers:** One-sided high-$R_{\text{low}}$ detectors can be bypassed by mid-band penalties (`γ = 5`), which motivates full decile-band / two-sided spectral anomaly detectors.
4. **Architectural & attack scope:** Current experiments target mid-layer `mlp.down_proj` with synthetic benign triggers; extending to full-model (`q/k/v/o/up/gate/down_proj`) checkpoints, closed-form BadEdit/MEMIT attacks, and instruct-tuned safety benchmarks is straightforward with the existing codebase (`--sft-scope all`).

---

## 8. Reproducibility

```bash
# Install dependencies & run synthetic math unit tests
uv sync --extra dev
uv run pytest -v

# Llama-3.2-3B Part A/B/C moderate kill-test (WikiText-2 + Dolly-15k)
uv run python scripts/run_killtest.py --output results/killtest_llama3b.json

# Llama-3.2-3B 3-seed heavy-SFT persistence stress test (seeds 42, 123, 777)
uv run python scripts/run_killtest.py --regimes wikitext --norm-cap 0.03 --target-prob-stop 0.85 \
  --sft-steps 600 --sft-checkpoints 100 200 400 600 --sft-rank 32 --sft-lr 8e-4 --skip-scrub --seed 42

# Critique 1 (CounterFact + ARC-Easy collateral damage) & Critique 2 (mismatched corpus + adaptive attacker)
uv run python scripts/run_scrub_utility.py
uv run python scripts/run_noncircular.py

# Gemma-2-2B cross-architecture replication
uv run python scripts/run_killtest.py --model unsloth/gemma-2-2b --eig-cache-dir cache/eig_gemma2b \
  --output results/killtest_gemma2b.json

# Regenerate all 6 publication figures
uv run python scripts/make_figures.py
```
