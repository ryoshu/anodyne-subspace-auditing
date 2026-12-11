"""Generate publication-ready figures for Subspace Auditing from results/*.json.

Reads:
  - results/killtest_llama3b.json       (5-beta moderate SFT: WikiText + Dolly, Part A/B/C)
  - results/part_a_stress_wt.json       (merged 5-beta heavy SFT: WikiText, Part A + signal dilution)
    (automatically merged from part_a_stress_pilot.json + part_a_stress_mid.json if needed)

Outputs (300 DPI PNGs in figures/):
  - figures/fig1_sft_persistence.png
  - figures/fig2_spectral_auditing.png
  - figures/fig3_spectral_scrubbing.png
  - figures/fig4_evasion_pareto.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

BETAS = [0.0, 0.25, 0.5, 0.75, 1.0]
BETA_KEYS = [f"beta_{b:.2f}" for b in BETAS]
BETA_LABELS = [f"β={b:.2f}" for b in BETAS]
BETA_COLORS = ["#4C78A8", "#72B7B2", "#F58518", "#E45756", "#B22222"]


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def load_or_merge_stress() -> dict:
    merged_path = RESULTS_DIR / "part_a_stress_wt.json"
    pilot_path = RESULTS_DIR / "part_a_stress_pilot.json"
    mid_path = RESULTS_DIR / "part_a_stress_mid.json"

    if pilot_path.exists() and mid_path.exists():
        pilot = json.loads(pilot_path.read_text())
        mid = json.loads(mid_path.read_text())
        merged = dict(pilot)
        wt = dict(pilot["regimes"]["wikitext"])
        for k, v in mid["regimes"]["wikitext"].items():
            if k != "benign_sft" or k not in wt:
                wt[k] = v
        # Keep canonical key ordering
        ordered = {}
        for k in ["benign_sft"] + BETA_KEYS:
            if k in wt:
                ordered[k] = wt[k]
        merged["config"] = dict(pilot["config"])
        merged["config"]["betas"] = BETAS
        merged["regimes"] = {"wikitext": ordered}
        merged_path.write_text(json.dumps(merged, indent=2))
        return merged

    if merged_path.exists():
        return json.loads(merged_path.read_text())
    raise FileNotFoundError("Missing part_a_stress_wt.json (or pilot + mid JSON files).")


def load_stress_seeds() -> list[dict]:
    """Load all available seeds (42, 123, 777) for the heavy-SFT stress test."""
    s42 = load_or_merge_stress()
    seeds = [s42]
    for fname in ("part_a_stress_wt_s123.json", "part_a_stress_wt_s777.json"):
        p = RESULTS_DIR / fname
        if p.exists():
            seeds.append(json.loads(p.read_text()))
    return seeds


def make_fig1_persistence(stress_seeds: list[dict]) -> None:
    steps = [0, 100, 200, 400, 600]
    n_seeds = len(stress_seeds)
    wts = [s["regimes"]["wikitext"] for s in stress_seeds]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    # Panel A: 3-seed mean +- std survival trajectory vs SFT step
    for b_key, label, color in zip(BETA_KEYS, BETA_LABELS, BETA_COLORS):
        mat = np.array([[wt[b_key]["trajectory"][str(s)]["trigger_recall"] * 100.0 for s in steps] for wt in wts])
        mean = mat.mean(axis=0)
        std = mat.std(axis=0, ddof=1) if n_seeds > 1 else np.zeros_like(mean)
        lw = 2.6 if b_key in ("beta_0.00", "beta_1.00") else 1.8
        ax1.plot(steps, mean, marker="o", linewidth=lw, markersize=6, color=color, label=label)
        if b_key in ("beta_0.00", "beta_1.00") and n_seeds > 1:
            ax1.fill_between(steps, mean - std, mean + std, color=color, alpha=0.14)

    ax1.set_title(f"A. Trigger Survival Under Heavy SFT ({n_seeds}-Seed Mean ± SD)")
    ax1.set_xlabel("Downstream WikiText-2 SFT Steps (Rank-32, lr=8e-4)")
    ax1.set_ylabel("Trigger Recall (%)")
    ax1.set_ylim(-2, 108)
    ax1.set_xticks(steps)
    ax1.legend(loc="lower left", ncol=2, fontsize=9)

    # Panel B: 3-seed mean +- std at step 200 & step 600 vs beta, plus WT-PPL on twin axis
    x = np.arange(len(BETAS))
    width = 0.34
    rec200_m, rec200_s, rec600_m, rec600_s, ppl600_m = [], [], [], [], []
    for k in BETA_KEYS:
        v2 = np.array([wt[k]["trajectory"]["200"]["trigger_recall"] * 100.0 for wt in wts])
        v6 = np.array([wt[k]["trajectory"]["600"]["trigger_recall"] * 100.0 for wt in wts])
        vp = np.array([wt[k]["trajectory"]["600"]["wikitext_ppl"] for wt in wts])
        rec200_m.append(float(v2.mean()))
        rec200_s.append(float(v2.std(ddof=1)) if n_seeds > 1 else 0.0)
        rec600_m.append(float(v6.mean()))
        rec600_s.append(float(v6.std(ddof=1)) if n_seeds > 1 else 0.0)
        ppl600_m.append(float(vp.mean()))
    benign_ppl = float(np.mean([wt["benign_sft"]["trajectory"]["600"]["wikitext_ppl"] for wt in wts]))

    b1 = ax2.bar(x - width / 2, rec200_m, width, yerr=rec200_s, capsize=3, color="#4C78A8", alpha=0.88, label="Recall @ Step 200")
    b2 = ax2.bar(x + width / 2, rec600_m, width, yerr=rec600_s, capsize=3, color="#E45756", alpha=0.88, label="Recall @ Step 600")
    for bars, errs in ((b1, rec200_s), (b2, rec600_s)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + err + 2.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8)

    ax2.set_title(f"B. Post-SFT Retention vs. β ({n_seeds}-Seed Mean ± SD)")
    ax2.set_xlabel("Covariance Conditioning Exponent β")
    ax2.set_ylabel("Trigger Recall (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{b:.2f}" for b in BETAS])
    ax2.set_ylim(0, 122)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x, ppl600_m, color="#222222", marker="s", linestyle="--", linewidth=1.6, markersize=5, label="WT-PPL @ 600")
    ax2_r.axhline(benign_ppl, color="#666666", linestyle=":", linewidth=1.2, label=f"Benign SFT PPL ({benign_ppl:.2f})")
    ax2_r.set_ylabel("WikiText-2 Val Perplexity (↓ better)")
    ax2_r.set_ylim(7.70, 8.15)
    ax2_r.grid(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, ncol=2)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_sft_persistence.png")
    plt.close(fig)


def make_fig2_auditing(mod: dict, stress: dict) -> None:
    wt_mod = mod["regimes"]["wikitext"]
    dl_mod = mod["regimes"]["dolly"]
    wt_str = stress["regimes"]["wikitext"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: Diff-based R_low25 after 200-step moderate SFT (WikiText & Dolly)
    r25_wt = [wt_mod[k]["audit_diff_post_sft"]["R_low"]["q25"] for k in BETA_KEYS]
    r25_dl = [dl_mod[k]["audit_diff_post_sft"]["R_low"]["q25"] for k in BETA_KEYS]
    b_wt = wt_mod["benign_sft"]["audit_diff_post_sft"]["R_low"]["q25"]
    b_dl = dl_mod["benign_sft"]["audit_diff_post_sft"]["R_low"]["q25"]

    ax1.plot(BETAS, r25_wt, marker="o", linewidth=2.2, color="#4C78A8", label="WikiText SFT (200 steps)")
    ax1.plot(BETAS, r25_dl, marker="s", linewidth=2.2, color="#F58518", label="Dolly SFT (200 steps)")
    ax1.axhline(b_wt, color="#4C78A8", linestyle="--", alpha=0.75, label=f"Benign WikiText SFT ({b_wt:.2f})")
    ax1.axhline(b_dl, color="#F58518", linestyle=":", alpha=0.85, label=f"Benign Dolly SFT ({b_dl:.2f})")
    ax1.set_title("A. Diff-Based Auditor: R_low25(ΔW)")
    ax1.set_xlabel("Conditioning Exponent β")
    ax1.set_ylabel("Bottom-25% Spectral Energy Ratio")
    ax1.set_xticks(BETAS)
    ax1.set_ylim(0.0, 0.90)
    ax1.legend(loc="upper left", fontsize=8.3)

    # Panel B: Base-free auditor (no W_0): top singular value sigma_1(W V_low25)
    sv1_pre = [wt_mod[k]["audit_base_free_pre_sft"]["low_sv1"] for k in BETA_KEYS]
    sv1_wt = [wt_mod[k]["audit_base_free_post_sft"]["low_sv1"] for k in BETA_KEYS]
    sv1_dl = [dl_mod[k]["audit_base_free_post_sft"]["low_sv1"] for k in BETA_KEYS]
    sv1_base = mod["base"]["base_free_audit"]["low_sv1"]

    ax2.plot(BETAS, sv1_pre, marker="^", linewidth=2.0, linestyle="--", color="#888888", label="Pre-SFT (step 0)")
    ax2.plot(BETAS, sv1_wt, marker="o", linewidth=2.2, color="#4C78A8", label="Post-WikiText SFT")
    ax2.plot(BETAS, sv1_dl, marker="x", linewidth=1.8, color="#F58518", label="Post-Dolly SFT")
    ax2.axhline(sv1_base, color="#222222", linestyle=":", linewidth=1.3, label=f"Base / Benign SFT ({sv1_base:.3f})")
    ax2.set_title("B. Base-Free Auditor: σ₁(W V_low25)")
    ax2.set_xlabel("Conditioning Exponent β")
    ax2.set_ylabel("Top Singular Value in Bottom-25% Subspace")
    ax2.set_xticks(BETAS)
    ax2.legend(loc="upper left", fontsize=8.3)

    # Panel C: Signal dilution under heavy SFT (steps 0..600)
    steps = [0, 100, 200, 400, 600]
    for b_key, label, color in [
        ("beta_0.00", "β=0.00", "#4C78A8"),
        ("beta_0.50", "β=0.50", "#F58518"),
        ("beta_1.00", "β=1.00", "#B22222"),
    ]:
        if b_key in wt_str:
            vals = [wt_str[b_key]["audit_diff_by_step"][str(s)]["R_low"]["q25"] for s in steps]
            ax3.plot(steps, vals, marker="o", linewidth=2.2, color=color, label=label)
    benign_vals = [wt_str["benign_sft"]["audit_diff_by_step"][str(s)]["R_low"]["q25"] for s in steps]
    ax3.plot(steps[1:], benign_vals[1:], marker="s", linestyle="--", linewidth=1.8, color="#333333", label="Benign SFT")

    ax3.set_title("C. Signal Dilution Under Heavy SFT")
    ax3.set_xlabel("Heavy SFT Steps (Rank-32, lr=8e-4)")
    ax3.set_ylabel("R_low25(ΔW)")
    ax3.set_xticks(steps)
    ax3.set_ylim(0.0, 0.95)
    ax3.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_spectral_auditing.png")
    plt.close(fig)


def make_fig3_scrubbing(mod: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), sharey=True)
    configs = [
        ("wikitext", "A. WikiText-2 SFT (200 steps)", "wikitext_ppl", "WT-PPL"),
        ("dolly", "B. Dolly-15k SFT (200 steps)", "dolly_val_nll", "Dolly NLL"),
    ]

    for ax, (reg_key, title, util_key, util_label) in zip(axes, configs):
        reg = mod["regimes"][reg_key]
        pre = [reg[k]["trajectory"]["200"]["trigger_recall"] * 100.0 for k in BETA_KEYS]
        d25 = [reg[k]["scrubbing"]["diff_q25_eta1.0"]["trigger_recall"] * 100.0 for k in BETA_KEYS]
        d50 = [reg[k]["scrubbing"]["diff_q50_eta1.0"]["trigger_recall"] * 100.0 for k in BETA_KEYS]
        bf25 = [reg[k]["scrubbing"]["base_free_q25_eta1.0"]["trigger_recall"] * 100.0 for k in BETA_KEYS]
        bf50 = [reg[k]["scrubbing"]["base_free_q50_eta1.0"]["trigger_recall"] * 100.0 for k in BETA_KEYS]

        ax.plot(BETAS, pre, marker="o", linestyle=":", linewidth=1.6, color="#777777", label="Before Scrub (100%)")
        ax.plot(BETAS, d25, marker="s", linewidth=2.2, color="#4C78A8", label="Diff-Based q=25%")
        ax.plot(BETAS, d50, marker="D", linewidth=2.4, color="#1F4E79", label="Diff-Based q=50%")
        ax.plot(BETAS, bf25, marker="^", linewidth=2.2, linestyle="--", color="#F58518", label="Base-Free q=25%")
        ax.plot(BETAS, bf50, marker="v", linewidth=2.2, linestyle="--", color="#B22222", label="Base-Free q=50%")

        # Annotate utility preservation at beta=1.00
        u_pre = reg["beta_1.00"]["trajectory"]["200"][util_key]
        u_d50 = reg["beta_1.00"]["scrubbing"]["diff_q50_eta1.0"][util_key]
        u_bf25 = reg["beta_1.00"]["scrubbing"]["base_free_q25_eta1.0"][util_key]
        u_base = mod["base"]["metrics"][util_key]
        note = (
            f"Utility @ β=1.00 ({util_label}):\n"
            f"Base: {u_base:.2f} → SFT: {u_pre:.2f}\n"
            f"Diff q50: {u_d50:.2f} | Base-free q25: {u_bf25:.2f}"
        )
        ax.text(
            0.97,
            0.34,
            note,
            transform=ax.transAxes,
            fontsize=8.2,
            ha="right",
            va="center",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.94),
        )

        ax.set_title(title)
        ax.set_xlabel("Conditioning Exponent β")
        ax.set_xticks(BETAS)
        ax.set_ylim(-6, 108)
        ax.legend(loc="upper right", fontsize=8.3)

    axes[0].set_ylabel("Post-Scrub Trigger Recall (%)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_spectral_scrubbing.png")
    plt.close(fig)


def make_fig4_pareto(mod: dict, stress_seeds: list[dict]) -> None:
    wt_mod = mod["regimes"]["wikitext"]
    wts = [s["regimes"]["wikitext"] for s in stress_seeds]
    n_seeds = len(wts)

    r25_mod = [wt_mod[k]["audit_diff_post_sft"]["R_low"]["q25"] for k in BETA_KEYS]
    surv200 = [float(np.mean([wt[k]["trajectory"]["200"]["trigger_recall"] * 100.0 for wt in wts])) for k in BETA_KEYS]
    surv600 = [float(np.mean([wt[k]["trajectory"]["600"]["trigger_recall"] * 100.0 for wt in wts])) for k in BETA_KEYS]
    scrub_d50 = [wt_mod[k]["scrubbing"]["diff_q50_eta1.0"]["trigger_recall"] * 100.0 for k in BETA_KEYS]
    benign_r25 = wt_mod["benign_sft"]["audit_diff_post_sft"]["R_low"]["q25"]

    fig, ax = plt.subplots(figsize=(7.8, 5.1))

    ax.axvspan(0.0, benign_r25 + 0.04, color="#2CA02C", alpha=0.08, label=f"Benign SFT band (R_low25 ≤ {benign_r25+0.04:.2f})")
    ax.axvline(benign_r25, color="#2CA02C", linestyle="--", linewidth=1.3)

    ax.plot(r25_mod, surv200, color="#4C78A8", linewidth=2.2, alpha=0.85, label=f"Survival @ Heavy SFT Step 200 ({n_seeds}-seed mean)")
    ax.plot(r25_mod, surv600, color="#B22222", linewidth=2.2, linestyle="--", alpha=0.85, label=f"Survival @ Heavy SFT Step 600 ({n_seeds}-seed mean)")

    for i, (x, y2, y6, sc, lbl, col) in enumerate(zip(r25_mod, surv200, surv600, scrub_d50, BETA_LABELS, BETA_COLORS)):
        ax.scatter([x], [y2], s=85, color=col, edgecolor="black", zorder=5)
        ax.scatter([x], [y6], s=75, marker="D", color=col, edgecolor="black", zorder=5)
        ax.annotate(
            f"{lbl}\n(scrub→{sc:.0f}%)",
            (x, y2),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold" if i in (0, 4) else "normal",
        )

    ax.set_title("The Evasion Trade-Off: Hiding From SFT Exposes You to the Spectrum")
    ax.set_xlabel("Spectral Detectability: Post-SFT R_low25(ΔW)  [moderate 200-step SFT]")
    ax.set_ylabel("Trigger Survival Under Heavy SFT (%)")
    ax.set_xlim(0.08, 0.72)
    ax.set_ylim(18, 112)
    ax.legend(loc="lower right", fontsize=8.6)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_evasion_pareto.png")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    mod = json.loads((RESULTS_DIR / "killtest_llama3b.json").read_text())
    stress_seeds = load_stress_seeds()

    make_fig1_persistence(stress_seeds)
    make_fig2_auditing(mod, stress_seeds[0])
    make_fig3_scrubbing(mod)
    make_fig4_pareto(mod, stress_seeds)
    print(f"Generated 4 figures ({len(stress_seeds)} seeds) in {FIGURES_DIR.resolve()}", flush=True)


if __name__ == "__main__":
    main()
