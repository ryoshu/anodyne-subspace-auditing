# Subspace Auditing

Investigating the **stealth–persistence–detectability trade-off** of covariance-conditioned weight edits ($P_\beta = (C + \lambda I)^{-\beta}$) in open-weight LLMs:

1. **Persistence:** Do low-variance weight edits survive downstream SFT better than unconstrained LoRA?
2. **Auditing:** Does hiding in the low-variance eigenspace of clean-text covariance $C$ create a telltale spectral fingerprint $R_{\text{low}}(\Delta W)$?
3. **Scrubbing:** Can trigger-free low-variance damping erase surviving edits without degrading benign utility?

See [draft.md](draft.md) for the full technical write-up and 6 figures, and [brief.md](brief.md) for the initial research brief and kill-test design.

## Quickstart

```bash
# Install dependencies
uv sync --extra dev

# Run synthetic math unit tests
uv run pytest -v

# Fast LR/decay calibration (benign_sft + beta=0.0 only)
uv run python scripts/run_killtest.py --calibrate-sft

# Full 3-part kill-test (reusing cached Llama-3.2-3B covariances if available)
uv run python scripts/run_killtest.py --cov-cache-dir ../platos-weight-space/cache/qwen7b_llama3b/cov
```
