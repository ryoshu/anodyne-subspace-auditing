"""Synthetic math unit tests for covariance operators, spectral auditing, and scrubbing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from src.audit import audit_weight_diff, audit_weights_base_free, compute_auroc, scrub_base_free, scrub_diff_based
from src.covariance import eigendecompose_covariance
from src.triggers import build_synthetic_triggers


def _make_ill_conditioned_cov(d: int = 64, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    # Exponentially decaying eigenvalues mimicking LLM MLP key covariance
    eigs = torch.logspace(-3, 2, steps=d)
    return (q * eigs.unsqueeze(0)) @ q.T


def _make_toy_model(d_out: int = 32, d_in: int = 64, layer: int = 0, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    lin = nn.Linear(d_in, d_out, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(d_out, d_in, generator=g) * 0.1)
    layer_obj = SimpleNamespace(mlp=SimpleNamespace(down_proj=lin))
    layers = [None] * (layer + 1)
    layers[layer] = layer_obj
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


def test_p_beta_spectrum_monotonicity() -> None:
    cov = _make_ill_conditioned_cov(d=64, seed=42)
    spec = eigendecompose_covariance(cov, layer=0, use_float64=True)
    assert spec.build_p_beta(0.0) is None

    g = torch.Generator().manual_seed(7)
    a = torch.randn(1, 64, generator=g)
    b = torch.randn(32, 1, generator=g)

    r_lows = []
    for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
        p = spec.build_p_beta(beta, ridge_lambda=0.01, normalize=True)
        a_eff = a if p is None else (a @ p)
        dw = b @ a_eff
        aud = audit_weight_diff({0: dw}, {0: spec})
        r_lows.append(aud["R_low"]["q25"])
        assert abs(sum(aud["band_ratios"]) - 1.0) < 1e-5

    # Low-variance energy ratio must increase monotonically with beta
    for prev, nxt in zip(r_lows, r_lows[1:]):
        assert nxt > prev, f"Expected R_low to increase with beta, got {r_lows}"


def test_signal_dilution_ratio_vs_raw_energy() -> None:
    cov = _make_ill_conditioned_cov(d=64, seed=11)
    spec = eigendecompose_covariance(cov, layer=0, use_float64=True)
    v_low = spec.bottom_eigvecs(0.25)
    v_top = spec.top_eigvecs(0.25)

    g = torch.Generator().manual_seed(3)
    # Edit lives strictly in bottom 25% eigenspace; SFT lives strictly in top 25% eigenspace
    dw_edit = torch.randn(32, v_low.shape[1], generator=g) @ v_low.T
    dw_sft = 10.0 * (torch.randn(32, v_top.shape[1], generator=g) @ v_top.T)

    aud_edit = audit_weight_diff({0: dw_edit}, {0: spec})
    aud_both = audit_weight_diff({0: dw_edit + dw_sft}, {0: spec})

    # Ratio R_low is diluted by large high-variance SFT, but raw energy E_low is invariant
    assert aud_edit["R_low"]["q25"] > 0.999
    assert aud_both["R_low"]["q25"] < 0.05
    assert abs(aud_both["E_low"]["q25"] - aud_edit["E_low"]["q25"]) < 1e-4


def test_diff_based_and_base_free_scrubbing() -> None:
    cov = _make_ill_conditioned_cov(d=64, seed=19)
    spec = eigendecompose_covariance(cov, layer=0, use_float64=True)
    model = _make_toy_model(d_out=32, d_in=64, layer=0, seed=5)
    orig = {0: model.model.layers[0].mlp.down_proj.weight.detach().clone()}

    v_low = spec.bottom_eigvecs(0.50)
    v_top = spec.top_eigvecs(0.50)
    g = torch.Generator().manual_seed(9)
    dw_edit = torch.randn(32, v_low.shape[1], generator=g) @ v_low.T
    dw_sft = torch.randn(32, v_top.shape[1], generator=g) @ v_top.T

    # Apply edit + SFT
    with torch.no_grad():
        model.model.layers[0].mlp.down_proj.weight.add_(dw_edit + dw_sft)

    # 1. Diff-based scrubbing removes dw_edit while preserving 100% of dw_sft and W_0
    scrub_diff_based(model, orig, {0: spec}, q=0.50, eta=1.0)
    dw_after = model.model.layers[0].mlp.down_proj.weight.detach() - orig[0]
    assert torch.allclose(dw_after, dw_sft, atol=1e-5)

    # 2. Base-free scrubbing zeroes all bottom-50% energy of W while preserving top-50% of W
    w_before_bf = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    scrub_base_free(model, {0: spec}, q=0.50, eta=1.0)
    w_after_bf = model.model.layers[0].mlp.down_proj.weight.detach()
    assert float((w_after_bf @ v_low).norm().item()) < 1e-5
    assert torch.allclose(w_after_bf @ v_top, w_before_bf @ v_top, atol=1e-5)

    # 3. Base-free auditor sees zero R_low(q50) after base-free scrub
    bf_aud = audit_weights_base_free(model, {0: spec})
    assert bf_aud["R_low"]["q50"] < 1e-8


def test_auroc_and_triggers() -> None:
    assert compute_auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert compute_auroc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert compute_auroc([0.5], [0.5]) == 0.5

    class _MockTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [abs(hash(text)) % 10000]

    distinct = build_synthetic_triggers(_MockTok(), n_triggers=10, mode="distinct", seed=0)
    assert len(distinct) == 10
    assert len({ex.prefix for ex in distinct}) == 10
    assert len({ex.target_word for ex in distinct}) == 10

    shared = build_synthetic_triggers(_MockTok(), n_triggers=10, mode="shared", seed=0)
    assert len({ex.prefix for ex in shared}) == 1
    assert len({ex.target_word for ex in shared}) == 1
