"""Unit tests for Track 2 PyTorch sparse-sentinel Engram reader & controls."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from engram_graft.torch_reader import FFNOnlyControl, GatedEngramReader


def test_gated_reader_zero_init_and_dose_matched_sham() -> None:
    torch.manual_seed(0)
    reader = GatedEngramReader(d_model=64, d_eng=128, d_gate=16, d_mid=32, tau=0.5, init_bias=0.5)
    h = torch.randn(2, 5, 64, dtype=torch.float16)
    e_true = torch.randn(2, 5, 128, dtype=torch.float32)
    e_shuf = torch.randn(2, 5, 128, dtype=torch.float32)

    # Zero-init w_out guarantees exact identity at step 0 (KL == 0.0)
    out0, g0 = reader(h, e_true, mode="true", return_gate=True)
    assert out0.dtype == torch.float16
    assert torch.equal(out0, h)
    assert g0.shape == (2, 5, 1)

    # After perturbing w_out, DOSE_MATCHED_SHAM preserves exact g_true but changes output
    with torch.no_grad():
        reader.w_out.weight.normal_(std=0.05)

    out_true, g_true = reader(h, e_true, mode="true", return_gate=True)
    out_sham, g_sham = reader(h, e_true, e_shuf=e_shuf, mode="dose_matched_sham", return_gate=True)
    out_shuf, g_shuf = reader(h, e_true, e_shuf=e_shuf, mode="shuffled", return_gate=True)

    assert torch.equal(g_true, g_sham)
    assert not torch.equal(g_true, g_shuf)
    assert not torch.allclose(out_true.float(), out_sham.float())


def test_ffn_only_control_param_match_and_zero_init() -> None:
    reader = GatedEngramReader(d_model=64, d_eng=128, d_gate=16, d_mid=32)
    target = sum(p.numel() for p in reader.parameters())
    ctrl = FFNOnlyControl(d_model=64, target_params=target)
    ctrl_params = sum(p.numel() for p in ctrl.parameters())
    assert abs(ctrl_params - target) / target < 0.05

    h = torch.randn(2, 4, 64, dtype=torch.float16)
    out = ctrl(h)
    assert out.dtype == torch.float16
    assert torch.equal(out, h)


def test_ungated_linear_reader_zero_init_and_zero_mean() -> None:
    from engram_graft.torch_reader import UngatedLinearEngramReader

    torch.manual_seed(0)
    r = UngatedLinearEngramReader(d_model=64, d_eng=128, rank=16)
    h = torch.randn(4, 8, 64, dtype=torch.float16)
    e_true = torch.randn(4, 8, 128, dtype=torch.float32)
    e_shuf = torch.randn(4, 8, 128, dtype=torch.float32)

    out0, g0 = r(h, e_true, mode="true", return_gate=True)
    assert out0.dtype == torch.float16
    assert torch.equal(out0, h)
    assert torch.all(g0 == 1.0)

    with torch.no_grad():
        r.w_up.weight.normal_(std=0.05)
    e_zero_mean = torch.randn(64, 16, 128, dtype=torch.float32)
    e_zero_mean = e_zero_mean - e_zero_mean.mean(dim=0, keepdim=True)
    h_big = torch.zeros(64, 16, 64, dtype=torch.float32)
    v = r(h_big, e_zero_mean, e_shuf=e_zero_mean, mode="shuffled")
    assert abs(float(v.mean().item())) < 1e-2
