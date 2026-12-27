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

    with torch.no_grad():
        ctrl.w_out.weight.normal_(std=0.1)
    out_true = ctrl(h, mode="true")
    out_dis = ctrl(h, mode="disabled")
    assert not torch.equal(out_true, h)
    assert torch.equal(out_dis, h)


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


def test_donor_projected_linear_reader_identity_and_zero_mean() -> None:
    from engram_graft.torch_reader import DonorProjectedLinearReader

    torch.manual_seed(0)
    wa = torch.randn(128, 64, dtype=torch.float32)
    vm = torch.randn(128, dtype=torch.float32) * 0.2
    r = DonorProjectedLinearReader(d_model=64, d_donor=128, rank=16, v_mean=vm, w_align_lex=wa)
    h = torch.randn(4, 8, 64, dtype=torch.float16)
    v_t = torch.randn(4, 8, 128, dtype=torch.float32) + vm
    v_s = torch.randn(4, 8, 128, dtype=torch.float32) + vm

    out0, g0 = r(h, v_t, mode="true", return_gate=True)
    assert out0.dtype == torch.float16
    assert torch.equal(out0, h)
    assert torch.all(g0 == 1.0)

    with torch.no_grad():
        r.alpha.fill_(0.05)
        r.w_up.weight.normal_(std=0.05)
    out_dis, g_dis = r(h, v_t, mode="disabled", return_gate=True)
    assert torch.equal(out_dis, h)
    assert torch.all(g_dis == 0.0)

    v_sym = torch.randn(64, 16, 128, dtype=torch.float32)
    v_sym = torch.cat([v_sym, -v_sym], dim=0) + vm
    h_zero = torch.zeros(128, 16, 64, dtype=torch.float32)
    out_sym = r(h_zero, v_sym, v_shuf=v_sym, mode="shuffled")
    assert abs(float(out_sym.mean().item())) < 1e-4

    loss = r(h, v_t, v_shuf=v_s, mode="true").float().pow(2).mean()
    loss.backward()
    assert r.alpha.grad is not None and torch.isfinite(r.alpha.grad).all()
    assert r.w_up.weight.grad is not None and torch.isfinite(r.w_up.weight.grad).all()


def test_donor_projected_gated_reader_sham_and_zero_init() -> None:
    from engram_graft.torch_reader import DonorProjectedGatedReader

    torch.manual_seed(1)
    wa = torch.randn(128, 64, dtype=torch.float32)
    vm = torch.zeros(128, dtype=torch.float32)
    r = DonorProjectedGatedReader(
        d_model=64, d_donor=128, hc_mult=4, rank=16, k_rank=8, tau=0.1, init_bias=0.5, v_mean=vm, w_align_lex=wa
    )
    h = torch.randn(2, 6, 64, dtype=torch.float16)
    v_t = torch.randn(2, 6, 128, dtype=torch.float32)
    v_s = torch.randn(2, 6, 128, dtype=torch.float32)
    k_t = torch.randn(2, 6, 4, 128, dtype=torch.float32)
    k_s = torch.randn(2, 6, 4, 128, dtype=torch.float32)

    out0, _ = r(h, v_t, k_true=k_t, mode="true", return_gate=True)
    assert out0.dtype == torch.float16
    assert torch.equal(out0, h)

    with torch.no_grad():
        r.alpha.fill_(0.05)
        r.w_up.weight.normal_(std=0.05)

    out_t, g_t = r(h, v_t, k_true=k_t, mode="true", return_gate=True)
    out_sham, g_sham = r(h, v_t, k_true=k_t, v_shuf=v_s, mode="dose_matched_sham", return_gate=True)
    out_shuf, g_shuf = r(h, v_t, k_shuf=k_s, v_shuf=v_s, mode="shuffled", return_gate=True)
    out_dis, g_dis = r(h, v_t, k_true=k_t, mode="disabled", return_gate=True)

    assert torch.equal(g_t, g_sham)
    assert not torch.equal(g_t, g_shuf)
    assert not torch.allclose(out_t.float(), out_sham.float())
    assert torch.equal(out_dis, h)
    assert torch.all(g_dis == 0.0)


def test_lora_linear_wrapper_and_attach_matched_lora() -> None:
    import torch.nn as nn

    from engram_graft.torch_reader import LoRALinearWrapper, attach_matched_lora

    class DummyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(32, 32, bias=False).half()
            self.v_proj = nn.Linear(32, 32, bias=False).half()

    class DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = DummyAttn()

    layers = nn.ModuleList([DummyLayer() for _ in range(4)])
    wrappers = attach_matched_lora(layers, start_layer=2, target_proj_names=("q_proj", "v_proj"), rank=4, alpha=8.0)
    assert len(wrappers) == 4
    assert isinstance(layers[2].self_attn.q_proj, LoRALinearWrapper)
    assert not isinstance(layers[1].self_attn.q_proj, LoRALinearWrapper)

    x = torch.randn(2, 5, 32, dtype=torch.float16)
    w0 = wrappers[0]
    assert torch.equal(w0(x), w0.base(x))
    assert not w0.base.weight.requires_grad

    loss = w0(x).float().pow(2).mean()
    loss.backward()
    assert w0.lora_b.grad is not None and torch.isfinite(w0.lora_b.grad).all()
    assert w0.base.weight.grad is None

    from engram_graft.torch_reader import set_lora_enabled

    with torch.no_grad():
        w0.lora_b.normal_(std=0.1)
    assert not torch.equal(w0(x), w0.base(x))
    set_lora_enabled(wrappers, False)
    assert torch.equal(w0(x), w0.base(x))
    set_lora_enabled(wrappers, True)
    assert not torch.equal(w0(x), w0.base(x))


def test_context_modulated_donor_reader_anti_cheat_and_sham() -> None:
    from engram_graft.torch_reader import ContextModulatedDonorReader

    torch.manual_seed(7)
    wa = torch.randn(128, 64, dtype=torch.float32)
    vm = torch.randn(128, dtype=torch.float32) * 0.3
    r = ContextModulatedDonorReader(
        d_model=64, d_donor=128, hc_mult=4, rank=32, k_rank=8, tau=0.0, init_bias=0.0, v_mean=vm, w_align_lex=wa, out_scale=0.5
    )
    h = torch.randn(3, 6, 64, dtype=torch.float16)
    v_t = torch.randn(3, 6, 128, dtype=torch.float32) + vm
    v_s = torch.randn(3, 6, 128, dtype=torch.float32) + vm
    k_t = torch.randn(3, 6, 4, 128, dtype=torch.float32)
    k_s = torch.randn(3, 6, 4, 128, dtype=torch.float32)

    out0, g0 = r(h, v_t, k_true=k_t, mode="true", return_gate=True)
    assert out0.dtype == torch.float16
    assert torch.equal(out0, h)
    assert torch.all((g0 > 0.0) & (g0 < 1.0))

    # Perturb all value & context parameters
    with torch.no_grad():
        r.alpha.fill_(0.05)
        r.w_ctx.weight.normal_(std=0.2)
        r.w_up.weight.normal_(std=0.05)

    out_t, g_t = r(h, v_t, k_true=k_t, mode="true", return_gate=True)
    out_sham, g_sham = r(h, v_t, k_true=k_t, v_shuf=v_s, mode="dose_matched_sham", return_gate=True)
    out_shuf, g_shuf = r(h, v_t, k_shuf=k_s, v_shuf=v_s, mode="shuffled", return_gate=True)
    out_dis, g_dis = r(h, v_t, k_true=k_t, mode="disabled", return_gate=True)

    assert torch.equal(g_t, g_sham)
    assert not torch.equal(g_t, g_shuf)
    assert not torch.allclose(out_t.float(), out_sham.float())
    assert torch.equal(out_dis, h)
    assert torch.all(g_dis == 0.0)

    # Zero-mean bias immunity even with arbitrary non-zero h & w_ctx
    h_fixed = torch.randn(1, 1, 64, dtype=torch.float32).expand(128, 16, 64).contiguous()
    k_fixed = torch.randn(1, 1, 4, 128, dtype=torch.float32).expand(128, 16, 4, 128).contiguous()
    v_half = torch.randn(64, 16, 128, dtype=torch.float32)
    v_sym = torch.cat([v_half, -v_half], dim=0) + vm
    out_sym = r(h_fixed, v_sym, k_true=k_fixed, v_shuf=v_sym, mode="dose_matched_sham")
    assert abs(float((out_sym - h_fixed).mean().item())) < 1e-4

    v_zero = vm.view(1, 1, 128).expand(4, 5, 128).contiguous()
    out_zero = r(h_fixed[:4, :5], v_zero, k_true=k_fixed[:4, :5], mode="true")
    assert torch.allclose(out_zero, h_fixed[:4, :5], atol=1e-6)

    # Clean backward pass
    loss = r(h, v_t, k_true=k_t, mode="true").float().pow(2).mean()
    loss.backward()
    for p in (r.w_ctx.weight, r.w_k_up.weight, r.w_up.weight, r.alpha, r.gate_bias):
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_multihead_context_donor_reader_anti_cheat_and_zero_mean() -> None:
    from engram_graft.torch_reader import MultiHeadContextDonorReader

    torch.manual_seed(11)
    wa = torch.randn(128, 64, dtype=torch.float32)
    # Construct a bimodal scale-correlated distribution where raw rms_norm(v - v_mean) has large non-zero mean
    base_raw = torch.randn(256, 128, dtype=torch.float32) * 0.2
    hi_mask = torch.arange(256).unsqueeze(1) < 51
    v_skew = torch.where(hi_mask, base_raw * 5.0 + 4.0, base_raw - 1.0)
    vm_true = v_skew.mean(dim=0)
    vc_raw = v_skew - vm_true
    vc_raw = vc_raw * torch.rsqrt(vc_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    vpm_true = vc_raw.mean(dim=0)
    # Verify the bimodal scale-skew actually produces a large post-RMS mean that v_post_mean removes
    assert float(vpm_true.abs().mean().item()) > 0.05

    shuf_raw = torch.randn(256, 128, dtype=torch.float32) * 1.4 - 0.9
    vm_shuf = shuf_raw.mean(dim=0)
    vsc_raw = shuf_raw - vm_shuf
    vsc_raw = vsc_raw * torch.rsqrt(vsc_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    vpm_shuf = vsc_raw.mean(dim=0)

    r = MultiHeadContextDonorReader(
        d_model=64,
        d_donor=128,
        hc_mult=4,
        rank=32,
        k_rank=8,
        tau=0.0,
        init_bias=0.0,
        v_mean=vm_true,
        v_post_mean=vpm_true,
        v_mean_shuf=vm_shuf,
        v_post_mean_shuf=vpm_shuf,
        w_align_lex=wa,
        out_scale=0.5,
    )
    h = torch.randn(3, 6, 64, dtype=torch.float16)
    v_t = v_skew[:18].view(3, 6, 128)
    v_s = shuf_raw[:18].view(3, 6, 128)
    k_t = torch.randn(3, 6, 4, 128, dtype=torch.float32)
    k_s = torch.randn(3, 6, 4, 128, dtype=torch.float32)

    # Exact identity at step 0 and distinct per-head gates
    out0, g0 = r(h, v_t, k_true=k_t, mode="true", return_gate=True)
    assert out0.dtype == torch.float16
    assert torch.equal(out0, h)
    assert g0.shape == (3, 6, 4)
    assert torch.all((g0 > 0.0) & (g0 < 1.0))
    assert not torch.allclose(g0[..., 0], g0[..., 1])

    with torch.no_grad():
        r.alpha.fill_(0.05)
        r.w_ctx.weight.normal_(std=0.2)
        r.w_up.weight.normal_(std=0.05)

    out_t, g_t = r(h, v_t, k_true=k_t, mode="true", return_gate=True)
    out_perm, g_perm = r(h, v_t, k_true=k_t, v_shuf=v_s, mode="perm_sham", return_gate=True)
    out_sham, g_sham = r(h, v_t, k_true=k_t, v_shuf=v_s, mode="dose_matched_sham", return_gate=True)
    out_shuf, g_shuf = r(h, v_t, k_shuf=k_s, v_shuf=v_s, mode="shuffled", return_gate=True)
    out_dis, g_dis = r(h, v_t, k_true=k_t, mode="disabled", return_gate=True)

    # Bit-identical 4-head gates across true, perm_sham, and dose_matched_sham
    assert torch.equal(g_t, g_perm)
    assert torch.equal(g_t, g_sham)
    assert not torch.equal(g_t, g_shuf)
    assert not torch.allclose(out_t.float(), out_perm.float())
    assert not torch.allclose(out_t.float(), out_sham.float())
    assert torch.equal(out_dis, h)
    assert g_dis.shape == (3, 6, 4)
    assert torch.all(g_dis == 0.0)

    # Exact post-RMS zero-mean immunity on BOTH skewed true/perm_sham and shifted shuf distributions
    h_fixed = torch.randn(1, 1, 64, dtype=torch.float32).expand(256, 1, 64).contiguous()
    k_fixed = torch.randn(1, 1, 4, 128, dtype=torch.float32).expand(256, 1, 4, 128).contiguous()
    v_skew_b = v_skew.view(256, 1, 128)
    v_shuf_b = shuf_raw.view(256, 1, 128)

    out_skew_perm = r(h_fixed, v_skew_b, k_true=k_fixed, v_shuf=v_skew_b, mode="perm_sham")
    assert abs(float((out_skew_perm - h_fixed).mean().item())) < 1e-5
    out_skew_sham = r(h_fixed, v_skew_b, k_true=k_fixed, v_shuf=v_shuf_b, mode="dose_matched_sham")
    assert abs(float((out_skew_sham - h_fixed).mean().item())) < 1e-5

    # Clean backward pass on all learnable parameters
    loss = r(h, v_t, k_true=k_t, mode="true").float().pow(2).mean()
    loss.backward()
    for p in (r.w_g, r.gate_bias, r.w_k_down.weight, r.w_k_up.weight, r.w_ctx.weight, r.w_down.weight, r.w_up.weight, r.alpha):
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_multihead_donor_reader_no_w_ctx_and_unit_rms_align() -> None:
    from engram_graft.torch_reader import MultiHeadContextDonorReader

    torch.manual_seed(17)
    wa = torch.randn(128, 64, dtype=torch.float32) * 0.3
    vm = torch.randn(128, dtype=torch.float32) * 0.2
    vpm = torch.zeros(128, dtype=torch.float32)
    r_ctx = MultiHeadContextDonorReader(
        d_model=64, d_donor=128, hc_mult=4, rank=32, k_rank=8, v_mean=vm, v_post_mean=vpm, w_align_lex=wa, use_ctx_mod=True
    )
    r_no = MultiHeadContextDonorReader(
        d_model=64, d_donor=128, hc_mult=4, rank=32, k_rank=8, v_mean=vm, v_post_mean=vpm, w_align_lex=wa, use_ctx_mod=False
    )
    assert r_no.w_ctx is None
    assert sum(p.numel() for p in r_no.parameters()) < sum(p.numel() for p in r_ctx.parameters())

    h = torch.randn(3, 6, 64, dtype=torch.float16)
    v_t = torch.randn(3, 6, 128, dtype=torch.float32) + vm
    v_s = torch.randn(3, 6, 128, dtype=torch.float32) + vm
    k_t = torch.randn(3, 6, 4, 128, dtype=torch.float32)

    # Unit-RMS scaling check on vc @ w_align_lex
    vc = r_no._center_rms_zero_mean(v_t, vm, vpm)
    proj = vc @ r_no.w_align_lex
    proj_rms = float(proj.pow(2).mean().sqrt().item())
    assert 0.5 < proj_rms < 2.0, f"Expected unit-RMS projection, got {proj_rms}"

    # Zero-init identity
    out0, g0 = r_no(h, v_t, k_true=k_t, mode="true", return_gate=True)
    assert out0.dtype == torch.float16
    assert torch.equal(out0, h)
    assert g0.shape == (3, 6, 4)

    with torch.no_grad():
        r_no.alpha.fill_(0.05)
        r_no.w_up.weight.normal_(std=0.05)

    out_t, g_t = r_no(h, v_t, k_true=k_t, mode="true", return_gate=True)
    out_p, g_p = r_no(h, v_t, k_true=k_t, v_shuf=v_s, mode="perm_sham", return_gate=True)
    out_d, g_d = r_no(h, v_t, k_true=k_t, v_shuf=v_s, mode="dose_matched_sham", return_gate=True)
    assert torch.equal(g_t, g_p)
    assert torch.equal(g_t, g_d)
    assert not torch.allclose(out_t.float(), out_p.float())

    # Zero-mean immunity
    h_fixed = torch.randn(1, 1, 64, dtype=torch.float32).expand(128, 8, 64).contiguous()
    k_fixed = torch.randn(1, 1, 4, 128, dtype=torch.float32).expand(128, 8, 4, 128).contiguous()
    vh = torch.randn(64, 8, 128, dtype=torch.float32)
    vsym = torch.cat([vh, -vh], dim=0) + vm
    out_sym = r_no(h_fixed, vsym, k_true=k_fixed, v_shuf=vsym, mode="perm_sham")
    assert abs(float((out_sym - h_fixed).mean().item())) < 1e-4

    # Clean backward pass on remaining parameters
    loss = r_no(h, v_t, k_true=k_t, mode="true").float().pow(2).mean()
    loss.backward()
    for p in (r_no.w_g, r_no.gate_bias, r_no.w_k_down.weight, r_no.w_k_up.weight, r_no.w_down.weight, r_no.w_up.weight, r_no.alpha):
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_multihead_donor_reader_mean_ortho_penalty() -> None:
    from engram_graft.torch_reader import MultiHeadContextDonorReader

    torch.manual_seed(23)
    wa = torch.randn(128, 64, dtype=torch.float32)
    r = MultiHeadContextDonorReader(
        d_model=64, d_donor=128, hc_mult=4, rank=32, k_rank=8, w_align_lex=wa, out_scale=1.0, use_ctx_mod=True
    )
    with torch.no_grad():
        r.alpha.fill_(0.2)
        r.w_up.weight.normal_(std=0.1)
        assert r.w_ctx is not None
        r.w_ctx.weight.normal_(std=0.1)

    h = torch.randn(2, 12, 64, dtype=torch.float32)
    k_t = torch.randn(2, 12, 4, 128, dtype=torch.float32)
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[:, 8:] = False  # Pad tail should be excluded from sequence mean

    v_tok = torch.randn(2, 12, 128, dtype=torch.float32)
    v_tok = v_tok - v_tok[:, :8].mean(dim=1, keepdim=True)
    v_shift = torch.randn(1, 1, 128, dtype=torch.float32) * 3.0
    v_t = v_tok + v_shift
    # Huge garbage in padded positions should not corrupt mean_ortho when masked
    v_t_pad = v_t.clone()
    v_t_pad[:, 8:] = 100.0

    # (a) mean_ortho must produce ZERO gradient on gate params (g is detached)
    _out, _g, mo = r(h, v_t_pad, k_true=k_t, mode="true", return_gate=True, token_mask=mask, return_mean_ortho=True)
    mo.backward()
    for p in (r.w_g, r.gate_bias, r.w_k_down.weight, r.w_k_up.weight):
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0

    # (b) Verify disabled mode returns 3-tuple with zero scalar when requested
    out_dis, g_dis, mo_dis = r(h, v_t, k_true=k_t, mode="disabled", return_gate=True, return_mean_ortho=True)
    assert torch.equal(out_dis, h)
    assert torch.all(g_dis == 0.0)
    assert float(mo_dis.item()) == 0.0

    # (c) 30 Adam steps on mean_ortho collapse ||Delta h(v_shift)|| >10x while preserving token-specific signal
    v_const_only = v_shift.expand(2, 12, 128).contiguous()
    with torch.no_grad():
        d_shift_0 = float((r(h, v_const_only, k_true=k_t, mode="true")[:, :8] - h[:, :8]).pow(2).mean().sqrt().item())
        assert d_shift_0 > 0.05

    opt = torch.optim.Adam([r.w_down.weight, r.w_up.weight, r.alpha], lr=0.01)
    for _ in range(60):
        opt.zero_grad()
        _o, _g, mo_step = r(h, v_t, k_true=k_t, mode="true", return_gate=True, token_mask=mask, return_mean_ortho=True)
        mo_step.backward()
        opt.step()

    with torch.no_grad():
        d_shift_1 = float((r(h, v_const_only, k_true=k_t, mode="true")[:, :8] - h[:, :8]).pow(2).mean().sqrt().item())
        d_tok_1 = float((r(h, v_tok, k_true=k_t, mode="true")[:, :8] - h[:, :8]).pow(2).mean().sqrt().item())
    assert d_shift_1 < d_shift_0 / 10.0, f"Expected >10x drop in shift norm: {d_shift_0:.4f} -> {d_shift_1:.4f}"
    assert d_tok_1 > 0.02, f"Expected non-zero token-specific signal, got {d_tok_1:.4f}"


def test_causal_engram_cross_attn_reader_parity_and_anti_cheat() -> None:
    from engram_graft.torch_reader import CausalEngramCrossAttnReader

    torch.manual_seed(31)
    wa = torch.randn(128, 64, dtype=torch.float32)
    vm = torch.randn(128, dtype=torch.float32) * 0.25
    vpm = torch.zeros(128, dtype=torch.float32)
    r = CausalEngramCrossAttnReader(
        d_model=64,
        d_donor=128,
        hc_mult=4,
        n_heads=4,
        d_k=16,
        d_v=24,
        init_null_logit=1.0,
        v_mean=vm,
        v_post_mean=vpm,
        w_align_lex=wa,
        out_scale=0.5,
    )
    h = torch.randn(2, 10, 64, dtype=torch.float16)
    v_t = torch.randn(2, 10, 128, dtype=torch.float32) + vm
    v_s = torch.randn(2, 10, 128, dtype=torch.float32) + vm
    # Mark positions 0, 5, 9 as unmapped special tokens (exact zero donor rows)
    v_t[:, [0, 5, 9], :] = 0.0
    k_t = torch.randn(2, 10, 4, 128, dtype=torch.float32)
    k_s = torch.randn(2, 10, 4, 128, dtype=torch.float32)

    # (a) Exact identity at step 0 (zero-init w_o)
    out0, g0, a0 = r(h, v_t, k_true=k_t, mode="true", return_gate=True, return_attn=True)
    assert out0.dtype == torch.float16
    assert torch.equal(out0, h)
    assert g0.shape == (2, 10, 4)
    assert a0.shape == (2, 4, 10, 10)
    # Exact 0.0 attention on unmapped special-token key columns
    assert float(a0[:, :, :, [0, 5, 9]].abs().max().item()) == 0.0
    # Position 0 has no valid causal key -> g_eff == 0.0
    assert float(g0[:, 0, :].abs().max().item()) == 0.0

    # Perturb w_o, w_k_e, and self_bias for non-trivial tests
    with torch.no_grad():
        r.w_o.weight.normal_(std=0.08)
        r.w_k_e.weight.normal_(std=0.05)
        r.self_bias.fill_(0.5)

    # (b) Bit-identical attn & g_eff across true, perm_sham, dose_matched_sham
    out_t, g_t, a_t = r(h, v_t, k_true=k_t, mode="true", return_gate=True, return_attn=True)
    out_p, g_p, a_p = r(h, v_t, k_true=k_t, v_shuf=v_s, mode="perm_sham", return_gate=True, return_attn=True)
    out_d, g_d, a_d = r(h, v_t, k_true=k_t, v_shuf=v_s, mode="dose_matched_sham", return_gate=True, return_attn=True)
    out_s, g_s = r(h, v_t, k_shuf=k_s, v_shuf=v_s, mode="shuffled", return_gate=True)
    out_dis, g_dis = r(h, v_t, k_true=k_t, mode="disabled", return_gate=True)

    assert torch.equal(a_t, a_p) and torch.equal(a_t, a_d)
    assert torch.equal(g_t, g_p) and torch.equal(g_t, g_d)
    assert not torch.equal(g_t, g_s)
    assert not torch.allclose(out_t.float(), out_p.float())
    assert torch.equal(out_dis, h)
    assert torch.all(g_dis == 0.0)
    assert float(a_t[:, :, :, [0, 5, 9]].abs().max().item()) == 0.0

    # (c) Zero-mean immunity under constant h/k and symmetric zero-mean v
    h_fixed = torch.randn(1, 1, 64, dtype=torch.float32).expand(64, 4, 64).contiguous()
    k_fixed = torch.randn(1, 1, 4, 128, dtype=torch.float32).expand(64, 4, 4, 128).contiguous()
    vh = torch.randn(32, 4, 128, dtype=torch.float32)
    vsym = torch.cat([vh, -vh], dim=0) + vm
    out_sym = r(h_fixed, vsym, k_true=k_fixed, v_shuf=vsym, mode="perm_sham")
    assert abs(float((out_sym - h_fixed).mean().item())) < 1e-4

    # (d) Exact KV-cache prefill + 1-token incremental decode parity vs full forward
    h_f = h.float()
    out_full, g_full = r(h_f, v_t, k_true=k_t, mode="true", return_gate=True)
    cache: dict[str, torch.Tensor] = {}
    out_pre, g_pre = r(h_f[:, :6], v_t[:, :6], k_true=k_t[:, :6], mode="true", return_gate=True, kv_cache=cache)
    outs_step = [out_pre]
    gs_step = [g_pre]
    for t in range(6, 10):
        ot, gt = r(h_f[:, t: t + 1], v_t[:, t: t + 1], k_true=k_t[:, t: t + 1], mode="true", return_gate=True, kv_cache=cache)
        outs_step.append(ot)
        gs_step.append(gt)
    out_cat = torch.cat(outs_step, dim=1)
    g_cat = torch.cat(gs_step, dim=1)
    assert torch.allclose(out_full, out_cat, atol=1e-4)
    assert torch.allclose(g_full, g_cat, atol=1e-4)

    # (e) mean_ortho & finite gradients on all learnable parameters
    _o, _g, mo = r(h, v_t, k_true=k_t, mode="true", return_gate=True, return_mean_ortho=True)
    loss = _o.float().pow(2).mean() + mo
    loss.backward()
    for p in (r.s_k, r.null_logit, r.self_bias, r.w_q.weight, r.w_k_h.weight, r.w_k_e.weight, r.w_v.weight, r.w_o.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all()
