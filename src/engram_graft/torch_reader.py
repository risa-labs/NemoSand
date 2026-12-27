"""PyTorch sparse-sentinel nonlinear Engram readers & controls for Track 2 (V100 FP16/FP32 safe)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNormFP32(nn.Module):
    """Parameter-free or weighted RMSNorm strictly executed in FP32 for Volta (sm_70) stability."""

    def __init__(self, dim: int, eps: float = 1e-6, learnable: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32)) if learnable else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = xf * rms
        if self.weight is not None:
            out = out * self.weight.float()
        return out


class GatedEngramReader(nn.Module):
    """End-to-end target-side sparse-sentinel SwiGLU reader for a detached DeepSeek Engram slot.

    Key properties:
      - Zero-initialized ``w_out`` so initial KL(p_base || p_graft) == 0.0 bit-exactly.
      - Nonlinear SwiGLU bottleneck value path to break Layer 14's R^2=0.128 linear ceiling.
      - Runtime modes: ``"true"`` (0), ``"shuffled"`` (1), ``"dose_matched_sham"`` (2: g_true * v_shuf).
      - Strictly FP32 internal math (never BF16 on V100).
    """

    def __init__(
        self,
        d_model: int,
        d_eng: int = 6144,
        d_gate: int = 256,
        d_mid: int = 512,
        tau: float = 0.25,
        init_bias: float = -0.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_eng = d_eng
        self.d_gate = d_gate
        self.d_mid = d_mid
        self.tau = tau

        self.norm_h = RMSNormFP32(d_model, learnable=True)
        self.norm_e = RMSNormFP32(d_eng, learnable=False)

        self.w_q = nn.Linear(d_model, d_gate, bias=False)
        self.w_k = nn.Linear(d_eng, d_gate, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(init_bias, dtype=torch.float32))

        self.w_v1 = nn.Linear(d_eng, d_mid, bias=False)
        self.w_v2 = nn.Linear(d_eng, d_mid, bias=False)
        self.w_out = nn.Linear(d_mid, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)

    def _compute_gate(
        self,
        h_n: torch.Tensor,
        e_n: torch.Tensor,
        *,
        tau: float | None = None,
        hard_deadzone: bool = True,
    ) -> torch.Tensor:
        q = self.w_q(h_n)
        k = self.w_k(e_n)
        dot = (q * k).sum(dim=-1, keepdim=True) / (self.d_gate ** 0.5)
        mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
        signed = torch.where(dot < 0.0, -mag, mag)
        g_raw = torch.sigmoid(signed + self.gate_bias)
        eff_tau = self.tau if tau is None else tau
        if hard_deadzone and eff_tau > 0.0:
            return F.relu(g_raw - eff_tau) / max(1e-6, 1.0 - eff_tau)
        return g_raw

    def _compute_value(self, e_n: torch.Tensor) -> torch.Tensor:
        return self.w_out(F.silu(self.w_v1(e_n)) * self.w_v2(e_n))

    def forward(
        self,
        h: torch.Tensor,
        e_true: torch.Tensor,
        *,
        e_shuf: torch.Tensor | None = None,
        mode: str = "true",
        tau: float | None = None,
        hard_deadzone: bool = True,
        return_gate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = h.dtype
        h_n = self.norm_h(h)
        if mode == "true":
            e_n_g = self.norm_e(e_true)
            e_n_v = e_n_g
        elif mode == "shuffled":
            if e_shuf is None:
                raise ValueError("shuffled mode requires e_shuf")
            e_n_g = self.norm_e(e_shuf)
            e_n_v = e_n_g
        elif mode == "dose_matched_sham":
            if e_shuf is None:
                raise ValueError("dose_matched_sham mode requires e_shuf")
            e_n_g = self.norm_e(e_true)
            e_n_v = self.norm_e(e_shuf)
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        g = self._compute_gate(h_n, e_n_g, tau=tau, hard_deadzone=hard_deadzone)
        v = self._compute_value(e_n_v)
        out = (h.float() + g * v).to(orig_dtype)
        if return_gate:
            return out, g
        return out


class FFNOnlyControl(nn.Module):
    """Parameter-matched recipient-only SwiGLU control reading ONLY ``h`` (zero Engram input)."""

    def __init__(self, d_model: int, target_params: int, out_scale: float = 1.0) -> None:
        super().__init__()
        # 3 * d_model * d_mid + d_model ~= target_params
        d_mid = max(64, int(round((target_params - d_model) / (3 * d_model))))
        self.d_model = d_model
        self.d_mid = d_mid
        self.out_scale = float(out_scale)
        self.norm_h = RMSNormFP32(d_model, learnable=True)
        self.w_1 = nn.Linear(d_model, d_mid, bias=False)
        self.w_2 = nn.Linear(d_model, d_mid, bias=False)
        self.w_out = nn.Linear(d_mid, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)

    def forward(
        self,
        h: torch.Tensor,
        e_true: torch.Tensor | None = None,
        *,
        mode: str = "true",
        return_gate: bool = False,
        **_: object,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if mode == "disabled":
            if return_gate:
                zeros = torch.zeros((*h.shape[:-1], 1), dtype=torch.float32, device=h.device)
                return h, zeros
            return h
        orig_dtype = h.dtype
        h_n = self.norm_h(h)
        v = self.out_scale * self.w_out(F.silu(self.w_1(h_n)) * self.w_2(h_n))
        out = (h.float() + v).to(orig_dtype)
        if return_gate:
            zeros = torch.zeros((*h.shape[:-1], 1), dtype=torch.float32, device=h.device)
            return out, zeros
        return out


class UngatedLinearEngramReader(nn.Module):
    """Always-on (g=1.0), zero-mean, bias-free linear Engram reader.

    Eliminates both gate-delimiter cheating and SwiGLU's non-zero expectation leak:
    because ``g == 1.0`` on 100% of tokens, ``mode="shuffled"`` is strictly 100% dose-matched!
    """

    def __init__(self, d_model: int, d_eng: int = 6144, rank: int = 512) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_eng = d_eng
        self.rank = rank
        self.w_down = nn.Linear(d_eng, rank, bias=False)
        self.w_up = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.w_up.weight)

    def forward(
        self,
        h: torch.Tensor,
        e_true: torch.Tensor,
        *,
        e_shuf: torch.Tensor | None = None,
        mode: str = "true",
        return_gate: bool = False,
        **_: object,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = h.dtype
        if mode == "true":
            e = e_true
        elif mode in ("shuffled", "dose_matched_sham"):
            if e_shuf is None:
                raise ValueError(f"{mode} mode requires e_shuf")
            e = e_shuf
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        e_n = F.layer_norm(e.float(), (self.d_eng,), weight=None, bias=None)
        v = self.w_up(self.w_down(e_n))
        out = (h.float() + v).to(orig_dtype)
        if return_gate:
            ones = torch.ones((*h.shape[:-1], 1), dtype=torch.float32, device=h.device)
            return out, ones
        return out


class DonorProjectedLinearReader(nn.Module):
    """Strictly zero-mean, bias-free, always-on linear reader over donor-projected v_donor [B, L, d_donor].

    Uses DeepSeek-V4.1's pretrained W_V output centered by empirical v_mean and optionally initialized along
    the closed-form shared-vocabulary ridge bridge W_align_lex [d_donor, d_model].
    Zero-initialized alpha and w_up guarantee exact KL == 0.0 at step 0, and strict linearity in centered
    v_c ensures E[v(e_shuf)] == 0 (immune to SwiGLU constant-bias cheating).
    """

    def __init__(
        self,
        d_model: int,
        d_donor: int = 5120,
        rank: int = 512,
        v_mean: torch.Tensor | None = None,
        w_align_lex: torch.Tensor | None = None,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_donor = d_donor
        self.rank = rank
        self.out_scale = float(out_scale)

        vm = torch.zeros(d_donor, dtype=torch.float32) if v_mean is None else v_mean.detach().float().clone()
        self.register_buffer("v_mean", vm)
        if w_align_lex is None:
            wa = torch.zeros(d_donor, d_model, dtype=torch.float32)
        else:
            wa = w_align_lex.detach().float().clone()
            # Normalize output RMS per donor RMS-normed unit vector to stable residual scale
            col_norm = wa.pow(2).mean().sqrt().clamp(min=1e-6)
            wa = wa / col_norm
        self.register_buffer("w_align_lex", wa)

        self.alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.w_down = nn.Linear(d_donor, rank, bias=False)
        self.w_up = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.w_up.weight)

    @staticmethod
    def _center_rms(v: torch.Tensor, v_mean: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        vc = v.float() - v_mean.float()
        return vc * torch.rsqrt(vc.pow(2).mean(dim=-1, keepdim=True) + eps)

    def _compute_value(self, v_donor: torch.Tensor) -> torch.Tensor:
        vc = self._center_rms(v_donor, self.v_mean)
        return self.out_scale * (self.alpha * (vc @ self.w_align_lex) + self.w_up(self.w_down(vc)))

    def forward(
        self,
        h: torch.Tensor,
        v_true: torch.Tensor,
        *,
        v_shuf: torch.Tensor | None = None,
        mode: str = "true",
        return_gate: bool = False,
        **_: object,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = h.dtype
        if mode == "disabled":
            if return_gate:
                return h, torch.zeros((*h.shape[:-1], 1), dtype=torch.float32, device=h.device)
            return h
        if mode == "true":
            vd = v_true
        elif mode in ("shuffled", "dose_matched_sham"):
            if v_shuf is None:
                raise ValueError(f"{mode} mode requires v_shuf")
            vd = v_shuf
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        v = self._compute_value(vd)
        out = (h.float() + v).to(orig_dtype)
        if return_gate:
            ones = torch.ones((*h.shape[:-1], 1), dtype=torch.float32, device=h.device)
            return out, ones
        return out


class DonorProjectedGatedReader(nn.Module):
    """Donor-key-aligned sparse sentinel gate x strictly zero-mean linear value reader.

    Combines:
      - Gate: DeepSeek-V4.1 HC-stream keys k_donor [B, L, hc, d_donor] collapsed by learnable s_k [hc],
        projected through (W_align_lex + w_k_down @ w_k_up) so keys start semantically aligned at step 0,
        scored with signed-sqrt sigmoid against rms_norm(h) * w_g, plus annealed hard deadzone tau.
      - Value: Strictly zero-mean, bias-free linear map over centered v_donor [B, L, d_donor].
    """

    def __init__(
        self,
        d_model: int,
        d_donor: int = 5120,
        hc_mult: int = 4,
        rank: int = 512,
        k_rank: int = 128,
        tau: float = 0.10,
        init_bias: float = -0.5,
        v_mean: torch.Tensor | None = None,
        w_align_lex: torch.Tensor | None = None,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_donor = d_donor
        self.hc_mult = hc_mult
        self.rank = rank
        self.k_rank = k_rank
        self.tau = tau
        self.out_scale = float(out_scale)

        vm = torch.zeros(d_donor, dtype=torch.float32) if v_mean is None else v_mean.detach().float().clone()
        self.register_buffer("v_mean", vm)
        if w_align_lex is None:
            wa = torch.zeros(d_donor, d_model, dtype=torch.float32)
        else:
            wa = w_align_lex.detach().float().clone()
            col_norm = wa.pow(2).mean().sqrt().clamp(min=1e-6)
            wa = wa / col_norm
        self.register_buffer("w_align_lex", wa)

        # Gate parameters
        self.norm_h = RMSNormFP32(d_model, learnable=True)
        self.s_k = nn.Parameter(torch.full((hc_mult,), 1.0 / hc_mult, dtype=torch.float32))
        self.w_k_down = nn.Linear(d_donor, k_rank, bias=False)
        self.w_k_up = nn.Linear(k_rank, d_model, bias=False)
        nn.init.zeros_(self.w_k_up.weight)
        self.w_g = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.gate_bias = nn.Parameter(torch.tensor(init_bias, dtype=torch.float32))

        # Strictly zero-mean linear value parameters
        self.alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.w_down = nn.Linear(d_donor, rank, bias=False)
        self.w_up = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.w_up.weight)

    def _compute_gate(
        self,
        h: torch.Tensor,
        k_donor: torch.Tensor,
        *,
        tau: float | None = None,
        hard_deadzone: bool = True,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        h_n = self.norm_h(h)
        k_mix = torch.einsum("j,bljd->bld", self.s_k.float(), k_donor.float())
        k_proj = (k_mix @ self.w_align_lex) + self.w_k_up(self.w_k_down(k_mix))
        k_n = k_proj * torch.rsqrt(k_proj.pow(2).mean(dim=-1, keepdim=True) + eps)
        dot = (h_n * self.w_g.float() * k_n).sum(dim=-1, keepdim=True) / (self.d_model ** 0.5)
        mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
        signed = torch.where(dot < 0.0, -mag, mag)
        g_raw = torch.sigmoid(signed + self.gate_bias.float())
        eff_tau = self.tau if tau is None else tau
        if hard_deadzone and eff_tau > 0.0:
            return F.relu(g_raw - eff_tau) / max(1e-6, 1.0 - eff_tau)
        return g_raw

    def _compute_value(self, v_donor: torch.Tensor) -> torch.Tensor:
        vc = DonorProjectedLinearReader._center_rms(v_donor, self.v_mean)
        return self.out_scale * (self.alpha * (vc @ self.w_align_lex) + self.w_up(self.w_down(vc)))

    def forward(
        self,
        h: torch.Tensor,
        v_true: torch.Tensor,
        *,
        k_true: torch.Tensor | None = None,
        v_shuf: torch.Tensor | None = None,
        k_shuf: torch.Tensor | None = None,
        mode: str = "true",
        tau: float | None = None,
        hard_deadzone: bool = True,
        return_gate: bool = False,
        **_: object,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = h.dtype
        if mode == "disabled":
            if return_gate:
                return h, torch.zeros((*h.shape[:-1], 1), dtype=torch.float32, device=h.device)
            return h
        if mode == "true":
            if k_true is None:
                raise ValueError("true mode requires k_true")
            k_sel, v_sel = k_true, v_true
        elif mode == "shuffled":
            if k_shuf is None or v_shuf is None:
                raise ValueError("shuffled mode requires k_shuf and v_shuf")
            k_sel, v_sel = k_shuf, v_shuf
        elif mode == "dose_matched_sham":
            if k_true is None or v_shuf is None:
                raise ValueError("dose_matched_sham mode requires k_true and v_shuf")
            k_sel, v_sel = k_true, v_shuf
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        g = self._compute_gate(h, k_sel, tau=tau, hard_deadzone=hard_deadzone)
        v = self._compute_value(v_sel)
        out = (h.float() + g * v).to(orig_dtype)
        if return_gate:
            return out, g
        return out


class LoRALinearWrapper(nn.Module):
    """Volta-safe FP32 LoRA wrapper around a frozen FP16 nn.Linear layer (exact identity at step 0)."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / max(1, rank)
        self.enabled = True
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=5.0 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        xf = x.float()
        delta = F.linear(F.linear(xf, self.lora_a), self.lora_b) * self.scaling
        return (out.float() + delta).to(out.dtype)


def set_lora_enabled(wrappers: nn.ModuleList, enabled: bool) -> None:
    """Enable or bypass all LoRALinearWrapper modules in place (e.g. for clean base KL eval)."""
    for w in wrappers:
        if isinstance(w, LoRALinearWrapper):
            w.enabled = enabled


class ContextModulatedDonorReader(nn.Module):
    """Context-modulated, strictly zero-mean linear donor Engram reader with soft sentinel gate.

    Computes:
      Delta h = g(h, k_donor) * out_scale * (alpha * (v_c @ W_align) + W_up(q(h) * W_down(v_c)))
    where q(h) = 2 * sigmoid(W_ctx(norm_h(h))) (W_ctx zero-init -> q(h)=1 at step 0) and g(h, k) is
    DeepSeek-native soft signed-sqrt sigmoid. Strictly linear & bias-free in centered v_c so
    E[Delta h | h, v_shuf] == 0 mathematically. Under ``dose_matched_sham``, BOTH g(h, k_true) and
    q(h) are held bit-identical while only v_donor is swapped to v_shuf.
    """

    def __init__(
        self,
        d_model: int,
        d_donor: int = 5120,
        hc_mult: int = 4,
        rank: int = 1024,
        k_rank: int = 128,
        tau: float = 0.0,
        init_bias: float = 0.0,
        v_mean: torch.Tensor | None = None,
        w_align_lex: torch.Tensor | None = None,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_donor = d_donor
        self.hc_mult = hc_mult
        self.rank = rank
        self.k_rank = k_rank
        self.tau = tau
        self.out_scale = float(out_scale)

        vm = torch.zeros(d_donor, dtype=torch.float32) if v_mean is None else v_mean.detach().float().clone()
        self.register_buffer("v_mean", vm)
        if w_align_lex is None:
            wa = torch.zeros(d_donor, d_model, dtype=torch.float32)
        else:
            wa = w_align_lex.detach().float().clone()
            col_norm = wa.pow(2).mean().sqrt().clamp(min=1e-6)
            wa = wa / col_norm
        self.register_buffer("w_align_lex", wa)

        # Gate parameters (DeepSeek-native signed-sqrt sigmoid)
        self.norm_h = RMSNormFP32(d_model, learnable=True)
        self.s_k = nn.Parameter(torch.full((hc_mult,), 1.0 / hc_mult, dtype=torch.float32))
        self.w_k_down = nn.Linear(d_donor, k_rank, bias=False)
        self.w_k_up = nn.Linear(k_rank, d_model, bias=False)
        nn.init.zeros_(self.w_k_up.weight)
        self.w_g = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.gate_bias = nn.Parameter(torch.tensor(init_bias, dtype=torch.float32))

        # Context-modulated strictly zero-mean linear value parameters
        self.w_ctx = nn.Linear(d_model, rank, bias=False)
        nn.init.zeros_(self.w_ctx.weight)
        self.alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.w_down = nn.Linear(d_donor, rank, bias=False)
        self.w_up = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.w_up.weight)

    def _compute_gate(
        self,
        h_n: torch.Tensor,
        k_donor: torch.Tensor,
        *,
        tau: float | None = None,
        hard_deadzone: bool = True,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        k_mix = torch.einsum("j,bljd->bld", self.s_k.float(), k_donor.float())
        k_proj = (k_mix @ self.w_align_lex) + self.w_k_up(self.w_k_down(k_mix))
        k_n = k_proj * torch.rsqrt(k_proj.pow(2).mean(dim=-1, keepdim=True) + eps)
        dot = (h_n * self.w_g.float() * k_n).sum(dim=-1, keepdim=True) / (self.d_model ** 0.5)
        mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
        signed = torch.where(dot < 0.0, -mag, mag)
        g_raw = torch.sigmoid(signed + self.gate_bias.float())
        eff_tau = self.tau if tau is None else tau
        if hard_deadzone and eff_tau > 0.0:
            return F.relu(g_raw - eff_tau) / max(1e-6, 1.0 - eff_tau)
        return g_raw

    def _compute_value(self, h_n: torch.Tensor, v_donor: torch.Tensor) -> torch.Tensor:
        vc = DonorProjectedLinearReader._center_rms(v_donor, self.v_mean)
        q_h = 2.0 * torch.sigmoid(self.w_ctx(h_n))
        return self.out_scale * (self.alpha * (vc @ self.w_align_lex) + self.w_up(q_h * self.w_down(vc)))

    def forward(
        self,
        h: torch.Tensor,
        v_true: torch.Tensor,
        *,
        k_true: torch.Tensor | None = None,
        v_shuf: torch.Tensor | None = None,
        k_shuf: torch.Tensor | None = None,
        mode: str = "true",
        tau: float | None = None,
        hard_deadzone: bool = True,
        return_gate: bool = False,
        **_: object,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = h.dtype
        if mode == "disabled":
            if return_gate:
                return h, torch.zeros((*h.shape[:-1], 1), dtype=torch.float32, device=h.device)
            return h
        if mode == "true":
            if k_true is None:
                raise ValueError("true mode requires k_true")
            k_sel, v_sel = k_true, v_true
        elif mode == "shuffled":
            if k_shuf is None or v_shuf is None:
                raise ValueError("shuffled mode requires k_shuf and v_shuf")
            k_sel, v_sel = k_shuf, v_shuf
        elif mode == "dose_matched_sham":
            if k_true is None or v_shuf is None:
                raise ValueError("dose_matched_sham mode requires k_true and v_shuf")
            k_sel, v_sel = k_true, v_shuf
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        h_n = self.norm_h(h)
        g = self._compute_gate(h_n, k_sel, tau=tau, hard_deadzone=hard_deadzone)
        v = self._compute_value(h_n, v_sel)
        out = (h.float() + g * v).to(orig_dtype)
        if return_gate:
            return out, g
        return out


class MultiHeadContextDonorReader(nn.Module):
    """4-stream multi-head HC-gated, post-RMS zero-mean context-modulated donor Engram reader.

    Each of DeepSeek-V4.1's ``hc_mult`` (default 4) hyper-connection key streams independently
    gates one rank/hc_mult subspace of the context-modulated donor value:
      vc = rms_norm(v - v_mean) - v_post_mean
      q(h) = 2 * sigmoid(W_ctx(norm_h(h)))                       [B, L, rank]
      g(h, k) = gate_fn(norm_h(h), k_proj)                       [B, L, hc_mult]
      z = g.unsqueeze(-1) * (q(h) * W_down(vc)).view(..., hc, r)
      Delta h = out_scale * (alpha * g.mean(-1, True) * (vc @ W_align) + W_up(z.reshape(..., rank)))

    Modes:
      - ``"true"``:             k_true, v_true, (v_mean, v_post_mean)
      - ``"perm_sham"``:        k_true, v_shuf (cross-doc permuted real v), (v_mean, v_post_mean)
      - ``"dose_matched_sham"``:k_true, v_shuf (uniform random hash v), (v_mean_shuf, v_post_mean_shuf)
      - ``"shuffled"``:         k_shuf, v_shuf (uniform random hash v), (v_mean_shuf, v_post_mean_shuf)
      - ``"disabled"``:         exact identity (h, zeros([B, L, hc_mult]))
    """

    def __init__(
        self,
        d_model: int,
        d_donor: int = 5120,
        hc_mult: int = 4,
        rank: int = 1024,
        k_rank: int = 128,
        tau: float = 0.0,
        init_bias: float = 0.0,
        v_mean: torch.Tensor | None = None,
        v_post_mean: torch.Tensor | None = None,
        v_mean_shuf: torch.Tensor | None = None,
        v_post_mean_shuf: torch.Tensor | None = None,
        w_align_lex: torch.Tensor | None = None,
        out_scale: float = 1.0,
        use_ctx_mod: bool = True,
    ) -> None:
        super().__init__()
        if rank % hc_mult != 0:
            raise ValueError(f"rank ({rank}) must be divisible by hc_mult ({hc_mult})")
        self.d_model = d_model
        self.d_donor = d_donor
        self.hc_mult = hc_mult
        self.rank = rank
        self.head_rank = rank // hc_mult
        self.k_rank = k_rank
        self.tau = tau
        self.out_scale = float(out_scale)
        self.use_ctx_mod = bool(use_ctx_mod)

        vm = torch.zeros(d_donor, dtype=torch.float32) if v_mean is None else v_mean.detach().float().clone()
        vpm = torch.zeros(d_donor, dtype=torch.float32) if v_post_mean is None else v_post_mean.detach().float().clone()
        vms = vm.clone() if v_mean_shuf is None else v_mean_shuf.detach().float().clone()
        vpms = vpm.clone() if v_post_mean_shuf is None else v_post_mean_shuf.detach().float().clone()
        self.register_buffer("v_mean", vm)
        self.register_buffer("v_post_mean", vpm)
        self.register_buffer("v_mean_shuf", vms)
        self.register_buffer("v_post_mean_shuf", vpms)

        if w_align_lex is None:
            wa = torch.zeros(d_donor, d_model, dtype=torch.float32)
        else:
            wa = w_align_lex.detach().float().clone()
            # Scale by sqrt(d_donor) so unit-RMS inputs produce unit-RMS outputs (~1.0)
            col_norm = wa.pow(2).mean().sqrt().clamp(min=1e-6) * (d_donor ** 0.5)
            wa = wa / col_norm
        self.register_buffer("w_align_lex", wa)

        # Multi-head gate parameters (DeepSeek-native signed-sqrt sigmoid per HC stream)
        self.norm_h = RMSNormFP32(d_model, learnable=True)
        self.w_k_down = nn.Linear(d_donor, k_rank, bias=False)
        self.w_k_up = nn.Linear(k_rank, d_model, bias=False)
        nn.init.zeros_(self.w_k_up.weight)
        self.w_g = nn.Parameter(torch.ones(hc_mult, d_model, dtype=torch.float32))
        self.gate_bias = nn.Parameter(torch.full((hc_mult,), float(init_bias), dtype=torch.float32))

        # Optional context-modulated strictly zero-mean linear value parameters
        if self.use_ctx_mod:
            self.w_ctx: nn.Linear | None = nn.Linear(d_model, rank, bias=False)
            nn.init.zeros_(self.w_ctx.weight)
        else:
            self.w_ctx = None
        self.alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.w_down = nn.Linear(d_donor, rank, bias=False)
        self.w_up = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.w_up.weight)

    @staticmethod
    def _center_rms_zero_mean(
        v: torch.Tensor,
        v_mean: torch.Tensor,
        v_post_mean: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        vc = v.float() - v_mean.float()
        vc = vc * torch.rsqrt(vc.pow(2).mean(dim=-1, keepdim=True) + eps)
        return vc - v_post_mean.float()

    def _compute_gate(
        self,
        h_n: torch.Tensor,
        k_donor: torch.Tensor,
        *,
        tau: float | None = None,
        hard_deadzone: bool = True,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        kf = k_donor.float()
        k_proj = (kf @ self.w_align_lex) + self.w_k_up(self.w_k_down(kf))
        k_n = k_proj * torch.rsqrt(k_proj.pow(2).mean(dim=-1, keepdim=True) + eps)
        dot = (h_n.unsqueeze(2) * self.w_g.view(1, 1, self.hc_mult, self.d_model) * k_n).sum(dim=-1) / (
            self.d_model ** 0.5
        )
        mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
        signed = torch.where(dot < 0.0, -mag, mag)
        g_raw = torch.sigmoid(signed + self.gate_bias.view(1, 1, self.hc_mult).float())
        eff_tau = self.tau if tau is None else tau
        if hard_deadzone and eff_tau > 0.0:
            return F.relu(g_raw - eff_tau) / max(1e-6, 1.0 - eff_tau)
        return g_raw

    def _compute_value(
        self,
        h_n: torch.Tensor,
        v_donor: torch.Tensor,
        g: torch.Tensor,
        v_mean: torch.Tensor,
        v_post_mean: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        return_mean_ortho: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h_n.shape
        vc = self._center_rms_zero_mean(v_donor, v_mean, v_post_mean)
        if self.use_ctx_mod:
            assert self.w_ctx is not None
            q_h: torch.Tensor | None = 2.0 * torch.sigmoid(self.w_ctx(h_n))
            z_pre = q_h * self.w_down(vc)
        else:
            q_h = None
            z_pre = self.w_down(vc)
        z = z_pre.view(bsz, seq_len, self.hc_mult, self.head_rank)
        z_gated = (g.unsqueeze(-1) * z).reshape(bsz, seq_len, self.rank)
        g_lex = g.mean(dim=-1, keepdim=True)
        delta = self.out_scale * (self.alpha * g_lex * (vc @ self.w_align_lex) + self.w_up(z_gated))
        if not return_mean_ortho:
            return delta

        # Per-sequence mean-orthogonality penalty with detached gates (prevents gate collapse)
        if token_mask is not None:
            m = token_mask.float().unsqueeze(-1)
            v_bar = (vc * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp(min=1.0)
        else:
            v_bar = vc.mean(dim=1, keepdim=True)
        u_bar = self.w_down(v_bar)
        z_bar = (q_h * u_bar) if self.use_ctx_mod else u_bar.expand(bsz, seq_len, self.rank)
        z_bar = z_bar.view(bsz, seq_len, self.hc_mult, self.head_rank)
        g_d = g.detach()
        z_bar_gated = (g_d.unsqueeze(-1) * z_bar).reshape(bsz, seq_len, self.rank)
        g_lex_d = g_d.mean(dim=-1, keepdim=True)
        delta_bar_unscaled = self.alpha * g_lex_d * (v_bar @ self.w_align_lex) + self.w_up(z_bar_gated)
        if token_mask is not None:
            mf = token_mask.float()
            l_delta = (delta_bar_unscaled.pow(2).mean(dim=-1) * mf).sum() / mf.sum().clamp(min=1.0)
        else:
            l_delta = delta_bar_unscaled.pow(2).mean()
        mean_ortho = l_delta + u_bar.pow(2).mean()
        return delta, mean_ortho

    def forward(
        self,
        h: torch.Tensor,
        v_true: torch.Tensor,
        *,
        k_true: torch.Tensor | None = None,
        v_shuf: torch.Tensor | None = None,
        k_shuf: torch.Tensor | None = None,
        mode: str = "true",
        tau: float | None = None,
        hard_deadzone: bool = True,
        return_gate: bool = False,
        token_mask: torch.Tensor | None = None,
        return_mean_ortho: bool = False,
        **_: object,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        orig_dtype = h.dtype
        if mode == "disabled":
            if return_mean_ortho and return_gate:
                return (
                    h,
                    torch.zeros((*h.shape[:-1], self.hc_mult), dtype=torch.float32, device=h.device),
                    h.new_zeros((), dtype=torch.float32),
                )
            if return_mean_ortho:
                return h, h.new_zeros((), dtype=torch.float32)
            if return_gate:
                return h, torch.zeros((*h.shape[:-1], self.hc_mult), dtype=torch.float32, device=h.device)
            return h
        if mode == "true":
            if k_true is None:
                raise ValueError("true mode requires k_true")
            k_sel, v_sel = k_true, v_true
            vm, vpm = self.v_mean, self.v_post_mean
        elif mode == "perm_sham":
            if k_true is None or v_shuf is None:
                raise ValueError("perm_sham mode requires k_true and v_shuf")
            k_sel, v_sel = k_true, v_shuf
            vm, vpm = self.v_mean, self.v_post_mean
        elif mode == "dose_matched_sham":
            if k_true is None or v_shuf is None:
                raise ValueError("dose_matched_sham mode requires k_true and v_shuf")
            k_sel, v_sel = k_true, v_shuf
            vm, vpm = self.v_mean_shuf, self.v_post_mean_shuf
        elif mode == "shuffled":
            if k_shuf is None or v_shuf is None:
                raise ValueError("shuffled mode requires k_shuf and v_shuf")
            k_sel, v_sel = k_shuf, v_shuf
            vm, vpm = self.v_mean_shuf, self.v_post_mean_shuf
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        h_n = self.norm_h(h)
        g = self._compute_gate(h_n, k_sel, tau=tau, hard_deadzone=hard_deadzone)
        if return_mean_ortho:
            delta, mean_ortho = self._compute_value(
                h_n, v_sel, g, vm, vpm, token_mask=token_mask, return_mean_ortho=True
            )
            out = (h.float() + delta).to(orig_dtype)
            if return_gate:
                return out, g, mean_ortho
            return out, mean_ortho
        delta = self._compute_value(h_n, v_sel, g, vm, vpm)
        out = (h.float() + delta).to(orig_dtype)
        if return_gate:
            return out, g
        return out


class CausalEngramCrossAttnReader(nn.Module):
    """Causal multi-head cross-attention Engram reader with null-slot softmax & special-token masking.

    At each position ``t``, query ``Q(h_t)`` attends causally over ``s <= t`` donor Engram entries
    ``(K(h_s, k_s), V(v_s))`` plus a learnable null slot ``null_logit[h]`` with zero value.
    This lets generation positions (e.g. ``'\\n\\n'``) retrieve entity-bound Engram rows from
    earlier subject tokens directly across Gated DeltaNet decay, while strictly blocking unmapped
    special tokens (zero donor rows) from firing.

    Modes:
      - ``"true"``:              k_true, v_true, valid_mask(v_true), (v_mean, v_post_mean)
      - ``"perm_sham"``:         k_true, v_shuf, valid_mask(v_true), (v_mean, v_post_mean)
      - ``"dose_matched_sham"``: k_true, v_shuf, valid_mask(v_true), (v_mean_shuf, v_post_mean_shuf)
      - ``"shuffled"``:          k_shuf, v_shuf, valid_mask(v_shuf), (v_mean_shuf, v_post_mean_shuf)
      - ``"disabled"``:          exact identity (h, zeros([B, L, n_heads]))
    """

    def __init__(
        self,
        d_model: int,
        d_donor: int = 5120,
        hc_mult: int = 4,
        n_heads: int = 8,
        d_k: int = 64,
        d_v: int = 128,
        init_null_logit: float = 1.0,
        init_self_bias: float = 0.0,
        v_mean: torch.Tensor | None = None,
        v_post_mean: torch.Tensor | None = None,
        v_mean_shuf: torch.Tensor | None = None,
        v_post_mean_shuf: torch.Tensor | None = None,
        w_align_lex: torch.Tensor | None = None,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_donor = d_donor
        self.hc_mult = hc_mult
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.init_null_logit = float(init_null_logit)
        self.out_scale = float(out_scale)

        vm = torch.zeros(d_donor, dtype=torch.float32) if v_mean is None else v_mean.detach().float().clone()
        vpm = torch.zeros(d_donor, dtype=torch.float32) if v_post_mean is None else v_post_mean.detach().float().clone()
        vms = vm.clone() if v_mean_shuf is None else v_mean_shuf.detach().float().clone()
        vpms = vpm.clone() if v_post_mean_shuf is None else v_post_mean_shuf.detach().float().clone()
        self.register_buffer("v_mean", vm)
        self.register_buffer("v_post_mean", vpm)
        self.register_buffer("v_mean_shuf", vms)
        self.register_buffer("v_post_mean_shuf", vpms)

        if w_align_lex is None:
            wa = torch.zeros(d_donor, d_model, dtype=torch.float32)
        else:
            wa = w_align_lex.detach().float().clone()
            col_norm = wa.pow(2).mean().sqrt().clamp(min=1e-6) * (d_donor ** 0.5)
            wa = wa / col_norm
        self.register_buffer("w_align_lex", wa)

        self.norm_h = RMSNormFP32(d_model, learnable=True)
        self.s_k = nn.Parameter(torch.full((hc_mult,), 1.0 / hc_mult, dtype=torch.float32))
        self.w_q = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.w_k_h = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.w_k_e = nn.Linear(d_donor, n_heads * d_k, bias=False)
        nn.init.zeros_(self.w_k_e.weight)
        self.w_v = nn.Linear(d_donor, n_heads * d_v, bias=False)
        self.w_o = nn.Linear(n_heads * d_v, d_model, bias=False)
        nn.init.zeros_(self.w_o.weight)
        self.null_logit = nn.Parameter(torch.full((n_heads,), float(init_null_logit), dtype=torch.float32))
        self.self_bias = nn.Parameter(torch.full((n_heads,), float(init_self_bias), dtype=torch.float32))

    def forward(
        self,
        h: torch.Tensor,
        v_true: torch.Tensor,
        *,
        k_true: torch.Tensor | None = None,
        v_shuf: torch.Tensor | None = None,
        k_shuf: torch.Tensor | None = None,
        mode: str = "true",
        tau: float | None = None,
        hard_deadzone: bool = True,
        return_gate: bool = False,
        return_attn: bool = False,
        token_mask: torch.Tensor | None = None,
        return_mean_ortho: bool = False,
        kv_cache: dict[str, torch.Tensor] | None = None,
        **_: object,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        del tau, hard_deadzone
        orig_dtype = h.dtype
        bsz, seq_len, _ = h.shape
        if mode == "disabled":
            g0 = torch.zeros((bsz, seq_len, self.n_heads), dtype=torch.float32, device=h.device)
            res: list[torch.Tensor] = [h]
            if return_gate:
                res.append(g0)
            if return_attn:
                res.append(torch.zeros((bsz, self.n_heads, seq_len, seq_len), dtype=torch.float32, device=h.device))
            if return_mean_ortho:
                res.append(h.new_zeros((), dtype=torch.float32))
            return res[0] if len(res) == 1 else tuple(res)

        if mode == "true":
            if k_true is None:
                raise ValueError("true mode requires k_true")
            k_sel, v_sel = k_true, v_true
            valid_src = v_true
            vm, vpm = self.v_mean, self.v_post_mean
        elif mode == "perm_sham":
            if k_true is None or v_shuf is None:
                raise ValueError("perm_sham mode requires k_true and v_shuf")
            k_sel, v_sel = k_true, v_shuf
            valid_src = v_true
            vm, vpm = self.v_mean, self.v_post_mean
        elif mode == "dose_matched_sham":
            if k_true is None or v_shuf is None:
                raise ValueError("dose_matched_sham mode requires k_true and v_shuf")
            k_sel, v_sel = k_true, v_shuf
            valid_src = v_true
            vm, vpm = self.v_mean_shuf, self.v_post_mean_shuf
        elif mode == "shuffled":
            if k_shuf is None or v_shuf is None:
                raise ValueError("shuffled mode requires k_shuf and v_shuf")
            k_sel, v_sel = k_shuf, v_shuf
            valid_src = v_shuf
            vm, vpm = self.v_mean_shuf, self.v_post_mean_shuf
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        valid_mask = valid_src.float().abs().sum(dim=-1) > 1e-6  # [B, L]
        if token_mask is not None:
            valid_mask = valid_mask & token_mask.bool()

        h_n = self.norm_h(h)
        k_mix = torch.einsum("j,bljd->bld", self.s_k.float(), k_sel.float())
        q = self.w_q(h_n).view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)  # [B, H, L_q, d_k]
        k_cur = (self.w_k_h(h_n) + self.w_k_e(k_mix)).view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k_cur = k_cur * torch.rsqrt(k_cur.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

        vc = MultiHeadContextDonorReader._center_rms_zero_mean(v_sel, vm, vpm)
        vc = vc * valid_mask.float().unsqueeze(-1)
        v_cur = self.w_v(vc).view(bsz, seq_len, self.n_heads, self.d_v).transpose(1, 2)

        if kv_cache is not None:
            if "K" in kv_cache and kv_cache["K"].numel() > 0:
                k_all = torch.cat([kv_cache["K"], k_cur], dim=2)
                v_all = torch.cat([kv_cache["V"], v_cur], dim=2)
                valid_all = torch.cat([kv_cache["valid"], valid_mask], dim=1)
            else:
                k_all, v_all, valid_all = k_cur, v_cur, valid_mask
            kv_cache["K"] = k_all
            kv_cache["V"] = v_all
            kv_cache["valid"] = valid_all
        else:
            k_all, v_all, valid_all = k_cur, v_cur, valid_mask

        l_q = q.size(2)
        l_k = k_all.size(2)
        offset = l_k - l_q

        q_pos = torch.arange(offset, l_k, device=h.device).unsqueeze(1)
        k_pos = torch.arange(0, l_k, device=h.device).unsqueeze(0)
        is_self = (k_pos == q_pos).view(1, 1, l_q, l_k).float()
        scores = torch.matmul(q, k_all.transpose(-2, -1)) * (self.d_k ** -0.5) + self.self_bias.float().view(1, self.n_heads, 1, 1) * is_self  # [B, H, L_q, L_k]
        causal_ok = (k_pos <= q_pos).view(1, 1, l_q, l_k)
        allowed = causal_ok & valid_all.view(bsz, 1, 1, l_k)
        scores = scores.masked_fill(~allowed, -1e9)

        null_col = self.null_logit.float().view(1, self.n_heads, 1, 1).expand(bsz, self.n_heads, l_q, 1)
        scores_aug = torch.cat([scores, null_col], dim=-1)
        attn_aug = F.softmax(scores_aug, dim=-1)
        attn = attn_aug[..., :-1]  # [B, H, L_q, L_k]
        g_eff = attn.sum(dim=-1).transpose(1, 2)  # [B, L_q, H]

        ctx = torch.matmul(attn, v_all)  # [B, H, L_q, d_v]
        ctx_flat = ctx.transpose(1, 2).contiguous().view(bsz, l_q, self.n_heads * self.d_v)
        delta = self.out_scale * self.w_o(ctx_flat)
        out = (h.float() + delta).to(orig_dtype)

        res_out: list[torch.Tensor] = [out]
        if return_gate:
            res_out.append(g_eff)
        if return_attn:
            res_out.append(attn)
        if return_mean_ortho:
            m = valid_mask.float().unsqueeze(-1)
            v_bar = (vc * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_ortho = self.w_v(v_bar).pow(2).mean()
            res_out.append(mean_ortho)
        return res_out[0] if len(res_out) == 1 else tuple(res_out)


def attach_matched_lora(
    layers: nn.ModuleList,
    start_layer: int,
    target_proj_names: tuple[str, ...],
    *,
    rank: int = 16,
    alpha: float = 16.0,
) -> nn.ModuleList:
    """Wrap matching nn.Linear projections inside layers[start_layer:] with FP32 LoRALinearWrapper.

    Returns a ModuleList holding references to all newly created wrappers for optimizer/saving.
    """
    wrappers = nn.ModuleList()
    target_set = frozenset(target_proj_names)
    for li in range(start_layer, len(layers)):
        lyr = layers[li]
        for sub_name in ("self_attn", "linear_attn"):
            sub = getattr(lyr, sub_name, None)
            if sub is None:
                continue
            for pname in list(dict(sub.named_children()).keys()):
                if pname in target_set:
                    pmod = getattr(sub, pname)
                    if isinstance(pmod, nn.Linear):
                        w = LoRALinearWrapper(pmod, rank=rank, alpha=alpha).to(
                            device=pmod.weight.device
                        )
                        setattr(sub, pname, w)
                        wrappers.append(w)
    return wrappers
