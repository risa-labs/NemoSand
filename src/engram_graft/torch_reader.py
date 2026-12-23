"""PyTorch sparse-sentinel nonlinear Engram readers & controls for Track 2 (V100 FP16/FP32 safe)."""

from __future__ import annotations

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

    def __init__(self, d_model: int, target_params: int) -> None:
        super().__init__()
        # 3 * d_model * d_mid + d_model ~= target_params
        d_mid = max(64, int(round((target_params - d_model) / (3 * d_model))))
        self.d_model = d_model
        self.d_mid = d_mid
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
        return_gate: bool = False,
        **_: object,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = h.dtype
        h_n = self.norm_h(h)
        v = self.w_out(F.silu(self.w_1(h_n)) * self.w_2(h_n))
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
