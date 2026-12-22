"""Sparse sentinel gating, post-sigmoid mHC trunk isolation, and single-matrix folding."""

from __future__ import annotations

import math
from collections.abc import Sequence


def engram_signed_sqrt_gate(dot: float, clamp_eps: float = 1e-6) -> float:
    """DeepSeek-V4.1 signed square-root sigmoid gate: sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)).

    Note: At dot == 0.0, copysign(+1, +0.0) yields sigmoid(+1e-3) ~= 0.50025 (half-open!).
    Therefore, mHC stream masking MUST be applied post-sigmoid rather than zeroing w_gate.
    """
    mag = math.sqrt(max(abs(dot), clamp_eps))
    signed = -mag if dot < 0.0 else mag
    if signed >= 0.0:
        return 1.0 / (1.0 + math.exp(-signed))
    ez = math.exp(signed)
    return ez / (1.0 + ez)


RECT_GAMMA = 3.5
RECT_S0 = 1.0 / (1.0 + math.exp(RECT_GAMMA))
RECT_SCALE = 1.0 / (1.0 - RECT_S0)
RECT_BIAS = -RECT_S0 / (1.0 - RECT_S0)


def apply_sparse_gate_threshold(gate: float, tau: float, smooth_temp: float = 0.0) -> float:
    """Post-sigmoid sparsity threshold: ReLU-shift clamp(gate - tau, 0, 1) or zero-tail rectified smooth-step.

    When smooth_temp > 0.0 (M5-KL rectified smooth indicator), computes:
      gate * clamp((sigmoid((gate - tau) / smooth_temp) - sigmoid(-3.5)) / (1 - sigmoid(-3.5)), 0, 1),
    which is identically 0.0 for all gate <= tau - 3.5 * smooth_temp (zero 1,300-token CoT leakage)
    while preserving full dynamic range above tau without 40x compression skew.
    """
    if tau < 0.0:
        raise ValueError("tau must be >= 0.0")
    if smooth_temp < 0.0:
        raise ValueError("smooth_temp must be >= 0.0")
    if smooth_temp > 0.0:
        z = (gate - tau) / smooth_temp
        sig = 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))
        ind = RECT_SCALE * sig + RECT_BIAS
        if ind <= 0.0:
            return 0.0
        if ind > 1.0:
            ind = 1.0
        val = gate * ind
        return 0.0 if val <= 0.0 else (1.0 if val >= 1.0 else val)
    val = gate - tau
    if val <= 0.0:
        return 0.0
    return 1.0 if val >= 1.0 else val


def resolve_three_phase_schedule(
    phase: int,
    *,
    alpha_prefill: float = 0.80,
    tau_prefill: float = 0.05,
    alpha_think: float = 0.30,
    tau_think: float = 0.07,
    alpha_answer: float = 0.80,
    tau_answer: float = 0.05,
) -> tuple[float, float]:
    """Return (alpha, tau) for Phase 0 (Prompt/Prefill), Phase 1 ([THINK]), or Phase 2 (Post-[/THINK] Answer)."""
    if phase == 1:
        return float(alpha_think), float(tau_think)
    if phase == 2:
        return float(alpha_answer), float(tau_answer)
    return float(alpha_prefill), float(tau_prefill)


def apply_mhc_stream_mask(
    stream_dots: Sequence[float],
    *,
    tau: float = 0.0,
    smooth_temp: float = 0.0,
    stream_mask: Sequence[float] = (0.0, 0.0, 1.0),
    alpha: float = 1.0,
    keep: float = 1.0,
) -> list[float]:
    """Compute effective per-stream mHC gates with post-sigmoid sparsity threshold and stream isolation."""
    if len(stream_dots) != len(stream_mask):
        raise ValueError("stream_dots and stream_mask length mismatch")
    out: list[float] = []
    for dot, sm in zip(stream_dots, stream_mask):
        g = engram_signed_sqrt_gate(dot)
        g = apply_sparse_gate_threshold(g, tau, smooth_temp=smooth_temp)
        out.append(g * float(keep) * float(sm) * float(alpha))
    return out


def compute_engram_update(
    stream_dots_true: Sequence[float],
    val_true: Sequence[float],
    *,
    mode: int | str = 0,
    stream_dots_shuf: Sequence[float] | None = None,
    val_shuf: Sequence[float] | None = None,
    tau: float = 0.0,
    smooth_temp: float = 0.0,
    stream_mask: Sequence[float] = (0.0, 0.0, 1.0),
    alpha: float = 1.0,
    keep: float = 1.0,
) -> tuple[list[float], list[list[float]]]:
    """Reference sidecar update supporting TRUE_HASH (0), SHUFFLED_HASH (1), and DOSE_MATCHED_SHAM (2).

    Returns ``(effective_gates, per_stream_deltas)`` where ``effective_gates`` has shape ``[n_stream]``
    and ``per_stream_deltas`` has shape ``[n_stream][d_emb]``.

    In ``DOSE_MATCHED_SHAM`` mode (``mode=2`` or ``"dose_matched_sham"``), the gate is computed
    from ``stream_dots_true`` (identical firing rate and magnitude to ``TRUE_HASH``) while the
    injected value vector is taken from ``val_shuf`` (scrambled rows).
    """
    if isinstance(mode, str):
        m_low = mode.strip().lower()
        if m_low in ("0", "true", "true_hash"):
            mode_id = 0
        elif m_low in ("1", "shuffled", "shuffled_hash"):
            mode_id = 1
        elif m_low in ("2", "dose_matched_sham", "sham"):
            mode_id = 2
        else:
            raise ValueError(f"Unknown engram mode: {mode!r}")
    else:
        mode_id = int(mode)
        if mode_id not in (0, 1, 2):
            raise ValueError(f"Unknown engram mode id: {mode_id}")

    if mode_id == 0:
        dots = stream_dots_true
        val = val_true
    elif mode_id == 1:
        if stream_dots_shuf is None or val_shuf is None:
            raise ValueError("SHUFFLED_HASH mode requires stream_dots_shuf and val_shuf")
        dots = stream_dots_shuf
        val = val_shuf
    else:
        if val_shuf is None:
            raise ValueError("DOSE_MATCHED_SHAM mode requires val_shuf")
        dots = stream_dots_true
        val = val_shuf

    gates = apply_mhc_stream_mask(
        dots,
        tau=tau,
        smooth_temp=smooth_temp,
        stream_mask=stream_mask,
        alpha=alpha,
        keep=keep,
    )
    deltas = [[g * float(v) for v in val] for g in gates]
    return gates, deltas


def fold_linear_projection_stdlib(
    translator: Sequence[Sequence[float]],
    donor_weight: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Fold W_grafted = translator @ donor_weight so zero extra runtime matmul is incurred."""
    if not translator or not donor_weight:
        raise ValueError("Matrices must be non-empty")
    d_out = len(translator)
    d_mid = len(translator[0])
    if len(donor_weight) != d_mid:
        raise ValueError(f"Dimension mismatch: translator cols={d_mid} vs donor rows={len(donor_weight)}")
    d_in = len(donor_weight[0])
    folded = [[0.0] * d_in for _ in range(d_out)]
    for i in range(d_out):
        t_row = translator[i]
        f_row = folded[i]
        for k in range(d_mid):
            tk = t_row[k]
            if tk == 0.0:
                continue
            d_row = donor_weight[k]
            for j in range(d_in):
                f_row[j] += tk * d_row[j]
    return folded
