"""Cross-OS unit, numerical, CLI, mmap, and zero-leak sanitization tests for engram-graft."""

from __future__ import annotations

import json
import math
import pathlib
import re
import struct
import subprocess
import sys

import pytest

from engram_graft import (
    CausalCrossTokenizerBridge,
    EngramMmapTable,
    apply_mhc_stream_mask,
    apply_sparse_gate_threshold,
    compute_engram_row_ids,
    dequantize_q8_0_row,
    engram_signed_sqrt_gate,
    fold_linear_projection_stdlib,
    grade_selective_factual_answer,
    match_shared_vocabulary,
    resolve_three_phase_schedule,
    shuffle_in_bucket,
    summarize_selective_risk_coverage,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_rolling_hash_and_shuffled_control_invariants() -> None:
    token_map = list(range(1024))
    mult = (76632096046245, 4839876093313, 35959672319349, 73987337458391)
    primes = tuple(16000057 + 2 * i for i in range(24))
    offsets = tuple(i * 16000200 for i in range(24))

    ds_ids = [101, 205, 309, 412]
    r_true = compute_engram_row_ids(
        ds_ids,
        token_map=token_map,
        pad_mapped=2,
        multipliers=mult,
        head_offsets=offsets,
        head_primes=primes,
        shuffled=False,
    )
    r_shuf = compute_engram_row_ids(
        ds_ids,
        token_map=token_map,
        pad_mapped=2,
        multipliers=mult,
        head_offsets=offsets,
        head_primes=primes,
        shuffled=True,
        shuffle_seed=42,
    )
    assert len(r_true) == 24
    assert len(r_shuf) == 24
    assert r_true != r_shuf
    for col in range(24):
        assert offsets[col] <= r_true[col] < offsets[col] + primes[col]
        assert offsets[col] <= r_shuf[col] < offsets[col] + primes[col]

    # Determinism check
    r_true_2 = compute_engram_row_ids(
        ds_ids,
        token_map=token_map,
        pad_mapped=2,
        multipliers=mult,
        head_offsets=offsets,
        head_primes=primes,
        shuffled=False,
    )
    assert r_true == r_true_2


def test_causal_cross_tokenizer_bridge_byte_equivalence() -> None:
    # Different subword splits producing identical byte boundary at end of sequence
    recip_a = {10: b"Import", 11: b"-", 12: b"attribut", 13: b"ing"}
    recip_b = {20: b"Im", 21: b"port-attri", 22: b"buting"}

    def donor_bpe(raw: bytes) -> list[int]:
        # Group every 3 bytes deterministically
        return [100 + sum(raw[i : i + 3]) for i in range(0, len(raw), 3)]

    br_a = CausalCrossTokenizerBridge(
        recipient_decode_piece=lambda t: recip_a[t],
        recipient_is_control=lambda t: t < 10,
        donor_encode_utf8=donor_bpe,
        window_tokens=8,
    )
    br_b = CausalCrossTokenizerBridge(
        recipient_decode_piece=lambda t: recip_b[t],
        recipient_is_control=lambda t: t < 10,
        donor_encode_utf8=donor_bpe,
        window_tokens=8,
    )

    dead_a, ids_a = br_a.donor_suffix_ids([1, 10, 11, 12, 13], pos=4)  # token 1 is BOS control
    dead_b, ids_b = br_b.donor_suffix_ids([1, 20, 21, 22], pos=3)
    assert not dead_a and not dead_b
    assert ids_a == ids_b

    # Control token itself is marked DEAD
    dead_bos, ids_bos = br_a.donor_suffix_ids([1, 10], pos=0)
    assert dead_bos and ids_bos == []


def test_q8_0_dequant_and_cross_os_mmap(tmp_path: pathlib.Path) -> None:
    # Construct 3 rows of 256-dim Q8_0 (8 blocks * 34 bytes = 272 bytes/row) + 192-byte header
    header = b"GGUF" + b"\x00" * 188
    rows_raw = bytearray(header)
    for row_idx in range(3):
        scale = 0.25 * (row_idx + 1)
        scale_f16 = struct.pack("<e", scale)
        for blk in range(8):
            qs = bytes(((j + blk - 16) & 0xFF) for j in range(32))
            rows_raw.extend(scale_f16 + qs)

    fpath = tmp_path / "mini_engram_q8_0.gguf_file"
    fpath.write_bytes(bytes(rows_raw))

    with EngramMmapTable(fpath, data_offset=192, num_rows=3, head_dim=256) as tbl:
        r0 = tbl.get_row(0)
        r2 = tbl.get_row(2)
        cat = tbl.gather_concat([0, 2])
    assert len(r0) == 256
    assert len(cat) == 512
    # Row 0 block 0 j=0 has q = -16, scale = 0.25 -> -4.0
    assert math.isclose(r0[0], -4.0, rel_tol=1e-5)
    # Row 2 block 0 j=0 has q = -16, scale = 0.75 -> -12.0
    assert math.isclose(r2[0], -12.0, rel_tol=1e-5)
    # Verify Windows NTFS file can be unlinked cleanly after context-manager exit
    fpath.unlink()
    assert not fpath.exists()


def test_post_sigmoid_mhc_mask_avoids_zero_dot_half_open_trap() -> None:
    # At dot == 0.0, DeepSeek-V4.1 signed-sqrt gate returns sigmoid(sqrt(1e-6)) ~= 0.50025!
    g_zero = engram_signed_sqrt_gate(0.0)
    assert 0.500 < g_zero < 0.501

    # Post-sigmoid stream_mask={0, 0, 1} forces Streams 0 & 1 to exact 0.0 even when dot=0.0!
    masked = apply_mhc_stream_mask([0.0, 2.0, 1.0], tau=0.05, stream_mask=(0.0, 0.0, 1.0), alpha=0.80)
    assert masked[0] == 0.0
    assert masked[1] == 0.0
    assert masked[2] > 0.0

    # Hard sparsity threshold silences low background leakage completely
    assert apply_sparse_gate_threshold(0.049, tau=0.05) == 0.0
    assert math.isclose(apply_sparse_gate_threshold(0.18, tau=0.05), 0.13, rel_tol=1e-6)


def test_donor_projection_folding_exactness() -> None:
    # Verify (P @ W_donor) @ r == P @ (W_donor @ r)
    p_mat = [[0.5, -1.0, 0.25], [1.5, 0.0, -0.5]]
    w_donor = [[2.0, -1.0, 0.5, 1.0], [0.0, 3.0, -2.0, 0.5], [-4.0, 1.0, 1.0, -2.0]]
    r_vec = [1.2, -0.4, 2.5, -1.0]

    w_folded = fold_linear_projection_stdlib(p_mat, w_donor)
    y_folded = [sum(w_folded[i][j] * r_vec[j] for j in range(4)) for i in range(2)]

    mid = [sum(w_donor[k][j] * r_vec[j] for j in range(4)) for k in range(3)]
    y_two_step = [sum(p_mat[i][k] * mid[k] for k in range(3)) for i in range(2)]
    for a, b in zip(y_folded, y_two_step):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def test_shared_vocab_matching_and_cli_execution() -> None:
    donor = [(0, b"<bos>", True), (10, b" sequence", False), (11, b" sequence", False), (12, b"Goby\xc3\xb4", False)]
    recip = [(1, b"<s>", True), (500, b" sequence", False), (800, b"other", False), (900, b"Goby\xc3\xb4", False)]
    pairs = match_shared_vocabulary(donor, recip)
    assert pairs == [(10, 500, b" sequence"), (12, 900, b"Goby\xc3\xb4")]

    p1 = subprocess.run(
        [sys.executable, "-m", "engram_graft", "hash-demo"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    d1 = json.loads(p1.stdout)
    assert d1["n_heads"] == 24 and not d1["dead"]

    p2 = subprocess.run(
        [sys.executable, "-m", "engram_graft", "audit-results", "--results-dir", "results"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    d2 = json.loads(p2.stdout)
    assert d2["mxfp4_m4_sparse_omni100"]["grafted_acc"] == 0.18
    assert d2["mxfp4_m4_sparse_omni100"]["shuffled_acc"] == 0.14
    assert d2["v02_kernel_and_selective_audit"]["warm_fetch_speedup_x"] == 80.21
    assert d2["v02_kernel_and_selective_audit"]["cache_max_delta_logit"] == 0.0
    assert d2["v02_kernel_and_selective_audit"]["union_mx1_and_3phase_aaii128_correct"] == 78


def test_zero_private_leaks_across_repository() -> None:
    # Build patterns dynamically so this test file itself contains zero literal forbidden strings
    forbidden = [
        re.compile(r"[C-Z]:\\Users\\", re.IGNORECASE),
        re.compile(r"/home/" + r"rna4219", re.IGNORECASE),
        re.compile(r"\bR-" + r"ASI\b"),
        re.compile(r"unified-swarm-" + r"architecture", re.IGNORECASE),
        re.compile(r"qa-knowledge-" + r"base", re.IGNORECASE),
    ]
    checked = 0
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(p.startswith(".git") or p.endswith(".tsuzuri") or p in ("__pycache__", ".pytest_cache") for p in rel_parts):
            continue
        if path.suffix.lower() in (".pyc", ".pyd", ".so", ".dll", ".exe", ".bin", ".npy", ".jpg", ".jpeg", ".png", ".webp"):
            continue
        txt = path.read_text(encoding="utf-8", errors="replace")
        checked += 1
        for pat in forbidden:
            m = pat.search(txt)
            assert m is None, f"Forbidden leak {pat.pattern!r} found in {path.relative_to(REPO_ROOT)}: {m.group(0)!r}"
    assert checked >= 8


def test_deploy_templates_and_auto_init_patch_contract() -> None:
    svc = (REPO_ROOT / "deploy" / "nemosand.service.example").read_text(encoding="utf-8")
    sh = (REPO_ROOT / "deploy" / "run_nemosand_server.sh").read_text(encoding="utf-8")
    diff = (REPO_ROOT / "patches" / "llama_cpp_b13522" / "nemochonk.cpp.diff").read_text(encoding="utf-8")

    for text in (svc, sh, diff):
        assert "NEMOSAND_ENGRAM_AUTO" in text
        assert "NEMOSAND_KV_BIN" in text
        assert "NEMOSAND_GATE_BIN" in text
    assert "NEMOSAND_ALPHA0=0.80" in svc
    assert "NEMOSAND_TAU0=0.05" in svc
    assert "NEMOSAND_SMASK=0,0,1" in svc
    assert "nc_engram_maybe_auto_init" in diff


def test_h4_three_phase_schedule_and_prompt_anchored_bridge() -> None:
    pieces = {
        10: b"ISO",
        11: b" C23",
        12: b"?",
        20: b" noisy",
        21: b" thought",
        30: b"The",
        31: b" nonterminal",
    }
    encoded_inputs: list[bytes] = []

    def donor_bpe(raw: bytes) -> list[int]:
        encoded_inputs.append(raw)
        return [100 + b for b in raw[:8]]

    # Sequence: <s>(1) [INST](3) ISO(10) C23(11) ?(12) [/INST](4) [THINK](34) noisy(20) thought(21) [/THINK](35) The(30) nonterminal(31)
    seq = [1, 3, 10, 11, 12, 4, 34, 20, 21, 35, 30, 31]

    # Mode 0 (v0.1.0 hard stop): first token after [/THINK] (pos=10) only sees b"The"
    br0 = CausalCrossTokenizerBridge(
        recipient_decode_piece=lambda t: pieces[t],
        recipient_is_control=lambda t: t < 10 or t in (34, 35),
        donor_encode_utf8=donor_bpe,
        window_tokens=6,
        think_bridge_mode=0,
    )
    dead0, _ = br0.donor_suffix_ids(seq, pos=10)
    assert not dead0 and encoded_inputs[-1] == b"The"

    # Mode 2 (prompt-anchored post-[/THINK]): pos=10 jumps over [THINK]..[/THINK] to prompt tail b"ISO C23?\nThe"!
    br2 = CausalCrossTokenizerBridge(
        recipient_decode_piece=lambda t: pieces[t],
        recipient_is_control=lambda t: t < 10 or t in (34, 35),
        donor_encode_utf8=donor_bpe,
        window_tokens=6,
        think_bridge_mode=2,
    )
    p_prompt, _, _ = br2.classify_token_phase(seq, pos=4)
    p_think, _, _ = br2.classify_token_phase(seq, pos=8)
    p_ans, open_p, close_p = br2.classify_token_phase(seq, pos=10)
    assert (p_prompt, p_think, p_ans) == (0, 1, 2)
    assert open_p == 6 and close_p == 9

    dead2, _ = br2.donor_suffix_ids(seq, pos=10)
    assert not dead2 and encoded_inputs[-1] == b"ISO C23?\nThe"

    # Multi-turn check: second turn prompt [INST](3) ISO(10) must reset back to Phase 0!
    seq_turn2 = seq + [2, 3, 10]
    p_turn2, _, _ = br2.classify_token_phase(seq_turn2, pos=len(seq_turn2) - 1)
    assert p_turn2 == 0

    assert resolve_three_phase_schedule(0) == (0.80, 0.05)
    assert resolve_three_phase_schedule(1) == (0.30, 0.07)
    assert resolve_three_phase_schedule(2) == (0.80, 0.05)


def test_h5_hot_row_cache_bit_exactness_and_h6_smooth_gate(tmp_path: pathlib.Path) -> None:
    header = b"GGUF" + b"\x00" * 188
    rows_raw = bytearray(header)
    for row_idx in range(4):
        scale_f16 = struct.pack("<e", 0.125 * (row_idx + 1))
        for blk in range(8):
            qs = bytes(((j * 3 + blk - 10) & 0xFF) for j in range(32))
            rows_raw.extend(scale_f16 + qs)
    fpath = tmp_path / "cached_q8.gguf_file"
    fpath.write_bytes(bytes(rows_raw))

    with EngramMmapTable(fpath, data_offset=192, num_rows=4, head_dim=256, cache_slots=0) as uncached, \
         EngramMmapTable(fpath, data_offset=192, num_rows=4, head_dim=256, cache_slots=16) as cached:
        a1 = uncached.get_row(2)
        b1 = cached.get_row(2)
        b2 = cached.get_row(2)
        assert a1 == b1 == b2
        assert cached.cache_misses == 1 and cached.cache_hits == 1

    # Smooth-step gate attenuates below tau and preserves full dynamic range above tau without 40x compression skew
    g_low = apply_sparse_gate_threshold(0.01, tau=0.05, smooth_temp=0.01)
    g_mid = apply_sparse_gate_threshold(0.06, tau=0.05, smooth_temp=0.01)
    g_high = apply_sparse_gate_threshold(0.35, tau=0.05, smooth_temp=0.01)
    assert g_low < 0.001
    assert g_mid > 0.04  # vs ReLU-shift 0.010 (4x better signal retention on moderate p95 hits!)
    assert math.isclose(g_high, 0.35, rel_tol=1e-4)


def test_h7_selective_risk_coverage_dual_abstention_grading() -> None:
    # Curly U+2019 apostrophe prose refusal after CoT
    cot_prose_refusal = (
        "[THINK]I don't know the exact credit enhancement figure. Do not guess.[/THINK]"
        "I\u2019m not certain of the exact credit enhancement percentage and would want to verify it."
    )
    g = grade_selective_factual_answer(cot_prose_refusal, "17.4%")
    assert g["strict_verdict"] == "incorrect"
    assert g["semantic_verdict"] == "abstain"

    g_kw = grade_selective_factual_answer("[THINK]Unsure.[/THINK]ABSTAIN", "17.4%")
    assert g_kw["strict_verdict"] == "abstain" and g_kw["semantic_verdict"] == "abstain"

    g_ok = grade_selective_factual_answer("[THINK]C23 grammar.[/THINK]The nonterminal is `attribute-specifier-sequence`.", "attribute-specifier-sequence")
    assert g_ok["strict_verdict"] == "correct" and g_ok["semantic_verdict"] == "correct"

    rc = summarize_selective_risk_coverage(["correct", "abstain", "incorrect", "abstain"])
    assert rc["coverage"] == 0.5
    assert rc["selective_risk"] == 0.5
    assert rc["omniscience_score"] == 0.0


def test_dose_matched_sham_invariants() -> None:
    from engram_graft.gating import compute_engram_update

    dots_true = [0.2, -0.3, 1.4]
    dots_shuf = [-0.8, -0.5, -1.2]
    val_true = [1.0, -2.0, 0.5, 3.0]
    val_shuf = [-0.7, 0.4, 2.2, -1.1]

    g_true, d_true = compute_engram_update(
        dots_true, val_true, mode=0, tau=0.50, stream_mask=(0.0, 0.0, 1.0), alpha=1.0
    )
    g_sham, d_sham = compute_engram_update(
        dots_true, val_true, mode="dose_matched_sham", val_shuf=val_shuf,
        tau=0.50, stream_mask=(0.0, 0.0, 1.0), alpha=1.0
    )
    g_shuf, d_shuf = compute_engram_update(
        dots_true, val_true, mode=1, stream_dots_shuf=dots_shuf, val_shuf=val_shuf,
        tau=0.50, stream_mask=(0.0, 0.0, 1.0), alpha=1.0
    )
    g_zero, d_zero = compute_engram_update(
        dots_true, val_true, mode=2, val_shuf=val_shuf,
        tau=0.50, stream_mask=(0.0, 0.0, 1.0), alpha=0.0
    )

    assert g_true == g_sham
    assert g_true[2] > 0.0 and g_shuf[2] == 0.0
    assert d_true[2] != d_sham[2]
    assert d_true[0] == d_sham[0] == [0.0] * 4
    assert g_zero == [0.0, 0.0, 0.0]
    assert all(x == 0.0 for row in d_zero for x in row)


def test_vectorized_q8_0_batch_bit_exact(tmp_path: pathlib.Path) -> None:
    np = pytest.importorskip("numpy")
    from engram_graft.q8_mmap import dequantize_q8_0_batch

    header = b"GGUF" + b"\x00" * 188
    rows_raw = bytearray(header)
    for row_idx in range(6):
        scale_f16 = struct.pack("<e", 0.0625 * (row_idx + 1))
        for blk in range(8):
            qs = bytes((((j * 5 + blk * 3 + row_idx) & 0xFF)) for j in range(32))
            rows_raw.extend(scale_f16 + qs)
    fpath = tmp_path / "batch_q8.gguf_file"
    fpath.write_bytes(bytes(rows_raw))

    with EngramMmapTable(fpath, data_offset=192, num_rows=6, head_dim=256) as tbl:
        batch = tbl.fetch_rows_batch([0, 3, -1, 5])
        assert batch.shape == (4, 256)
        assert batch.dtype == np.float32
        assert np.all(batch[2] == 0.0)
        for out_i, rid in enumerate([0, 3, 5]):
            ref = np.asarray(tbl.get_row(rid), dtype=np.float32)
            idx = 3 if rid == 5 else out_i
            assert float(np.max(np.abs(batch[idx] - ref))) <= 1e-6

        raw_slice = np.frombuffer(rows_raw[192:], dtype=np.uint8)
        direct = dequantize_q8_0_batch(raw_slice, head_dim=256)
        assert direct.shape == (6, 256)
        assert float(np.max(np.abs(direct[5] - batch[3]))) == 0.0
