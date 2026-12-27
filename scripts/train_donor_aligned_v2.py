"""Phase B: Track 2 v2 Donor-Aligned Engram Trainer & Full Sealed Evaluator (liberty, 2x V100-32GB).

Supports:
  --build-cache          Prehash prose_train, qa_train, anchor_train, anchor_eval, all 4 sealed prose
                         holdouts, and all 4 sealed QA benchmarks; precompute quantized base_nll_u8
                         (zero-overhead surprisal weighting), Familiar-vs-Novel donor N-gram masks,
                         and exact train-split (v_mean, v_post_mean) / (v_mean_shuf, v_post_mean_shuf).
  Training & Full Eval   MultiHeadContextDonorReader (4-stream HC gating + Dual-Tap L2+L10+L22),
                         ContextModulatedDonorReader, or parameter-matched FFNOnlyControl.
                         Exact fp32 recurrent-state verification (arXiv:2612.29580v1).
                         Cross-document permutation DOSE_MATCHED_SHAM (perm_sham) on both prose & QA.
                         Active-hook 20-item KV-cache greedy parity check with automatic fallback.
                         Exact two-sided binomial McNemar p-values vs Base, PERM_SHAM, and FFNOnly.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pathlib
import random
import re
import string
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from engram_graft.q8_mmap import EngramMmapTable
from engram_graft.torch_bridge import DS41CrossTokenizerBridge, load_ds41_engram_meta
from engram_graft.torch_reader import (
    CausalEngramCrossAttnReader,
    ContextModulatedDonorReader,
    FFNOnlyControl,
    MultiHeadContextDonorReader,
    attach_matched_lora,
    set_lora_enabled,
)

QA_SYSTEM_PROMPT = "Answer with only the short entity or name, no extra words."
DEFAULT_OUT_SCALES = {2: 0.0651, 7: 0.148, 10: 0.1792, 11: 0.182, 15: 0.2075, 19: 0.300, 22: 0.4657, 23: 0.4984, 30: 1.069}
SEALED_PROSE_NAMES = ("enwiki_clean_1k", "zhwiki_clean_500", "pubmed_eval_500", "tech_docs_eval_500")
SEALED_QA_NAMES = ("popqa-1000", "triviaqa-1000", "entityquestions-1000", "simpleqa-1000")


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(model).__name__}")


def get_hidden_size(model: torch.nn.Module) -> int:
    cfg = model.config
    tc = getattr(cfg, "text_config", cfg)
    return int(tc.hidden_size)


def normalize_answer(s: str) -> str:
    s = s.lower().strip()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def answer_matches_strict(pred: str, gold_aliases: list[str]) -> bool:
    """Strict exact normalized match (no substring/prefix false positives)."""
    p = normalize_answer(pred)
    if not p:
        return False
    return any(p == normalize_answer(g) for g in gold_aliases if normalize_answer(g))


def answer_matches(pred: str, gold_aliases: list[str]) -> bool:
    """Word-boundary alias containment match (removes unanchored len(p)>=3 prefix credit)."""
    p = normalize_answer(pred)
    if not p:
        return False
    for g in gold_aliases:
        gn = normalize_answer(g)
        if not gn:
            continue
        if p == gn or re.search(rf"(?<!\w){re.escape(gn)}(?!\w)", p):
            return True
    return False


def format_qa_prefix(tok, question: str) -> str:
    msgs = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_jsonl_any(path: pathlib.Path) -> list[dict]:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return [json.loads(l) for l in fh if l.strip()]
    with path.open("rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def parse_int_tuple(s: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def parse_scales_override(s: str) -> dict[int, float]:
    out = dict(DEFAULT_OUT_SCALES)
    if not s.strip():
        return out
    for part in s.split(","):
        k, v = part.strip().split(":")
        out[int(k.strip())] = float(v.strip())
    return out


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial probabilities <= P(k) symmetrically
    denom = 2.0 ** n if n < 1000 else float("inf")
    if math.isfinite(denom):
        cdf = sum(math.comb(n, i) for i in range(k + 1)) / denom
        return min(1.0, 2.0 * cdf)
    # Normal approximation fallback for huge n
    z = (abs(b - c) - 1.0) / math.sqrt(max(1.0, n))
    return math.erfc(max(0.0, z) / math.sqrt(2.0))


def mcnemar_stats(a_recs: list[dict], b_recs: list[dict], *, key: str = "correct") -> dict:
    # Align strictly by item id (fallback to question if id missing)
    b_map = {str(r.get("id", r.get("question"))): r for r in b_recs}
    paired = []
    for a in a_recs:
        k = str(a.get("id", a.get("question")))
        if k in b_map:
            paired.append((a, b_map[k]))
    a_wins = b_wins = both = neither = 0
    for a, b in paired:
        ca, cb = bool(a.get(key, False)), bool(b.get(key, False))
        if ca and cb:
            both += 1
        elif ca and not cb:
            a_wins += 1
        elif cb and not ca:
            b_wins += 1
        else:
            neither += 1
    return {
        "n_paired": len(paired),
        "a_wins": a_wins,
        "b_wins": b_wins,
        "both": both,
        "neither": neither,
        "delta_acc": round((a_wins - b_wins) / max(1, len(paired)), 4),
        "p_exact": round(exact_mcnemar_p(a_wins, b_wins), 6),
    }


def row_tuple_hash64(row: np.ndarray) -> int:
    """Deterministic 64-bit hash of a token's Engram row-ID tuple."""
    h = 14695981039346656037
    for x in row.tolist():
        h = ((h ^ (x & 0xFFFFFFFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def row_matrix_hashes64(mat: np.ndarray) -> np.ndarray:
    """Vectorized 64-bit FNV-1a-style hash per row of int32 matrix [L, K]."""
    arr = mat.astype(np.uint64, copy=False)
    h = np.full(arr.shape[0], np.uint64(14695981039346656037), dtype=np.uint64)
    prime = np.uint64(1099511628211)
    for c in range(arr.shape[1]):
        h = (h ^ arr[:, c]) * prime
    return h


def pad_batch_items(
    items: list[dict], pad_id: int, used_slots: tuple[int, ...]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, np.ndarray]]:
    max_t = max(len(it["ids"]) for it in items)
    bsz = len(items)
    x = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    loss_mask = torch.zeros((bsz, max_t - 1), dtype=torch.bool)
    has_bnll = all("base_nll_u8" in it for it in items)
    bnll = torch.zeros((bsz, max_t - 1), dtype=torch.float32) if has_bnll else None
    n_cols = items[0][f"r{used_slots[0]}"].shape[1]
    rdict = {f"r{sl}": np.full((bsz, max_t, n_cols), -1, dtype=np.int64) for sl in used_slots}
    for b, it in enumerate(items):
        t = len(it["ids"])
        x[b, :t] = torch.from_numpy(it["ids"].astype(np.int64))
        mask[b, :t] = True
        ls = int(it.get("loss_start", 0))
        if t - 1 > ls:
            loss_mask[b, ls: t - 1] = True
            if bnll is not None:
                u8 = it["base_nll_u8"]
                n_copy = min(len(u8), t - 1 - ls)
                if n_copy > 0:
                    bnll[b, ls: ls + n_copy] = torch.from_numpy(u8[:n_copy].astype(np.float32) / 20.0)
        for sl in used_slots:
            rdict[f"r{sl}"][b, :t] = it[f"r{sl}"]
    return x, mask, loss_mask, bnll, rdict


def hash_doc_list(
    rows: list[dict],
    rec_tok,
    bridge: DS41CrossTokenizerBridge,
    *,
    max_len: int,
    used_slots: tuple[int, ...],
    min_len: int = 16,
    qa: bool = False,
    limit: int | None = None,
    keep_tag: str = "",
) -> list[dict]:
    items = []
    src = rows[:limit] if limit is not None else rows
    for i, row in enumerate(src):
        if qa:
            prefix = format_qa_prefix(rec_tok, row["question"])
            p_ids = rec_tok.encode(prefix, add_special_tokens=False)
            ans = row["answers"][0] if row.get("answers") else ""
            eos_str = rec_tok.eos_token or ""
            full_ids = rec_tok.encode(prefix + ans + eos_str, add_special_tokens=False)[:max_len]
            if len(full_ids) <= len(p_ids):
                continue
            loss_start = max(0, len(p_ids) - 1)
            ids = full_ids
        else:
            ids = rec_tok.encode(row["text"], add_special_tokens=False)[:max_len]
            if len(ids) < min_len:
                continue
            loss_start = int(row.get("loss_start", 0))
            if loss_start >= len(ids) - 1:
                loss_start = 0
        item: dict = {
            "ids": np.asarray(ids, dtype=np.int32),
            "loss_start": loss_start,
            "stratum": row.get("stratum", ""),
            "domain": row.get("domain", keep_tag),
        }
        for sl in used_slots:
            item[f"r{sl}"] = bridge.hash_sequence(ids, slot=sl, shuffled=False).astype(np.int32)
        if qa:
            item["id"] = str(row.get("id", f"qa_{i}"))
            item["source"] = str(row.get("source", ""))
            item["question"] = row["question"]
            item["answers"] = list(row["answers"])
            item["prefix_ids"] = np.asarray(p_ids, dtype=np.int32)
            if "popularity_decile" in row:
                item["popularity_decile"] = int(row["popularity_decile"])
        items.append(item)
    return items


def project_donor_rows(
    table: EngramMmapTable,
    rids_blc: np.ndarray,
    w_v: torch.Tensor,
    w_k_flat: torch.Tensor | None,
    qk_weight: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    bsz, t_len, n_cols = rids_blc.shape
    flat_rids = rids_blc.reshape(bsz * t_len, n_cols)
    e_np = table.fetch_rows_batch(flat_rids).reshape(bsz, t_len, -1)
    e_gpu = torch.from_numpy(e_np).to(device=device, dtype=torch.float16, non_blocking=True)
    v_d = (e_gpu @ w_v.T).float()
    k_d = None
    if w_k_flat is not None and qk_weight is not None:
        k_raw = (e_gpu @ w_k_flat.T).view(bsz, t_len, 4, 5120).float()
        k_d = k_raw * qk_weight.view(1, 1, 4, 5120)
    return v_d, k_d


@torch.no_grad()
def verify_qwen35_recurrent_fp32(model: torch.nn.Module, device: torch.device) -> bool:
    """Runtime check that Qwen3.5-4B Gated DeltaNet executes internal state in FP32 (arXiv:2612.29580v1)."""
    import inspect
    import transformers.models.qwen3_5.modeling_qwen3_5 as qm

    fn = getattr(qm, "torch_chunk_gated_delta_rule", None)
    if fn is None:
        return False
    # Check module's own linear_attn forward triggers torch_chunk_gated_delta_rule
    called = {"count": 0, "dtypes": set()}
    orig_fn = qm.torch_chunk_gated_delta_rule

    def spy_fn(query, key, value, *args, **kwargs):
        called["count"] += 1
        called["dtypes"].add(str(value.dtype))
        return orig_fn(query, key, value, *args, **kwargs)

    src_ok = False
    try:
        src_ok = "to(torch.float32" in inspect.getsource(orig_fn)
    except Exception:
        src_ok = "to(torch.float32" in pathlib.Path(qm.__file__).read_text(encoding="utf-8")

    # Monkeypatch both module global and layer reference if present
    layers = get_decoder_layers(model)
    lin_attn = getattr(layers[0], "linear_attn", None)
    orig_mod_ref = getattr(lin_attn, "chunk_gated_delta_rule", None) if lin_attn is not None else None
    qm.torch_chunk_gated_delta_rule = spy_fn
    if orig_mod_ref is orig_fn:
        lin_attn.chunk_gated_delta_rule = spy_fn
    try:
        x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
        logits = model(input_ids=x, use_cache=False).logits
        finite = bool(torch.isfinite(logits).all().item())
    finally:
        qm.torch_chunk_gated_delta_rule = orig_fn
        if orig_mod_ref is orig_fn:
            lin_attn.chunk_gated_delta_rule = orig_mod_ref
    ok = bool(src_ok and finite)
    print(f"[fp32_guard] runtime_calls={called['count']} input_dtypes={sorted(called['dtypes'])} fp32_internal_cast={src_ok} logits_finite={finite}", flush=True)
    return ok


@torch.no_grad()
def compute_train_centering_stats(
    train_items: list[dict],
    table: EngramMmapTable,
    slot_wv: dict[int, torch.Tensor],
    device: torch.device,
    *,
    n_docs: int = 2000,
    seed: int = 42,
) -> dict[int, dict[str, torch.Tensor]]:
    """Compute exact (v_mean, v_post_mean) for natural and uniform-random hash distributions
    strictly from a proportional uniform random sample of the training split."""
    rng = random.Random(seed)
    sample = train_items if len(train_items) <= n_docs else rng.sample(train_items, n_docs)

    stats: dict[int, dict[str, torch.Tensor]] = {}
    for sl, wv in slot_wv.items():
        sum_t = torch.zeros(5120, dtype=torch.float64, device=device)
        sum_s = torch.zeros(5120, dtype=torch.float64, device=device)
        n_tok = 0
        # Two-pass streaming over docs to keep CPU RAM tiny even for 1,000 docs
        for it in sample:
            rt = it[f"r{sl}"]
            rs = np.random.default_rng(seed + sl * 100000 + n_tok).integers(0, table.num_rows, size=rt.shape, dtype=np.int32)
            et = torch.from_numpy(table.fetch_rows_batch(rt).reshape(rt.shape[0], -1)).to(device=device, dtype=torch.float16)
            es = torch.from_numpy(table.fetch_rows_batch(rs).reshape(rs.shape[0], -1)).to(device=device, dtype=torch.float16)
            sum_t += (et @ wv.T).double().sum(dim=0)
            sum_s += (es @ wv.T).double().sum(dim=0)
            n_tok += rt.shape[0]
        vm_t = (sum_t / max(1, n_tok)).float()
        vm_s = (sum_s / max(1, n_tok)).float()

        psum_t = torch.zeros(5120, dtype=torch.float64, device=device)
        psum_s = torch.zeros(5120, dtype=torch.float64, device=device)
        n_tok2 = 0
        for it in sample:
            rt = it[f"r{sl}"]
            rs = np.random.default_rng(seed + sl * 100000 + n_tok2).integers(0, table.num_rows, size=rt.shape, dtype=np.int32)
            et = torch.from_numpy(table.fetch_rows_batch(rt).reshape(rt.shape[0], -1)).to(device=device, dtype=torch.float16)
            es = torch.from_numpy(table.fetch_rows_batch(rs).reshape(rs.shape[0], -1)).to(device=device, dtype=torch.float16)
            vct = (et @ wv.T).float() - vm_t
            vct = vct * torch.rsqrt(vct.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            psum_t += vct.double().sum(dim=0)
            vcs = (es @ wv.T).float() - vm_s
            vcs = vcs * torch.rsqrt(vcs.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            psum_s += vcs.double().sum(dim=0)
            n_tok2 += rt.shape[0]
        vpm_t = (psum_t / max(1, n_tok2)).float()
        vpm_s = (psum_s / max(1, n_tok2)).float()
        stats[sl] = {
            "v_mean": vm_t.cpu(),
            "v_post_mean": vpm_t.cpu(),
            "v_mean_shuf": vm_s.cpu(),
            "v_post_mean_shuf": vpm_s.cpu(),
        }
        print(
            f"[center] slot={sl} docs={len(sample)} n_tok={n_tok} ||vm_t||={vm_t.norm().item():.3f} "
            f"||vm_s||={vm_s.norm().item():.3f} ||vpm_t||={vpm_t.norm().item():.4f} ||vpm_s||={vpm_s.norm().item():.4f}",
            flush=True,
        )
    return stats


def _qa_question_span(prefix_ids: np.ndarray) -> tuple[int, int]:
    """Return [q_start, q_end) spanning strictly user question content (excluding chat template)."""
    p_len = int(len(prefix_ids))
    q_start = 21 if p_len >= 31 else max(0, p_len // 3)
    q_end = max(q_start + 1, p_len - 9) if p_len >= 31 else max(q_start + 1, p_len)
    return q_start, min(q_end, p_len)


def _entity_only_perm_rows(it: dict, src: dict, sl: int, *, random_roll: bool) -> np.ndarray:
    """Replace ONLY user question & answer rows with donor rows from `src`, keeping ALL chat-template
    positions (0:q_start and q_end:len(prefix_ids)) BIT-IDENTICAL to `it` (eliminates format cheating)."""
    arr = it[f"r{sl}"].copy()
    qs, qe = _qa_question_span(it["prefix_ids"])
    oqs, oqe = _qa_question_span(src["prefix_ids"])
    o_q = src[f"r{sl}"][oqs:oqe]
    if o_q.shape[0] == 0:
        o_q = src[f"r{sl}"]
    if random_roll and o_q.shape[0] > 1:
        o_q = np.roll(o_q, random.randint(1, o_q.shape[0] - 1), axis=0)
    q_len = qe - qs
    if q_len > 0:
        reps = (q_len + o_q.shape[0] - 1) // o_q.shape[0]
        arr[qs:qe] = np.tile(o_q, (reps, 1))[:q_len]
    p_len = int(len(it["prefix_ids"]))
    a_len = arr.shape[0] - p_len
    if a_len > 0:
        reps_a = (a_len + o_q.shape[0] - 1) // o_q.shape[0]
        arr[p_len:] = np.tile(o_q, (reps_a, 1))[:a_len]
    return arr


def make_permuted_donor_list(items: list[dict], used_slots: tuple[int, ...]) -> list[dict[str, np.ndarray]]:
    n = len(items)
    shift = max(1, n // 2)
    out = []
    for i, it in enumerate(items):
        t_len = len(it["ids"])
        src = items[(i + shift) % n]
        pd = {}
        is_qa_pair = ("prefix_ids" in it) and ("prefix_ids" in src)
        for sl in used_slots:
            if is_qa_pair:
                pd[f"r{sl}"] = _entity_only_perm_rows(it, src, sl, random_roll=False)
            else:
                sr = src[f"r{sl}"]
                if sr.shape[0] > 1:
                    sr = np.roll(sr, max(1, sr.shape[0] // 2), axis=0)
                if sr.shape[0] >= t_len:
                    pd[f"r{sl}"] = sr[:t_len]
                else:
                    reps = (t_len + sr.shape[0] - 1) // sr.shape[0]
                    pd[f"r{sl}"] = np.tile(sr, (reps, 1))[:t_len]
        out.append(pd)
    return out


def make_same_domain_perm_rdict(
    batch_items: list[dict],
    pool: list[dict],
    by_domain: dict[str, list[dict]],
    max_t: int,
    used_slots: tuple[int, ...],
) -> dict[str, np.ndarray]:
    """Sample a random other document from the same domain for each item in batch_items."""
    bsz = len(batch_items)
    n_cols = batch_items[0][f"r{used_slots[0]}"].shape[1]
    out = {f"r{sl}": np.full((bsz, max_t, n_cols), -1, dtype=np.int64) for sl in used_slots}
    for b, it in enumerate(batch_items):
        dom = it.get("domain") or "all"
        bucket = by_domain.get(dom, pool)
        if len(bucket) <= 1:
            bucket = pool
        src = random.choice(bucket)
        if src is it and len(bucket) > 1:
            for _ in range(5):
                cand = random.choice(bucket)
                if cand is not it:
                    src = cand
                    break
        t_len = len(it["ids"])
        is_qa_pair = ("prefix_ids" in it) and ("prefix_ids" in src)
        for sl in used_slots:
            if is_qa_pair:
                out[f"r{sl}"][b, :t_len] = _entity_only_perm_rows(it, src, sl, random_roll=True)
            else:
                sr = src[f"r{sl}"]
                if sr.shape[0] > 1:
                    sr = np.roll(sr, random.randint(1, sr.shape[0] - 1), axis=0)
                if sr.shape[0] >= t_len:
                    out[f"r{sl}"][b, :t_len] = sr[:t_len]
                else:
                    reps = (t_len + sr.shape[0] - 1) // sr.shape[0]
                    out[f"r{sl}"][b, :t_len] = np.tile(sr, (reps, 1))[:t_len]
    return out


_FORK_TOK = None
_FORK_BRIDGE = None
_FORK_ARGS: tuple = ()


def _fork_hash_chunk(chunk: list[dict]) -> list[dict]:
    max_len, used_slots, min_len, qa, keep_tag = _FORK_ARGS
    return hash_doc_list(
        chunk, _FORK_TOK, _FORK_BRIDGE,
        max_len=max_len, used_slots=used_slots, min_len=min_len, qa=qa, keep_tag=keep_tag,
    )


def hash_doc_list_parallel(
    rows: list[dict],
    rec_tok,
    bridge: DS41CrossTokenizerBridge,
    *,
    max_len: int,
    used_slots: tuple[int, ...],
    min_len: int = 16,
    qa: bool = False,
    limit: int | None = None,
    keep_tag: str = "",
    n_workers: int = 16,
) -> list[dict]:
    import multiprocessing as mp
    src = rows[:limit] if limit is not None else rows
    if len(src) < 1000 or n_workers <= 1:
        return hash_doc_list(src, rec_tok, bridge, max_len=max_len, used_slots=used_slots, min_len=min_len, qa=qa, keep_tag=keep_tag)
    global _FORK_TOK, _FORK_BRIDGE, _FORK_ARGS
    _FORK_TOK = rec_tok
    _FORK_BRIDGE = bridge
    _FORK_ARGS = (max_len, used_slots, min_len, qa, keep_tag)
    chunk_sz = max(64, (len(src) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [src[i: i + chunk_sz] for i in range(0, len(src), chunk_sz)]
    ctx = mp.get_context("fork")
    out: list[dict] = []
    with ctx.Pool(processes=n_workers) as pool:
        for res in pool.imap(_fork_hash_chunk, chunks):
            out.extend(res)
    return out


def build_cache(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    cache_path = pathlib.Path(args.cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    used_slots = (0, 1)

    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
    meta = load_ds41_engram_meta(args.meta_json)
    bridge = DS41CrossTokenizerBridge(
        recipient_tokenizer=rec_tok, donor_tokenizer=don_tok,
        meta_json_path=args.meta_json, token_map_bin_path=args.token_map_bin, window_tokens=8,
    )
    table = EngramMmapTable(
        args.engram_file, data_offset=int(meta["engram_data_offset"]),
        num_rows=int(meta["engram_ne1"]), head_dim=int(meta["ple_head_dim"]),
    )

    print("[cache] Hashing prose_train, qa_train, anchor_train, anchor_eval (16 forked workers) ...", flush=True)
    prose_train = hash_doc_list_parallel(load_jsonl_any(pathlib.Path(args.prose_train_jsonl)), rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, min_len=32, n_workers=16)
    print(f"[cache]   prose_tr={len(prose_train)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    qa_train = hash_doc_list_parallel(load_jsonl_any(pathlib.Path(args.qa_train_jsonl)), rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, qa=True, n_workers=16)
    print(f"[cache]   qa_tr={len(qa_train)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    anchor_train = hash_doc_list_parallel(load_jsonl_any(pathlib.Path(args.anchor_train_jsonl)), rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, min_len=16, n_workers=16)
    anchor_eval = hash_doc_list_parallel(load_jsonl_any(pathlib.Path(args.anchor_eval_jsonl)), rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, min_len=16, n_workers=16)
    print(f"[cache]   anc_tr={len(anchor_train)} anc_ev={len(anchor_eval)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    sealed_dir = pathlib.Path(args.sealed_dir)
    sealed_prose: dict[str, list[dict]] = {}
    for name in SEALED_PROSE_NAMES:
        sealed_prose[name] = hash_doc_list_parallel(
            load_jsonl_any(sealed_dir / "sealed_prose" / f"{name}.jsonl.gz"),
            rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, min_len=16, keep_tag=name, n_workers=8,
        )
        print(f"[cache]   sealed_prose[{name}]={len(sealed_prose[name])} ({time.perf_counter()-t0:.1f}s)", flush=True)

    sealed_qa: dict[str, list[dict]] = {}
    for name in SEALED_QA_NAMES:
        fn = "simpleqa-full.jsonl" if name == "simpleqa-1000" else f"{name}.jsonl"
        lim = 1000 if name == "simpleqa-1000" else None
        sealed_qa[name] = hash_doc_list_parallel(
            load_jsonl_any(sealed_dir / "sealed_qa" / fn),
            rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, qa=True, limit=lim, keep_tag=name, n_workers=8,
        )
        print(f"[cache]   sealed_qa[{name}]={len(sealed_qa[name])} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Familiar vs Novel donor N-gram sets (strictly from training splits)
    print("[cache] Building Familiar-vs-Novel donor N-gram hash sets from training splits ...", flush=True)
    seen_r0: set[int] = set()
    seen_r1: set[int] = set()
    for pool in (prose_train, qa_train, anchor_train):
        for it in pool:
            seen_r0.update(row_matrix_hashes64(it["r0"]).tolist())
            seen_r1.update(row_matrix_hashes64(it["r1"]).tolist())
    novel_stats = {}
    for name, items in sealed_prose.items():
        n_tot = n_nov = 0
        for it in items:
            h0 = row_matrix_hashes64(it["r0"][:-1]).tolist()
            h1 = row_matrix_hashes64(it["r1"][:-1]).tolist()
            nm = np.array([(a not in seen_r0) and (b not in seen_r1) for a, b in zip(h0, h1)], dtype=bool)
            it["novel_mask"] = nm
            n_tot += len(nm)
            n_nov += int(nm.sum())
        novel_stats[name] = {"tokens": n_tot, "novel": n_nov, "novel_frac": round(n_nov / max(1, n_tot), 4)}
        print(f"[cache]   novel[{name}]: {novel_stats[name]}", flush=True)

    # Exact train-split centering stats (1,000 stratified prose_train docs)
    donor_dir = pathlib.Path(args.donor_dir)
    slot_wv = {
        0: torch.from_numpy(np.load(donor_dir / "l1_w_v_f16.npy")).to(device=device, dtype=torch.float16),
        1: torch.from_numpy(np.load(donor_dir / "l14_w_v_f16.npy")).to(device=device, dtype=torch.float16),
    }
    centering = compute_train_centering_stats(prose_train, table, slot_wv, device, n_docs=1000, seed=args.seed)
    del slot_wv
    torch.cuda.empty_cache()

    # Precompute quantized base_nll_u8 on prose_train & qa_train (batched for speed)
    print("[cache] Precomputing quantized base_nll_u8 on prose_train & qa_train ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device)
    model.eval()
    rec_tok_pad = rec_tok.pad_token_id if rec_tok.pad_token_id is not None else (rec_tok.eos_token_id or 0)

    @torch.no_grad()
    def fill_base_nll(pool: list[dict], label: str, bsz: int = 8) -> None:
        tb = time.perf_counter()
        for i in range(0, len(pool), bsz):
            chunk = pool[i: i + bsz]
            max_t = max(len(it["ids"]) for it in chunk)
            x = torch.full((len(chunk), max_t), rec_tok_pad, dtype=torch.long, device=device)
            m = torch.zeros((len(chunk), max_t), dtype=torch.bool, device=device)
            for bi, it in enumerate(chunk):
                t = len(it["ids"])
                x[bi, :t] = torch.from_numpy(it["ids"].astype(np.int64))
                m[bi, :t] = True
            logits = model(input_ids=x, attention_mask=m, use_cache=False).logits.float()
            nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(len(chunk), max_t - 1).cpu().numpy()
            for bi, it in enumerate(chunk):
                t = len(it["ids"])
                ls = int(it["loss_start"])
                sl = nll[bi, ls: t - 1]
                it["base_nll_u8"] = np.clip(np.round(sl * 20.0), 0, 255).astype(np.uint8)
            if (i + bsz) % 4000 == 0 or i + bsz >= len(pool):
                print(f"[cache]   base_nll[{label}] {min(i+bsz, len(pool))}/{len(pool)} ({time.perf_counter()-tb:.1f}s)", flush=True)

    fill_base_nll(prose_train, "prose_train", bsz=8)
    fill_base_nll(qa_train, "qa_train", bsz=8)

    payload = {
        "max_len": args.max_len,
        "prose_train": prose_train,
        "qa_train": qa_train,
        "anchor_train": anchor_train,
        "anchor_eval": anchor_eval,
        "sealed_prose": sealed_prose,
        "sealed_qa": sealed_qa,
        "centering": centering,
        "novel_stats": novel_stats,
        "train_unique_r0": len(seen_r0),
        "train_unique_r1": len(seen_r1),
    }
    torch.save(payload, cache_path)
    meta_out = cache_path.with_suffix(".summary.json")
    meta_out.write_text(json.dumps({
        "cache_path": str(cache_path),
        "prose_train": len(prose_train),
        "qa_train": len(qa_train),
        "anchor_train": len(anchor_train),
        "anchor_eval": len(anchor_eval),
        "novel_stats": novel_stats,
        "train_unique_r0": len(seen_r0),
        "train_unique_r1": len(seen_r1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }, indent=2), encoding="utf-8")
    print(f"[cache] DONE in {time.perf_counter()-t0:.1f}s -> {cache_path}", flush=True)
    table.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/ces/nemosand/models/Qwen3.5-4B")
    ap.add_argument("--donor-tok-id", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--donor-dir", default="/home/ces/nemosand/data/ds41_donor_weights")
    ap.add_argument("--engram-file", default="/home/ces/nemosand/data/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file")
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--token-map-bin", required=True)
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--recompute-centering", action="store_true")
    ap.add_argument("--refresh-qa-cache", action="store_true")
    ap.add_argument("--cache-path", default="/home/ces/nemosand/data/df1_09/phase_b_cache.pt")
    ap.add_argument("--prose-train-jsonl", default="/home/ces/nemosand/data/df1_09/phase_b_mix/prose_train.jsonl")
    ap.add_argument("--qa-train-jsonl", default="/home/ces/nemosand/data/df1_09/phase_b_mix/qa_train.jsonl")
    ap.add_argument("--qa-val-jsonl", default="/home/ces/nemosand/data/df1_09/phase_b_mix/qa_val_v2.jsonl")
    ap.add_argument("--anchor-train-jsonl", default="/home/ces/nemosand/data/df1_09/phase_b_mix/anchor_train.jsonl")
    ap.add_argument("--anchor-eval-jsonl", default="/home/ces/nemosand/data/df1_09/phase_b_mix/anchor_eval.jsonl")
    ap.add_argument("--sealed-dir", default="/home/ces/nemosand/data/df_v1")
    ap.add_argument("--base-qa-dir", default="/home/ces/nemosand/NemoSand/results/phase_a_headroom")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--arm", choices=["donor_mh_ctx", "donor_ctx", "donor_xattn", "ffn_only"], default="donor_mh_ctx")
    ap.add_argument("--match-xattn", action="store_true")
    ap.add_argument("--xattn-heads", type=int, default=8)
    ap.add_argument("--xattn-dk", type=int, default=64)
    ap.add_argument("--xattn-dv", type=int, default=128)
    ap.add_argument("--init-null-logit", type=float, default=1.0)
    ap.add_argument("--init-self-bias", type=float, default=0.0)
    ap.add_argument("--hook-layers", default="2,10")
    ap.add_argument("--hook-slots", default="0,1")
    ap.add_argument("--out-scales", default="")
    ap.add_argument("--rank", type=int, default=1024)
    ap.add_argument("--k-rank", type=int, default=128)
    ap.add_argument("--no-w-ctx", action="store_true")
    ap.add_argument("--lambda-mean-ortho", type=float, default=5.0)
    ap.add_argument("--lambda-sham-kl", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--tau-final", type=float, default=0.0)
    ap.add_argument("--init-bias", type=float, default=0.0)
    ap.add_argument("--surprisal-beta", type=float, default=1.0)
    ap.add_argument("--qa-frac", type=float, default=0.0)
    ap.add_argument("--resume-readers-from", default="")
    ap.add_argument("--resume-lora-from", default="")
    ap.add_argument("--freeze-readers", action="store_true")
    ap.add_argument("--use-lora", action="store_true")
    ap.add_argument("--lora-start-layer", type=int, default=11)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--anchor-batch", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--lr-reader", type=float, default=3e-4)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lambda-kl", type=float, default=20.0)
    ap.add_argument("--lambda-sp", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--skip-sealed-eval", action="store_true")
    ap.add_argument("--skip-qa-eval", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.build_cache:
        build_cache(args)
        return

    if args.recompute_centering:
        t0 = time.perf_counter()
        cache_path = pathlib.Path(args.cache_path)
        device = torch.device("cuda:0")
        print(f"[recenter] Loading cache {cache_path} ...", flush=True)
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        meta = load_ds41_engram_meta(args.meta_json)
        table = EngramMmapTable(
            args.engram_file, data_offset=int(meta["engram_data_offset"]),
            num_rows=int(meta["engram_ne1"]), head_dim=int(meta["ple_head_dim"]),
        )
        donor_dir = pathlib.Path(args.donor_dir)
        slot_wv = {
            0: torch.from_numpy(np.load(donor_dir / "l1_w_v_f16.npy")).to(device=device, dtype=torch.float16),
            1: torch.from_numpy(np.load(donor_dir / "l14_w_v_f16.npy")).to(device=device, dtype=torch.float16),
        }
        cache["centering"] = compute_train_centering_stats(
            cache["prose_train"], table, slot_wv, device, n_docs=2000, seed=args.seed
        )
        torch.save(cache, cache_path)
        table.close()
        print(f"[recenter] DONE in {time.perf_counter() - t0:.1f}s -> {cache_path}", flush=True)
        return

    if args.refresh_qa_cache:
        t0 = time.perf_counter()
        cache_path = pathlib.Path(args.cache_path)
        device = torch.device("cuda:0")
        used_slots = (0, 1)
        print(f"[refresh_qa] Loading cache {cache_path} ...", flush=True)
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
        meta = load_ds41_engram_meta(args.meta_json)
        bridge = DS41CrossTokenizerBridge(
            recipient_tokenizer=rec_tok, donor_tokenizer=don_tok,
            meta_json_path=args.meta_json, token_map_bin_path=args.token_map_bin, window_tokens=8,
        )
        qa_tr_rows = load_jsonl_any(pathlib.Path(args.qa_train_jsonl))
        qa_va_rows = load_jsonl_any(pathlib.Path(args.qa_val_jsonl)) if pathlib.Path(args.qa_val_jsonl).exists() else []
        print(f"[refresh_qa] Hashing qa_train={len(qa_tr_rows)} qa_val={len(qa_va_rows)} (with EOS={rec_tok.eos_token!r}) ...", flush=True)
        qa_train = hash_doc_list_parallel(qa_tr_rows, rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, qa=True, n_workers=16)
        qa_val = hash_doc_list_parallel(qa_va_rows, rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, qa=True, n_workers=8) if qa_va_rows else []
        eos_id = rec_tok.eos_token_id
        short_tr = [it for it in qa_train if len(it["ids"]) < args.max_len]
        eos_ok = sum(1 for it in short_tr if int(it["ids"][-1]) == eos_id)
        assert eos_ok == len(short_tr), f"EOS assertion failed: {eos_ok}/{len(short_tr)} short QA items end with eos_id={eos_id}"
        print(f"[refresh_qa] EOS verified on {eos_ok}/{len(short_tr)} short qa_train items", flush=True)

        print("[refresh_qa] Precomputing base_nll_u8 on qa_train ...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device).eval()
        rec_tok_pad = rec_tok.pad_token_id if rec_tok.pad_token_id is not None else (eos_id or 0)
        with torch.no_grad():
            for i in range(0, len(qa_train), 8):
                chunk = qa_train[i: i + 8]
                max_t = max(len(it["ids"]) for it in chunk)
                x = torch.full((len(chunk), max_t), rec_tok_pad, dtype=torch.long, device=device)
                m = torch.zeros((len(chunk), max_t), dtype=torch.bool, device=device)
                for bi, it in enumerate(chunk):
                    t = len(it["ids"])
                    x[bi, :t] = torch.from_numpy(it["ids"].astype(np.int64))
                    m[bi, :t] = True
                logits = model(input_ids=x, attention_mask=m, use_cache=False).logits.float()
                nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(len(chunk), max_t - 1).cpu().numpy()
                for bi, it in enumerate(chunk):
                    t = len(it["ids"])
                    ls = int(it["loss_start"])
                    it["base_nll_u8"] = np.clip(np.round(nll[bi, ls: t - 1] * 20.0), 0, 255).astype(np.uint8)
                if (i + 8) % 4000 == 0 or i + 8 >= len(qa_train):
                    print(f"[refresh_qa]   base_nll {min(i+8, len(qa_train))}/{len(qa_train)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        cache["qa_train"] = qa_train
        cache["qa_val"] = qa_val
        torch.save(cache, cache_path)
        print(f"[refresh_qa] DONE in {time.perf_counter()-t0:.1f}s -> {cache_path} (qa_train={len(qa_train)}, qa_val={len(qa_val)})", flush=True)
        return

    assert args.out_dir, "--out-dir is required"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = out_dir.name
    device = torch.device("cuda:0")

    hook_layers = parse_int_tuple(args.hook_layers)
    hook_slots = parse_int_tuple(args.hook_slots)
    assert len(hook_layers) == len(hook_slots)
    slot_for_layer = dict(zip(hook_layers, hook_slots))
    used_slots = tuple(sorted(set(hook_slots)))
    out_scales = parse_scales_override(args.out_scales)
    is_ffn = args.arm == "ffn_only"
    is_mh = args.arm == "donor_mh_ctx"
    is_xattn = args.arm == "donor_xattn"
    is_perm_arm = is_mh or is_xattn

    print(f"[{tag}] Loading cache {args.cache_path} ...", flush=True)
    cache = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    prose_train = cache["prose_train"]
    qa_train = cache["qa_train"]
    qa_val = cache.get("qa_val", [])
    anchor_train = cache["anchor_train"]
    anchor_eval = cache["anchor_eval"]
    sealed_prose = cache["sealed_prose"]
    sealed_qa = cache["sealed_qa"]
    centering = cache["centering"]

    meta = load_ds41_engram_meta(args.meta_json)
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    pad_id = rec_tok.pad_token_id if rec_tok.pad_token_id is not None else (rec_tok.eos_token_id or 0)
    eos_id = rec_tok.eos_token_id
    nl_ids = set(rec_tok.encode("\n", add_special_tokens=False))
    don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
    bridge = DS41CrossTokenizerBridge(
        recipient_tokenizer=rec_tok, donor_tokenizer=don_tok,
        meta_json_path=args.meta_json, token_map_bin_path=args.token_map_bin, window_tokens=8,
    )
    table = EngramMmapTable(
        args.engram_file, data_offset=int(meta["engram_data_offset"]),
        num_rows=int(meta["engram_ne1"]), head_dim=int(meta["ple_head_dim"]),
    )

    donor_dir = pathlib.Path(args.donor_dir)
    slot_mats: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}
    slot_w_align: dict[int, torch.Tensor] = {}
    if not is_ffn:
        wa_ckpt = torch.load(donor_dir / "W_align_lex.pt", map_location="cpu", weights_only=False)
        slot_dtag = {0: "l1", 1: "l14"}
        for sl in used_slots:
            dtag = slot_dtag[sl]
            wv = torch.from_numpy(np.load(donor_dir / f"{dtag}_w_v_f16.npy")).to(device=device, dtype=torch.float16)
            wk = torch.from_numpy(np.load(donor_dir / f"{dtag}_w_k_f16.npy")).reshape(20480, 6144).to(device=device, dtype=torch.float16)
            qkw = torch.from_numpy(np.load(donor_dir / f"{dtag}_qk_weight_f32.npy")).to(device=device, dtype=torch.float32)
            slot_mats[sl] = (wv, wk, qkw)
        for li in hook_layers:
            if li <= 4:
                slot_w_align[li] = wa_ckpt["W_align_embed"].float()
            elif li >= 24:
                slot_w_align[li] = wa_ckpt["W_align_head"].float()
            else:
                slot_w_align[li] = wa_ckpt["W_align_lex"].float()

    print(f"[{tag}] Loading frozen FP16 Qwen3.5-4B ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    fp32_verified = verify_qwen35_recurrent_fp32(model, device)

    layers = get_decoder_layers(model)
    d_model = get_hidden_size(model)
    readers = torch.nn.ModuleDict()
    reader_map: dict[int, torch.nn.Module] = {}
    for li in hook_layers:
        sl = slot_for_layer[li]
        os_val = out_scales.get(li, 0.25)
        if is_ffn:
            if args.match_xattn:
                ref = CausalEngramCrossAttnReader(
                    d_model=d_model,
                    d_donor=5120,
                    hc_mult=4,
                    n_heads=args.xattn_heads,
                    d_k=args.xattn_dk,
                    d_v=args.xattn_dv,
                    init_null_logit=args.init_null_logit,
                    init_self_bias=args.init_self_bias,
                )
            else:
                ref_cls = MultiHeadContextDonorReader if args.hook_layers else ContextModulatedDonorReader
                ref_kwargs = {"d_model": d_model, "d_donor": 5120, "hc_mult": 4, "rank": args.rank, "k_rank": args.k_rank}
                if ref_cls is MultiHeadContextDonorReader:
                    ref_kwargs["use_ctx_mod"] = not args.no_w_ctx
                ref = ref_cls(**ref_kwargs)
            target_p = sum(p.numel() for p in ref.parameters())
            del ref
            mod = FFNOnlyControl(d_model=d_model, target_params=target_p, out_scale=os_val).to(device=device, dtype=torch.float32)
        elif is_xattn:
            sc = centering[sl]
            mod = CausalEngramCrossAttnReader(
                d_model=d_model,
                d_donor=5120,
                hc_mult=4,
                n_heads=args.xattn_heads,
                d_k=args.xattn_dk,
                d_v=args.xattn_dv,
                init_null_logit=args.init_null_logit,
                init_self_bias=args.init_self_bias,
                v_mean=sc["v_mean"],
                v_post_mean=sc["v_post_mean"],
                v_mean_shuf=sc["v_mean_shuf"],
                v_post_mean_shuf=sc["v_post_mean_shuf"],
                w_align_lex=slot_w_align[li],
                out_scale=os_val,
            ).to(device=device, dtype=torch.float32)
        elif is_mh:
            sc = centering[sl]
            mod = MultiHeadContextDonorReader(
                d_model=d_model, d_donor=5120, hc_mult=4, rank=args.rank, k_rank=args.k_rank,
                tau=args.tau_final, init_bias=args.init_bias,
                v_mean=sc["v_mean"], v_post_mean=sc["v_post_mean"],
                v_mean_shuf=sc["v_mean_shuf"], v_post_mean_shuf=sc["v_post_mean_shuf"],
                w_align_lex=slot_w_align[li], out_scale=os_val,
                use_ctx_mod=(not args.no_w_ctx),
            ).to(device=device, dtype=torch.float32)
        else:
            sc = centering[sl]
            mod = ContextModulatedDonorReader(
                d_model=d_model, d_donor=5120, hc_mult=4, rank=args.rank, k_rank=args.k_rank,
                tau=args.tau_final, init_bias=args.init_bias,
                v_mean=sc["v_mean"], w_align_lex=slot_w_align[li], out_scale=os_val,
            ).to(device=device, dtype=torch.float32)
        readers[str(li)] = mod
        reader_map[li] = mod

    if args.resume_readers_from:
        r_ckpt = torch.load(args.resume_readers_from, map_location="cpu", weights_only=False)
        readers.load_state_dict(r_ckpt["readers"], strict=True)
        print(f"[{tag}] Warm-started readers from {args.resume_readers_from}", flush=True)
    if args.freeze_readers:
        for p in readers.parameters():
            p.requires_grad_(False)

    lora_wrappers = torch.nn.ModuleList()
    if args.use_lora:
        lora_wrappers = attach_matched_lora(
            layers, start_layer=args.lora_start_layer,
            target_proj_names=("q_proj", "k_proj", "v_proj", "o_proj"),
            rank=args.lora_rank, alpha=args.lora_alpha,
        )
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if args.resume_lora_from:
            l_ckpt = torch.load(args.resume_lora_from, map_location="cpu", weights_only=False)
            lora_wrappers.load_state_dict(l_ckpt["lora"], strict=True)
            print(f"[{tag}] Loaded LoRA weights from {args.resume_lora_from}", flush=True)

    n_reader_p = sum(p.numel() for p in readers.parameters())
    n_reader_tr = sum(p.numel() for p in readers.parameters() if p.requires_grad)
    n_lora_tr = sum(p.numel() for p in lora_wrappers.parameters() if p.requires_grad)
    print(f"[{tag}] hooks={slot_for_layer} reader_params={n_reader_p:,} (trainable={n_reader_tr:,}) lora_trainable={n_lora_tr:,}", flush=True)

    ctx: dict = {
        "v_true": {}, "v_shuf": {}, "k_true": {}, "k_shuf": {},
        "mode": "true", "tau": 0.0, "hard_deadzone": True, "gates": [], "mean_orthos": [],
        "mask": None, "active_layers": None, "kv_caches": None,
    }
    handles = []
    for li, mod in reader_map.items():
        sl = slot_for_layer[li]
        def mk_hook(layer_idx: int, slot_idx: int, rmod: torch.nn.Module):
            def hook(_m, _inp, out):
                if ctx["active_layers"] is not None and layer_idx not in ctx["active_layers"]:
                    return out
                is_t = isinstance(out, tuple)
                h = out[0] if is_t else out
                kv_c = ctx["kv_caches"].get(layer_idx) if (is_xattn and ctx.get("kv_caches") is not None) else None
                want_mo = (
                    is_perm_arm
                    and args.lambda_mean_ortho > 0.0
                    and torch.is_grad_enabled()
                    and ctx["mode"] == "true"
                )
                extra_kw = {"kv_cache": kv_c} if is_xattn else {}
                if want_mo:
                    h_new, g, mo = rmod(
                        h,
                        ctx["v_true"].get(slot_idx),
                        k_true=ctx["k_true"].get(slot_idx),
                        v_shuf=ctx["v_shuf"].get(slot_idx),
                        k_shuf=ctx["k_shuf"].get(slot_idx),
                        mode=ctx["mode"],
                        tau=ctx["tau"],
                        hard_deadzone=ctx["hard_deadzone"],
                        return_gate=True,
                        token_mask=ctx.get("mask"),
                        return_mean_ortho=True,
                        **extra_kw,
                    )
                    ctx["mean_orthos"].append(mo)
                else:
                    h_new, g = rmod(
                        h,
                        ctx["v_true"].get(slot_idx),
                        k_true=ctx["k_true"].get(slot_idx),
                        v_shuf=ctx["v_shuf"].get(slot_idx),
                        k_shuf=ctx["k_shuf"].get(slot_idx),
                        mode=ctx["mode"],
                        tau=ctx["tau"],
                        hard_deadzone=ctx["hard_deadzone"],
                        return_gate=True,
                        **extra_kw,
                    )
                ctx["gates"].append(g)
                return (h_new,) + out[1:] if is_t else h_new
            return hook
        handles.append(layers[li].register_forward_hook(mk_hook(li, sl, mod)))

    def fill_ctx(
        rdict: dict[str, np.ndarray],
        *,
        mode: str,
        tau: float,
        shuf_dict: dict[str, np.ndarray] | None = None,
        mask: torch.Tensor | None = None,
    ):
        if is_ffn or mode == "disabled":
            ctx.update({
                "v_true": {}, "v_shuf": {}, "k_true": {}, "k_shuf": {},
                "mode": mode, "tau": tau, "hard_deadzone": True,
                "gates": [], "mean_orthos": [], "mask": mask,
            })
            return
        vt, vs, kt, ks = {}, {}, {}, {}
        for sl in used_slots:
            wv, wk, qkw = slot_mats[sl]
            v, k = project_donor_rows(table, rdict[f"r{sl}"], wv, wk, qkw, device)
            vt[sl] = v
            if k is not None:
                kt[sl] = k
            if shuf_dict is not None:
                vs_, ks_ = project_donor_rows(table, shuf_dict[f"r{sl}"], wv, wk, qkw, device)
                vs[sl] = vs_
                if ks_ is not None:
                    ks[sl] = ks_
        ctx.update({
            "v_true": vt, "v_shuf": vs, "k_true": kt, "k_shuf": ks,
            "mode": mode, "tau": tau, "hard_deadzone": True,
            "gates": [], "mean_orthos": [], "mask": mask,
        })

    def set_ctx_step_slice(full_vt, full_kt, full_vs, full_ks, mode: str, tau: float, start: int, end: int):
        if is_ffn or mode == "disabled":
            ctx.update({"v_true": {}, "v_shuf": {}, "k_true": {}, "k_shuf": {}, "mode": mode, "tau": tau, "hard_deadzone": True, "gates": []})
            return
        vt = {sl: t[:, start:end] for sl, t in full_vt.items()}
        kt = {sl: t[:, start:end] for sl, t in full_kt.items()}
        vs = {sl: t[:, start:end] for sl, t in full_vs.items()}
        ks = {sl: t[:, start:end] for sl, t in full_ks.items()}
        ctx.update({"v_true": vt, "v_shuf": vs, "k_true": kt, "k_shuf": ks, "mode": mode, "tau": tau, "hard_deadzone": True, "gates": []})

    @torch.no_grad()
    def eval_anchor_by_stratum(subset: list[dict]) -> dict:
        kl_sum: dict[str, float] = defaultdict(float)
        tok_sum: dict[str, int] = defaultdict(int)
        g_sum: dict[str, float] = defaultdict(float)
        g_cnt: dict[str, int] = defaultdict(int)
        for it in subset:
            st = it["stratum"] or "other"
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            set_lora_enabled(lora_wrappers, False)
            fill_ctx({}, mode="disabled", tau=args.tau_final)
            blp = F.log_softmax(model(input_ids=x, use_cache=False).logits.float(), dim=-1)
            set_lora_enabled(lora_wrappers, True)
            rd = {f"r{sl}": it[f"r{sl}"][None] for sl in used_slots}
            fill_ctx(rd, mode="true", tau=args.tau_final)
            glp = F.log_softmax(model(input_ids=x, use_cache=False).logits.float(), dim=-1)
            kl_sum[st] += float((blp.exp() * (blp - glp)).sum(dim=-1).sum().item())
            tok_sum[st] += int(x.size(1))
            for g in ctx["gates"]:
                g_sum[st] += float(g.sum().item())
                g_cnt[st] += int(g.numel())
        by_s = {}
        tot_kl = sum(kl_sum.values())
        tot_tok = sum(tok_sum.values())
        for st in sorted(tok_sum.keys()):
            by_s[st] = {"kl": round(kl_sum[st] / max(1, tok_sum[st]), 6), "mean_g": round(g_sum[st] / max(1, g_cnt[st]), 4)}
        return {"overall_kl": round(tot_kl / max(1, tot_tok), 6), "by_stratum": by_s}

    @torch.no_grad()
    def eval_prose_domain(items: list[dict], *, active_layers: tuple[int, ...] | None = None, base_nlls: list[np.ndarray] | None = None) -> tuple[dict, list[np.ndarray]]:
        perm = make_permuted_donor_list(items, used_slots)
        pmode = "perm_sham" if is_perm_arm else "dose_matched_sham"
        prev_al = ctx["active_layers"]
        ctx["active_layers"] = active_layers
        if base_nlls is None:
            base_nlls = []
            set_lora_enabled(lora_wrappers, False)
            fill_ctx({}, mode="disabled", tau=args.tau_final)
            for it in items:
                x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
                bl = model(input_ids=x, use_cache=False).logits.float()
                bn = F.cross_entropy(bl[:, :-1].reshape(-1, bl.size(-1)), x[:, 1:].reshape(-1), reduction="none").cpu().numpy()
                base_nlls.append(bn)
            set_lora_enabled(lora_wrappers, True)

        slices = ("all", "hi_surprisal", "familiar", "novel")
        b_sum = {s: 0.0 for s in slices}
        t_sum = {s: 0.0 for s in slices}
        p_sum = {s: 0.0 for s in slices}
        c_sum = {s: 0 for s in slices}
        doc_diffs = []
        for i, (it, bn) in enumerate(zip(items, base_nlls)):
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            rd = {f"r{sl}": it[f"r{sl}"][None] for sl in used_slots}
            fill_ctx(rd, mode="true", tau=args.tau_final)
            tl = model(input_ids=x, use_cache=False).logits.float()
            tn = F.cross_entropy(tl[:, :-1].reshape(-1, tl.size(-1)), x[:, 1:].reshape(-1), reduction="none").cpu().numpy()
            if not is_ffn:
                pd = {f"r{sl}": perm[i][f"r{sl}"][None] for sl in used_slots}
                fill_ctx(rd, mode=pmode, tau=args.tau_final, shuf_dict=pd)
                pl = model(input_ids=x, use_cache=False).logits.float()
                pn = F.cross_entropy(pl[:, :-1].reshape(-1, pl.size(-1)), x[:, 1:].reshape(-1), reduction="none").cpu().numpy()
                doc_diffs.append(float((tn - pn).mean()))
            else:
                pn = None
            nm = it.get("novel_mask")
            masks = {
                "all": np.ones(len(bn), dtype=bool),
                "hi_surprisal": bn > 4.0,
                "familiar": (~nm) if nm is not None else np.zeros(len(bn), dtype=bool),
                "novel": nm if nm is not None else np.zeros(len(bn), dtype=bool),
            }
            for s in slices:
                mk = masks[s]
                if mk.any():
                    b_sum[s] += float(bn[mk].sum())
                    t_sum[s] += float(tn[mk].sum())
                    if pn is not None:
                        p_sum[s] += float(pn[mk].sum())
                    c_sum[s] += int(mk.sum())
        ctx["active_layers"] = prev_al
        res: dict = {"n_docs": len(items)}
        for s in slices:
            n = c_sum[s]
            if n == 0:
                continue
            nb, nt = b_sum[s] / n, t_sum[s] / n
            entry = {"tokens": n, "base": round(nb, 5), "true": round(nt, 5), "t_minus_b": round(nt - nb, 5)}
            if not is_ffn:
                np_ = p_sum[s] / n
                entry["perm"] = round(np_, 5)
                entry["p_minus_b"] = round(np_ - nb, 5)
                entry["t_minus_p"] = round(nt - np_, 5)
            res[s] = entry
        if doc_diffs:
            md = sum(doc_diffs) / len(doc_diffs)
            sd = math.sqrt(sum((d - md) ** 2 for d in doc_diffs) / max(1, len(doc_diffs) - 1))
            se = sd / math.sqrt(len(doc_diffs))
            res["paired_doc"] = {
                "mean_dNLL": round(md, 6),
                "se": round(se, 6),
                "t_stat": round(md / max(1e-12, se), 3),
                "true_wins": sum(1 for d in doc_diffs if d < 0),
                "perm_wins": sum(1 for d in doc_diffs if d > 0),
            }
        return res, base_nlls

    @torch.no_grad()
    def decode_qa_one_nocache(item: dict, perm_item: dict | None, mode: str, max_new: int = 16) -> tuple[list[int], str]:
        ids = item["prefix_ids"].astype(np.int64).tolist()
        p_len = len(ids)
        for _ in range(max_new):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            if not is_ffn:
                rd = {f"r{sl}": bridge.hash_sequence(ids, slot=sl, shuffled=False)[None, :, :] for sl in used_slots}
                sd = None
                if perm_item is not None and mode in ("perm_sham", "dose_matched_sham"):
                    sd = {}
                    for sl in used_slots:
                        sr = perm_item[f"r{sl}"]
                        t_l = len(ids)
                        arr = sr[:t_l] if sr.shape[0] >= t_l else np.tile(sr, ((t_l + sr.shape[0] - 1) // sr.shape[0], 1))[:t_l]
                        sd[f"r{sl}"] = arr[None, :, :]
                fill_ctx(rd, mode=mode, tau=args.tau_final, shuf_dict=sd)
            else:
                fill_ctx({}, mode=mode, tau=args.tau_final)
            logits = model(input_ids=x, use_cache=False).logits
            nxt = int(logits[0, -1].argmax().item())
            if eos_id is not None and nxt == eos_id:
                break
            ids.append(nxt)
            if nxt in nl_ids:
                break
        gids = ids[p_len:]
        return gids, rec_tok.decode(gids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def decode_qa_one_cache(item: dict, perm_item: dict | None, mode: str, max_new: int = 16) -> tuple[list[int], str]:
        ids = item["prefix_ids"].astype(np.int64).tolist()
        p_len = len(ids)
        gids: list[int] = []
        past = None
        ctx["kv_caches"] = {li: {} for li in hook_layers} if is_xattn else None
        try:
            for step in range(max_new):
                if step == 0:
                    x = torch.tensor([ids], dtype=torch.long, device=device)
                    if not is_ffn:
                        rd = {f"r{sl}": bridge.hash_sequence(ids, slot=sl, shuffled=False)[None, :, :] for sl in used_slots}
                        sd = None
                        if perm_item is not None and mode in ("perm_sham", "dose_matched_sham"):
                            sd = {}
                            for sl in used_slots:
                                sr = perm_item[f"r{sl}"]
                                arr = sr[:p_len] if sr.shape[0] >= p_len else np.tile(sr, ((p_len + sr.shape[0] - 1) // sr.shape[0], 1))[:p_len]
                                sd[f"r{sl}"] = arr[None, :, :]
                        fill_ctx(rd, mode=mode, tau=args.tau_final, shuf_dict=sd)
                    else:
                        fill_ctx({}, mode=mode, tau=args.tau_final)
                else:
                    x = torch.tensor([[ids[-1]]], dtype=torch.long, device=device)
                    if not is_ffn:
                        rd = {f"r{sl}": bridge.hash_sequence(ids, slot=sl, shuffled=False)[-1:][None, :, :] for sl in used_slots}
                        sd = None
                        if perm_item is not None and mode in ("perm_sham", "dose_matched_sham"):
                            sd = {}
                            for sl in used_slots:
                                sr = perm_item[f"r{sl}"]
                                idx = (len(ids) - 1) % sr.shape[0]
                                sd[f"r{sl}"] = sr[idx: idx + 1][None, :, :]
                        fill_ctx(rd, mode=mode, tau=args.tau_final, shuf_dict=sd)
                    else:
                        fill_ctx({}, mode=mode, tau=args.tau_final)
                out = model(input_ids=x, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = int(out.logits[0, -1].argmax().item())
                if eos_id is not None and nxt == eos_id:
                    break
                ids.append(nxt)
                gids.append(nxt)
                if nxt in nl_ids:
                    break
        finally:
            ctx["kv_caches"] = None
        return gids, rec_tok.decode(gids, skip_special_tokens=True).strip()

    def run_qa_benchmark(qname: str, items: list[dict], mode: str, use_kv_cache: bool) -> tuple[dict, list[dict]]:
        perm = make_permuted_donor_list(items, used_slots)
        tq = time.perf_counter()
        recs = []
        correct = 0
        strict_correct = 0
        dec_ok: dict[int, int] = defaultdict(int)
        dec_n: dict[int, int] = defaultdict(int)
        for i, it in enumerate(items):
            if use_kv_cache:
                _gids, pred = decode_qa_one_cache(it, perm[i], mode, max_new=16)
            else:
                _gids, pred = decode_qa_one_nocache(it, perm[i], mode, max_new=16)
            ok = answer_matches(pred, it["answers"])
            sok = answer_matches_strict(pred, it["answers"])
            correct += int(ok)
            strict_correct += int(sok)
            rec = {"id": it["id"], "question": it["question"], "gold": it["answers"][:3], "pred": pred, "correct": ok, "strict_correct": sok}
            if "popularity_decile" in it:
                d = int(it["popularity_decile"])
                dec_ok[d] += int(ok)
                dec_n[d] += 1
                rec["popularity_decile"] = d
            recs.append(rec)
        entry: dict = {
            "n": len(items),
            "correct": correct,
            "acc": round(correct / max(1, len(items)), 4),
            "strict_correct": strict_correct,
            "strict_acc": round(strict_correct / max(1, len(items)), 4),
            "elapsed_s": round(time.perf_counter() - tq, 1),
        }
        if dec_n:
            entry["by_popularity_decile"] = {str(d): {"n": dec_n[d], "correct": dec_ok[d], "acc": round(dec_ok[d] / max(1, dec_n[d]), 4)} for d in sorted(dec_n)}
            d38_c = sum(dec_ok[d] for d in range(3, 9))
            d38_n = sum(dec_n[d] for d in range(3, 9))
            entry["deciles_3_to_8"] = {"n": d38_n, "correct": d38_c, "acc": round(d38_c / max(1, d38_n), 4)}
        (out_dir / f"{qname}_gen_{mode}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
        return entry, recs

    # Build fast val slice
    by_s = defaultdict(list)
    for r in anchor_eval:
        by_s[r.get("stratum", "other")].append(r)
    anc_val_sub = [r for s in sorted(by_s) for r in by_s[s][:20]]

    t_start = time.perf_counter()
    if not args.eval_only:
        param_groups = []
        r_decay_params = []
        r_nodecay_params = []
        for name, p in readers.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(("alpha", "gate_bias", "w_g", "null_logit", "s_k", "self_bias")):
                r_nodecay_params.append(p)
            else:
                r_decay_params.append(p)
        r_tr_params = r_decay_params + r_nodecay_params
        if r_decay_params:
            param_groups.append({"params": r_decay_params, "lr": args.lr_reader, "weight_decay": args.weight_decay})
        if r_nodecay_params:
            param_groups.append({"params": r_nodecay_params, "lr": args.lr_reader, "weight_decay": 0.0})
        if args.use_lora:
            l_tr_params = [p for p in lora_wrappers.parameters() if p.requires_grad]
            param_groups.append({"params": l_tr_params, "lr": args.lr_lora, "weight_decay": 0.01})
        opt = torch.optim.AdamW(param_groups)

        warmup_steps = min(150, max(1, args.steps // 10))
        p_ord = list(range(len(prose_train)))
        q_ord = list(range(len(qa_train)))
        a_ord = list(range(len(anchor_train)))
        prose_by_dom: dict[str, list[dict]] = defaultdict(list)
        for it in prose_train:
            prose_by_dom[it.get("domain") or "all"].append(it)
        qa_by_dom: dict[str, list[dict]] = defaultdict(list)
        for it in qa_train:
            qa_by_dom[it.get("domain") or "all"].append(it)
        random.shuffle(p_ord)
        random.shuffle(q_ord)
        random.shuffle(a_ord)
        pp = qp = ap_ = 0

        def take(pool, ord_l, ptr, k):
            ch = []
            for _ in range(k):
                if ptr >= len(ord_l):
                    random.shuffle(ord_l)
                    ptr = 0
                ch.append(pool[ord_l[ptr]])
                ptr += 1
            return ch, ptr

        log_path = out_dir / "train_log.jsonl"
        nan_skips = 0
        consec_nan = 0
        with log_path.open("w", encoding="utf-8") as log_fh:
            for step in range(1, args.steps + 1):
                frac = step / max(1, args.steps)
                scale = (step / warmup_steps) if step <= warmup_steps else 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, args.steps - warmup_steps)))
                gi = 0
                if r_decay_params:
                    opt.param_groups[gi]["lr"] = args.lr_reader * scale
                    gi += 1
                if r_nodecay_params:
                    opt.param_groups[gi]["lr"] = args.lr_reader * scale
                    gi += 1
                if args.use_lora:
                    opt.param_groups[gi]["lr"] = args.lr_lora * scale
                tau_now = min(args.tau_final, args.tau_final * (frac / 0.6)) if (not is_ffn and args.tau_final > 0.0) else 0.0

                opt.zero_grad(set_to_none=True)
                ce_acc = 0.0
                g_acc = 0.0
                mo_acc = 0.0
                sham_kl_val = 0.0
                for ga_idx in range(args.grad_accum):
                    use_qa = bool(qa_train and random.random() < args.qa_frac)
                    if use_qa:
                        batch_items, qp = take(qa_train, q_ord, qp, args.micro_batch)
                        active_pool, active_by_dom = qa_train, qa_by_dom
                    else:
                        batch_items, pp = take(prose_train, p_ord, pp, args.micro_batch)
                        active_pool, active_by_dom = prose_train, prose_by_dom
                    xb, mb, lmb, bnll, rd = pad_batch_items(batch_items, pad_id, used_slots)
                    xb, mb, lmb = xb.to(device), mb.to(device), lmb.to(device)
                    targets = xb[:, 1:]
                    if args.surprisal_beta > 0.0 and bnll is not None:
                        bnll = bnll.to(device)
                        w_t = 1.0 + args.surprisal_beta * torch.clamp((bnll - 2.0) / 4.0, 0.0, 2.0)
                        w_m = w_t * lmb.float()
                        w_norm = w_m / w_m.sum().clamp(min=1e-6) * lmb.float().sum().clamp(min=1.0)
                    else:
                        w_norm = lmb.float()

                    do_sham_kl = (ga_idx == 0) and (not is_ffn) and (args.lambda_sham_kl > 0.0)
                    if do_sham_kl:
                        rd_perm = make_same_domain_perm_rdict(batch_items, active_pool, active_by_dom, int(xb.size(1)), used_slots)
                        with torch.no_grad():
                            set_lora_enabled(lora_wrappers, False)
                            fill_ctx({}, mode="disabled", tau=tau_now)
                            blp_s = F.log_softmax(model(input_ids=xb, attention_mask=mb, use_cache=False).logits.float(), dim=-1)
                            bp_s = blp_s.exp()
                            set_lora_enabled(lora_wrappers, True)

                    fill_ctx(rd, mode="true", tau=tau_now, mask=mb)
                    logits = model(input_ids=xb, attention_mask=mb, use_cache=False).logits.float()
                    per_tok = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").view(targets.shape)
                    loss_ce = (per_tok * w_norm).sum() / lmb.float().sum().clamp(min=1.0)
                    mean_g = torch.stack([g.mean() for g in ctx["gates"]]).mean() if ctx["gates"] else torch.tensor(0.0, device=device)
                    sp_loss = (args.lambda_sp * mean_g) if (not is_ffn and args.lambda_sp > 0.0) else torch.tensor(0.0, device=device)
                    if ctx["mean_orthos"]:
                        mo_val = torch.stack(ctx["mean_orthos"]).mean()
                        mo_loss = args.lambda_mean_ortho * mo_val
                    else:
                        mo_val = torch.tensor(0.0, device=device)
                        mo_loss = torch.tensor(0.0, device=device)
                    ((loss_ce + sp_loss + mo_loss) / args.grad_accum).backward()
                    ce_acc += float(loss_ce.item()) / args.grad_accum
                    g_acc += float(mean_g.item()) / args.grad_accum
                    mo_acc += float(mo_val.item()) / args.grad_accum

                    if do_sham_kl:
                        pmode = "perm_sham" if is_perm_arm else "dose_matched_sham"
                        fill_ctx(rd, mode=pmode, tau=tau_now, shuf_dict=rd_perm, mask=mb)
                        glp_s = F.log_softmax(model(input_ids=xb, attention_mask=mb, use_cache=False).logits.float(), dim=-1)
                        # Focus sham_kl strictly on shifted supervised tokens lmb (answer+EOS on QA, all tokens on prose)
                        lm_f = lmb.float()
                        loss_sham_kl = ((bp_s[:, :-1] * (blp_s[:, :-1] - glp_s[:, :-1])).sum(dim=-1) * lm_f).sum() / lm_f.sum().clamp(min=1.0)
                        (args.lambda_sham_kl * loss_sham_kl).backward()
                        sham_kl_val = float(loss_sham_kl.item())
                        del blp_s, bp_s, glp_s, loss_sham_kl

                anc_items, ap_ = take(anchor_train, a_ord, ap_, args.anchor_batch)
                xa, ma, _lma, _ba, rda = pad_batch_items(anc_items, pad_id, used_slots)
                xa, ma = xa.to(device), ma.to(device)
                with torch.no_grad():
                    set_lora_enabled(lora_wrappers, False)
                    fill_ctx({}, mode="disabled", tau=tau_now)
                    blp = F.log_softmax(model(input_ids=xa, attention_mask=ma, use_cache=False).logits.float(), dim=-1)
                    bp = blp.exp()
                    set_lora_enabled(lora_wrappers, True)
                fill_ctx(rda, mode="true", tau=tau_now, mask=ma)
                glp = F.log_softmax(model(input_ids=xa, attention_mask=ma, use_cache=False).logits.float(), dim=-1)
                loss_kl = ((bp * (blp - glp)).sum(dim=-1) * ma.float()).sum() / ma.float().sum().clamp(min=1.0)
                (args.lambda_kl * loss_kl).backward()

                all_params = list(r_tr_params) + ([p for p in lora_wrappers.parameters() if p.requires_grad] if args.use_lora else [])
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
                step_finite = (
                    math.isfinite(ce_acc)
                    and math.isfinite(float(loss_kl.item()))
                    and math.isfinite(sham_kl_val)
                    and math.isfinite(grad_norm)
                    and all(bool(torch.isfinite(p.grad).all().item()) for p in all_params if p.grad is not None)
                )
                if not step_finite:
                    opt.zero_grad(set_to_none=True)
                    nan_skips += 1
                    consec_nan += 1
                    print(
                        f"[WARN][{tag}] step={step} non-finite grad/loss skipped "
                        f"(nan_skips={nan_skips}, consec={consec_nan}, ce={ce_acc}, kl={float(loss_kl.item())}, "
                        f"sham_kl={sham_kl_val}, gn={grad_norm})",
                        flush=True,
                    )
                    assert nan_skips <= 10 and consec_nan <= 3, (
                        f"Too many non-finite steps at step {step}: nan_skips={nan_skips}, consec={consec_nan}"
                    )
                    continue
                consec_nan = 0
                opt.step()

                if step == 1 or step % 200 == 0 or step == args.steps or (args.eval_every > 0 and step % args.eval_every == 0):
                    rec = {
                        "step": step,
                        "ce": round(ce_acc, 5),
                        "kl": round(float(loss_kl.item()), 6),
                        "sham_kl": round(sham_kl_val, 6),
                        "mean_g": round(g_acc, 4),
                        "mean_ortho": round(mo_acc, 6),
                        "grad_norm": round(grad_norm, 4),
                        "finite": bool(math.isfinite(ce_acc) and math.isfinite(float(loss_kl.item())) and math.isfinite(grad_norm)),
                        "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                        "elapsed_s": round(time.perf_counter() - t_start, 1),
                    }
                    assert rec["finite"], f"Non-finite at step {step}: {rec}"
                    if args.eval_every > 0 and step % args.eval_every == 0 and (step < args.steps or args.skip_sealed_eval):
                        val_en, _ = eval_prose_domain(sealed_prose["enwiki_clean_1k"][:50])
                        val_zh, _ = eval_prose_domain(sealed_prose["zhwiki_clean_500"][:50])
                        val_anc = eval_anchor_by_stratum(anc_val_sub)
                        rec["val_en"] = val_en["all"]
                        rec["val_en_novel"] = val_en.get("novel")
                        rec["val_zh"] = val_zh["all"]
                        rec["val_zh_novel"] = val_zh.get("novel")
                        rec["val_anc_kl"] = val_anc["overall_kl"]
                        rec["val_anc_g"] = {k: v["mean_g"] for k, v in val_anc["by_stratum"].items()}
                        if qa_val and args.qa_frac > 0.0:
                            # High-SNR exact answer-token NLL over ALL qa_val items (300)
                            with torch.no_grad():
                                qv_perm = make_permuted_donor_list(qa_val, used_slots)
                                pmode_qv = "perm_sham" if is_perm_arm else "dose_matched_sham"
                                b_sum = t_sum = p_sum = 0.0
                                bf_sum = tf_sum = pf_sum = 0.0
                                n_ans_tok = 0
                                n_first = 0
                                for qi, qit in enumerate(qa_val):
                                    x_q = torch.from_numpy(qit["ids"].astype(np.int64)).unsqueeze(0).to(device)
                                    ls_q = int(qit.get("loss_start", 0))
                                    tgt_q = x_q[:, ls_q + 1:]
                                    if tgt_q.numel() == 0:
                                        continue
                                    set_lora_enabled(lora_wrappers, False)
                                    fill_ctx({}, mode="disabled", tau=args.tau_final)
                                    bl_q = model(input_ids=x_q, use_cache=False).logits[:, ls_q:-1].float()
                                    bn_vec = F.cross_entropy(bl_q.reshape(-1, bl_q.size(-1)), tgt_q.reshape(-1), reduction="none")
                                    b_sum += float(bn_vec.sum().item())
                                    bf_sum += float(bn_vec[0].item())
                                    set_lora_enabled(lora_wrappers, True)
                                    rd_q = {f"r{sl}": qit[f"r{sl}"][None] for sl in used_slots}
                                    fill_ctx(rd_q, mode="true", tau=args.tau_final)
                                    tl_q = model(input_ids=x_q, use_cache=False).logits[:, ls_q:-1].float()
                                    tn_vec = F.cross_entropy(tl_q.reshape(-1, tl_q.size(-1)), tgt_q.reshape(-1), reduction="none")
                                    t_sum += float(tn_vec.sum().item())
                                    tf_sum += float(tn_vec[0].item())
                                    if not is_ffn:
                                        pd_q = {f"r{sl}": qv_perm[qi][f"r{sl}"][None] for sl in used_slots}
                                        fill_ctx(rd_q, mode=pmode_qv, tau=args.tau_final, shuf_dict=pd_q)
                                        pl_q = model(input_ids=x_q, use_cache=False).logits[:, ls_q:-1].float()
                                        pn_vec = F.cross_entropy(pl_q.reshape(-1, pl_q.size(-1)), tgt_q.reshape(-1), reduction="none")
                                        p_sum += float(pn_vec.sum().item())
                                        pf_sum += float(pn_vec[0].item())
                                    n_ans_tok += int(tgt_q.numel())
                                    n_first += 1
                                nb_q = b_sum / max(1, n_ans_tok)
                                nt_q = t_sum / max(1, n_ans_tok)
                                qn_rec = {
                                    "tokens": n_ans_tok,
                                    "n_first": n_first,
                                    "base": round(nb_q, 5),
                                    "true": round(nt_q, 5),
                                    "t_minus_b": round(nt_q - nb_q, 5),
                                    "first_base": round(bf_sum / max(1, n_first), 5),
                                    "first_true": round(tf_sum / max(1, n_first), 5),
                                }
                                if not is_ffn:
                                    np_q = p_sum / max(1, n_ans_tok)
                                    nfp_q = pf_sum / max(1, n_first)
                                    qn_rec["perm"] = round(np_q, 5)
                                    qn_rec["p_minus_b"] = round(np_q - nb_q, 5)
                                    qn_rec["t_minus_p"] = round(nt_q - np_q, 5)
                                    qn_rec["first_perm"] = round(nfp_q, 5)
                                    qn_rec["first_t_minus_p"] = round((tf_sum / max(1, n_first)) - nfp_q, 5)
                                rec["val_qa_nll"] = qn_rec

                            qsub = qa_val[:100]
                            qperm = make_permuted_donor_list(qsub, used_slots)
                            vq: dict = {}
                            qmodes = ["true"] if is_ffn else ["true", ("perm_sham" if is_perm_arm else "dose_matched_sham")]
                            for qm in qmodes:
                                qc = qs = ql = 0
                                for qi, qit in enumerate(qsub):
                                    _gids, pred = decode_qa_one_cache(qit, qperm[qi], qm, max_new=16)
                                    qc += int(answer_matches(pred, qit["answers"]))
                                    qs += int(answer_matches_strict(pred, qit["answers"]))
                                    ql += len(pred)
                                pfx = "true" if qm == "true" else "perm"
                                vq[f"{pfx}_acc"] = round(qc / max(1, len(qsub)), 4)
                                vq[f"{pfx}_strict"] = round(qs / max(1, len(qsub)), 4)
                                vq[f"{pfx}_avg_len"] = round(ql / max(1, len(qsub)), 1)
                            rec["val_qa"] = vq
                        ckpt_mid = {
                            "arm": args.arm, "tag": tag, "step": step, "hooks": slot_for_layer,
                            "use_ctx_mod": (not args.no_w_ctx), "readers": readers.state_dict(),
                        }
                        if is_xattn or args.match_xattn:
                            ckpt_mid["xattn_cfg"] = {
                                "n_heads": args.xattn_heads,
                                "d_k": args.xattn_dk,
                                "d_v": args.xattn_dv,
                                "init_null_logit": args.init_null_logit,
                                "init_self_bias": args.init_self_bias,
                            }
                        if args.use_lora:
                            ckpt_mid["lora"] = lora_wrappers.state_dict()
                            ckpt_mid["lora_start_layer"] = args.lora_start_layer
                            ckpt_mid["lora_rank"] = args.lora_rank
                        torch.save(ckpt_mid, out_dir / f"checkpoint_step{step}.pt")
                    log_fh.write(json.dumps(rec) + "\n")
                    log_fh.flush()
                    print(f"[{tag}] step={step}/{args.steps} {json.dumps(rec)}", flush=True)

        ckpt = {
            "arm": args.arm, "tag": tag, "step": args.steps, "hooks": slot_for_layer,
            "use_ctx_mod": (not args.no_w_ctx), "readers": readers.state_dict(),
        }
        if is_xattn or args.match_xattn:
            ckpt["xattn_cfg"] = {
                "n_heads": args.xattn_heads,
                "d_k": args.xattn_dk,
                "d_v": args.xattn_dv,
                "init_null_logit": args.init_null_logit,
            }
        if args.use_lora:
            ckpt["lora"] = lora_wrappers.state_dict()
            ckpt["lora_start_layer"] = args.lora_start_layer
            ckpt["lora_rank"] = args.lora_rank
        torch.save(ckpt, out_dir / "checkpoint.pt")
        if args.use_lora:
            model.gradient_checkpointing_disable()

    summary: dict = {
        "tag": tag,
        "arm": args.arm,
        "hook_layers": list(hook_layers),
        "hook_slots": list(hook_slots),
        "steps": args.steps,
        "qa_frac": args.qa_frac,
        "surprisal_beta": args.surprisal_beta,
        "lr_reader": args.lr_reader,
        "lr_lora": args.lr_lora if args.use_lora else None,
        "reader_params": n_reader_p,
        "reader_trainable": n_reader_tr,
        "lora_trainable": n_lora_tr,
        "qwen35_recurrent_fp32_verified": fp32_verified,
        "nan_skips": nan_skips if not args.eval_only else 0,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }

    if not args.skip_sealed_eval:
        print(f"[{tag}] Running full 4-domain sealed prose eval (Familiar vs Novel) ...", flush=True)
        prose_res = {}
        cached_base: dict[str, list[np.ndarray]] = {}
        for pname in SEALED_PROSE_NAMES:
            prose_res[pname], cached_base[pname] = eval_prose_domain(sealed_prose[pname])
            print(f"[{tag}] prose[{pname}]: {json.dumps(prose_res[pname])}", flush=True)
        summary["sealed_prose"] = prose_res

        print(f"[{tag}] Running full 800-row 4-stratum anchor KL & gate eval ...", flush=True)
        anc_res = eval_anchor_by_stratum(anchor_eval)
        summary["anchor_eval"] = anc_res
        print(f"[{tag}] anchor_eval: {json.dumps(anc_res)}", flush=True)

        if not is_ffn and len(hook_layers) >= 2:
            print(f"[{tag}] Running slot ablation (EN-100 & ZH-100) ...", flush=True)
            abl: dict = {}
            combos = [(f"L{li}_only", (li,)) for li in hook_layers]
            if len(hook_layers) == 3:
                combos.append((f"L{hook_layers[0]}_L{hook_layers[1]}", (hook_layers[0], hook_layers[1])))
            combos.append((f"all_{len(hook_layers)}", hook_layers))
            for dname in ("enwiki_clean_1k", "zhwiki_clean_500"):
                abl[dname] = {}
                sub = sealed_prose[dname][:100]
                sb = cached_base[dname][:100]
                for cname, al in combos:
                    r_ab, _ = eval_prose_domain(sub, active_layers=al, base_nlls=sb)
                    abl[dname][cname] = {
                        "all_t_minus_p": r_ab["all"].get("t_minus_p"),
                        "all_t_minus_b": r_ab["all"].get("t_minus_b"),
                        "novel_t_minus_p": r_ab.get("novel", {}).get("t_minus_p"),
                    }
            summary["slot_ablation"] = abl
            print(f"[{tag}] slot_ablation: {json.dumps(abl)}", flush=True)

        if not args.skip_qa_eval:
            # Active-hook 20-item KV-cache parity check
            pop_items = sealed_qa["popqa-1000"]
            pop_perm = make_permuted_donor_list(pop_items, used_slots)
            n_match = 0
            for i in range(20):
                g_nc, _ = decode_qa_one_nocache(pop_items[i], pop_perm[i], "true", max_new=16)
                g_c, _ = decode_qa_one_cache(pop_items[i], pop_perm[i], "true", max_new=16)
                if g_nc == g_c:
                    n_match += 1
            use_kv = (n_match >= 19)
            summary["qa_kv_parity"] = {"n_items": 20, "exact_tok_match": n_match, "use_kv_cache": use_kv}
            print(f"[{tag}] Active-hook KV-cache parity: {summary['qa_kv_parity']}", flush=True)

            base_qa_dir = pathlib.Path(args.base_qa_dir)
            modes = ["true"] if is_ffn else ["true", ("perm_sham" if is_perm_arm else "dose_matched_sham")]
            qa_summary: dict = {}
            for qname in SEALED_QA_NAMES:
                qitems = sealed_qa[qname]
                base_pred_path = base_qa_dir / f"{qname}_base_preds.jsonl"
                base_recs = load_jsonl_any(base_pred_path) if base_pred_path.exists() else None
                q_entry: dict = {}
                recs_by_m: dict[str, list[dict]] = {}
                for m in modes:
                    e, recs = run_qa_benchmark(qname, qitems, m, use_kv)
                    recs_by_m[m] = recs
                    if base_recs is not None:
                        ans_by_id = {str(it.get("id", it.get("question"))): it["answers"] for it in qitems}
                        rescored_base = [
                            {
                                "id": r.get("id"),
                                "question": r.get("question"),
                                "correct": answer_matches(
                                    r.get("pred", ""),
                                    ans_by_id.get(str(r.get("id", r.get("question"))), r.get("gold", [])),
                                ),
                                "strict_correct": answer_matches_strict(
                                    r.get("pred", ""),
                                    ans_by_id.get(str(r.get("id", r.get("question"))), r.get("gold", [])),
                                ),
                            }
                            for r in base_recs
                        ]
                        e["vs_base"] = mcnemar_stats(recs, rescored_base, key="correct")
                        e["vs_base_strict"] = mcnemar_stats(recs, rescored_base, key="strict_correct")
                        e["base_rescored_acc"] = round(sum(int(x["correct"]) for x in rescored_base) / max(1, len(rescored_base)), 4)
                        e["base_rescored_strict_acc"] = round(sum(int(x["strict_correct"]) for x in rescored_base) / max(1, len(rescored_base)), 4)
                    q_entry[m] = e
                    print(f"[{tag}] QA[{qname}/{m}]: acc={e['acc']:.4f} strict={e['strict_acc']:.4f} ({e['correct']}/{e['n']}) vs_base={e.get('vs_base')} ({e['elapsed_s']}s)", flush=True)
                if len(modes) == 2:
                    q_entry["true_vs_perm"] = mcnemar_stats(recs_by_m[modes[0]], recs_by_m[modes[1]], key="correct")
                    q_entry["true_vs_perm_strict"] = mcnemar_stats(recs_by_m[modes[0]], recs_by_m[modes[1]], key="strict_correct")
                    print(f"[{tag}] QA[{qname}] TRUE vs {modes[1]}: wb={q_entry['true_vs_perm']} strict={q_entry['true_vs_perm_strict']}", flush=True)
                qa_summary[qname] = q_entry
            summary["sealed_qa"] = qa_summary

    summary["total_elapsed_s"] = round(time.perf_counter() - t_start, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{tag}] ALL DONE in {summary['total_elapsed_s']:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    table.close()


if __name__ == "__main__":
    main()
