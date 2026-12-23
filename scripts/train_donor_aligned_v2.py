"""Phase A Step 4b: Track 2 v2 Donor-Aligned Engram Trainer (Multi-Head, Dual-Tap, Leak-Free Perm-SHAM).

Clean successor to train_donor_aligned_graft.py (original left untouched).

Upgrades over v1:
  - Supports MultiHeadContextDonorReader (4-stream HC gating + exact post-RMS zero-mean centering).
  - Supports arbitrary hook layers & slots (e.g. Dual-Tap --hook-layers 2,10,22 --hook-slots 0,1,1,
    reusing DeepSeek Layer-14 projections at L22 with zero extra Engram RAM I/O).
  - Computes exact (v_mean, v_post_mean) for natural training tokens AND (v_mean_shuf, v_post_mean_shuf)
    for uniform random hash rows STRICTLY from the training split.
  - Cross-document permutation DOSE_MATCHED_SHAM (``perm_sham``): pairs true gates g(h_i, k_true_i)
    and context modulators q(h_i) with real donor vectors from doc (i + N//2) % N (identical marginal
    distribution, mean, covariance -> zero style shortcut leak!).
  - Surprisal-weighted CE loss (--surprisal-beta > 0, matched identically across Engram & FFNOnly).
  - Format-symmetric multi-stratum anchor KL & gate telemetry (code, math, prose, chat).
  - Optional prose + chat Q->A mixture training (--qa-train-jsonl, --qa-frac) honoring loss_start.
  - Optional frozen-reader Stage-2 upper self_attn LoRA (--freeze-readers --use-lora --lora-start-layer 11).
  - Strictly Volta-safe (FP16 frozen backbone + FP16 donor W_V/W_K + FP32 readers/LoRA/norms/gates/loss).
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
    ContextModulatedDonorReader,
    FFNOnlyControl,
    MultiHeadContextDonorReader,
    attach_matched_lora,
    set_lora_enabled,
)

QA_SYSTEM_PROMPT = "Answer with only the short entity or name, no extra words."
DEFAULT_OUT_SCALES = {2: 0.0651, 10: 0.1792, 11: 0.182, 22: 0.4657, 30: 1.069}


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


def answer_matches(pred: str, gold_aliases: list[str]) -> bool:
    p = normalize_answer(pred)
    if not p:
        return False
    for g in gold_aliases:
        gn = normalize_answer(g)
        if not gn:
            continue
        if p == gn or gn in p or (len(p) >= 3 and p in gn):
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


def pad_batch_items(items: list[dict], pad_id: int, used_slots: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, np.ndarray]]:
    max_t = max(len(it["ids"]) for it in items)
    bsz = len(items)
    x = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    loss_mask = torch.zeros((bsz, max_t - 1), dtype=torch.bool)
    n_cols = items[0][f"r{used_slots[0]}"].shape[1]
    rdict = {f"r{sl}": np.full((bsz, max_t, n_cols), -1, dtype=np.int64) for sl in used_slots}
    for b, it in enumerate(items):
        t = len(it["ids"])
        x[b, :t] = torch.from_numpy(it["ids"].astype(np.int64))
        mask[b, :t] = True
        ls = int(it.get("loss_start", 0))
        if t - 1 > ls:
            loss_mask[b, ls: t - 1] = True
        for sl in used_slots:
            rdict[f"r{sl}"][b, :t] = it[f"r{sl}"]
    return x, mask, loss_mask, rdict


def hash_doc_list(
    rows: list[dict],
    rec_tok,
    bridge: DS41CrossTokenizerBridge,
    *,
    max_len: int,
    used_slots: tuple[int, ...],
    need_shuf: bool = False,
    min_len: int = 16,
    qa: bool = False,
    limit: int | None = None,
) -> list[dict]:
    items = []
    src = rows[:limit] if limit is not None else rows
    for i, row in enumerate(src):
        if qa:
            prefix = format_qa_prefix(rec_tok, row["question"])
            p_ids = rec_tok.encode(prefix, add_special_tokens=False)
            ans = row["answers"][0] if row.get("answers") else ""
            full_ids = rec_tok.encode(prefix + ans, add_special_tokens=False)[:max_len]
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
        }
        for sl in used_slots:
            item[f"r{sl}"] = bridge.hash_sequence(ids, slot=sl, shuffled=False).astype(np.int32)
            if need_shuf:
                item[f"r{sl}_s"] = bridge.hash_sequence(ids, slot=sl, shuffled=True, shuffle_seed=142).astype(np.int32)
        if qa:
            item["id"] = row.get("id", f"qa_{i}")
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
def compute_train_centering_stats(
    train_items: list[dict],
    table: EngramMmapTable,
    slot_wv: dict[int, torch.Tensor],
    device: torch.device,
    *,
    n_docs: int = 200,
    seed: int = 42,
) -> dict[int, dict[str, torch.Tensor]]:
    """Compute exact (v_mean, v_post_mean) for natural and uniform-random hash distributions
    strictly from the training split."""
    rng = random.Random(seed)
    sample = train_items if len(train_items) <= n_docs else rng.sample(train_items, n_docs)
    stats: dict[int, dict[str, torch.Tensor]] = {}
    for sl, wv in slot_wv.items():
        # Pass 1: raw v_mean and v_mean_shuf
        sum_t = torch.zeros(5120, dtype=torch.float64, device=device)
        sum_s = torch.zeros(5120, dtype=torch.float64, device=device)
        n_tok = 0
        shuf_rids_list: list[np.ndarray] = []
        v_t_cache: list[torch.Tensor] = []
        v_s_cache: list[torch.Tensor] = []
        for it in sample:
            rt = it[f"r{sl}"]
            # Deterministic uniform random row IDs matching real hash range
            rs = np.random.default_rng(seed + sl * 100000 + n_tok).integers(0, table.num_rows, size=rt.shape, dtype=np.int32)
            shuf_rids_list.append(rs)
            et = torch.from_numpy(table.fetch_rows_batch(rt).reshape(rt.shape[0], -1)).to(device=device, dtype=torch.float16)
            es = torch.from_numpy(table.fetch_rows_batch(rs).reshape(rs.shape[0], -1)).to(device=device, dtype=torch.float16)
            vt = (et @ wv.T).float()
            vs = (es @ wv.T).float()
            sum_t += vt.double().sum(dim=0)
            sum_s += vs.double().sum(dim=0)
            n_tok += rt.shape[0]
            v_t_cache.append(vt.cpu())
            v_s_cache.append(vs.cpu())
        vm_t = (sum_t / max(1, n_tok)).float()
        vm_s = (sum_s / max(1, n_tok)).float()

        # Pass 2: exact post-RMS mean (eliminates bimodal/Zipf residual mean-shift leak!)
        psum_t = torch.zeros(5120, dtype=torch.float64, device=device)
        psum_s = torch.zeros(5120, dtype=torch.float64, device=device)
        for vt_cpu, vs_cpu in zip(v_t_cache, v_s_cache):
            vct = vt_cpu.to(device) - vm_t
            vct = vct * torch.rsqrt(vct.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            psum_t += vct.double().sum(dim=0)
            vcs = vs_cpu.to(device) - vm_s
            vcs = vcs * torch.rsqrt(vcs.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            psum_s += vcs.double().sum(dim=0)
        vpm_t = (psum_t / max(1, n_tok)).float()
        vpm_s = (psum_s / max(1, n_tok)).float()
        stats[sl] = {
            "v_mean": vm_t.cpu(),
            "v_post_mean": vpm_t.cpu(),
            "v_mean_shuf": vm_s.cpu(),
            "v_post_mean_shuf": vpm_s.cpu(),
        }
        print(
            f"[center] slot={sl} n_tok={n_tok} ||vm_t||={vm_t.norm().item():.3f} ||vm_s||={vm_s.norm().item():.3f} "
            f"||vpm_t||={vpm_t.norm().item():.4f} ||vpm_s||={vpm_s.norm().item():.4f}",
            flush=True,
        )
    return stats


def make_permuted_donor_list(items: list[dict], used_slots: tuple[int, ...]) -> list[dict[str, np.ndarray]]:
    """Pair each eval doc i with real donor rows from doc (i + N//2) % N (truncated/tiled to length L_i)."""
    n = len(items)
    shift = max(1, n // 2)
    out = []
    for i, it in enumerate(items):
        t_len = len(it["ids"])
        src = items[(i + shift) % n]
        pd = {}
        for sl in used_slots:
            sr = src[f"r{sl}"]
            if sr.shape[0] >= t_len:
                pd[f"r{sl}"] = sr[:t_len]
            else:
                reps = (t_len + sr.shape[0] - 1) // sr.shape[0]
                pd[f"r{sl}"] = np.tile(sr, (reps, 1))[:t_len]
        out.append(pd)
    return out


def mcnemar_counts(a_recs: list[dict], b_recs: list[dict]) -> dict:
    a_wins = b_wins = both = neither = 0
    for a, b in zip(a_recs, b_recs):
        ca, cb = bool(a["correct"]), bool(b["correct"])
        if ca and cb:
            both += 1
        elif ca and not cb:
            a_wins += 1
        elif cb and not ca:
            b_wins += 1
        else:
            neither += 1
    return {"a_wins": a_wins, "b_wins": b_wins, "both": both, "neither": neither}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/ces/nemosand/models/Qwen3.5-4B")
    ap.add_argument("--donor-tok-id", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--donor-dir", default="/home/ces/nemosand/data/ds41_donor_weights")
    ap.add_argument("--engram-file", default="/home/ces/nemosand/data/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file")
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--token-map-bin", required=True)
    ap.add_argument("--prose-train-jsonl", required=True)
    ap.add_argument("--qa-train-jsonl", default="")
    ap.add_argument("--qa-frac", type=float, default=0.0)
    ap.add_argument("--anchor-train-jsonl", required=True)
    ap.add_argument("--anchor-eval-jsonl", required=True)
    ap.add_argument("--sealed-dir", default="/home/ces/nemosand/data/df_v1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arm", choices=["donor_mh_ctx", "donor_ctx", "ffn_only"], default="donor_mh_ctx")
    ap.add_argument("--hook-layers", default="2,10,22")
    ap.add_argument("--hook-slots", default="0,1,1")
    ap.add_argument("--out-scales", default="")
    ap.add_argument("--rank", type=int, default=1024)
    ap.add_argument("--k-rank", type=int, default=128)
    ap.add_argument("--tau-final", type=float, default=0.0)
    ap.add_argument("--init-bias", type=float, default=0.0)
    ap.add_argument("--surprisal-beta", type=float, default=0.0)
    ap.add_argument("--resume-readers-from", default="")
    ap.add_argument("--freeze-readers", action="store_true")
    ap.add_argument("--use-lora", action="store_true")
    ap.add_argument("--lora-start-layer", type=int, default=11)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--anchor-batch", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--eval-docs", type=int, default=20)
    ap.add_argument("--lr-reader", type=float, default=3e-4)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lambda-kl", type=float, default=20.0)
    ap.add_argument("--lambda-sp", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--skip-sealed-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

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
    assert len(hook_layers) == len(hook_slots), "hook-layers and hook-slots must have equal length"
    slot_for_layer = dict(zip(hook_layers, hook_slots))
    used_slots = tuple(sorted(set(hook_slots)))
    out_scales = parse_scales_override(args.out_scales)
    is_ffn = args.arm == "ffn_only"
    is_mh = args.arm == "donor_mh_ctx"

    meta = load_ds41_engram_meta(args.meta_json)
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    pad_id = rec_tok.pad_token_id if rec_tok.pad_token_id is not None else (rec_tok.eos_token_id or 0)
    don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
    bridge = DS41CrossTokenizerBridge(
        recipient_tokenizer=rec_tok, donor_tokenizer=don_tok,
        meta_json_path=args.meta_json, token_map_bin_path=args.token_map_bin, window_tokens=8,
    )
    table = EngramMmapTable(
        args.engram_file, data_offset=int(meta["engram_data_offset"]),
        num_rows=int(meta["engram_ne1"]), head_dim=int(meta["ple_head_dim"]),
    )

    print(f"[{tag}] Hashing train/anchor/eval data (used_slots={used_slots}) ...", flush=True)
    prose_raw = load_jsonl_any(pathlib.Path(args.prose_train_jsonl))
    lim = args.train_limit if args.train_limit > 0 else None
    prose_train = hash_doc_list(prose_raw, rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, min_len=32, limit=lim)
    qa_train: list[dict] = []
    if args.qa_train_jsonl and args.qa_frac > 0.0:
        qa_raw = load_jsonl_any(pathlib.Path(args.qa_train_jsonl))
        qa_train = hash_doc_list(qa_raw, rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, qa=True, limit=lim)
    anchor_train_raw = load_jsonl_any(pathlib.Path(args.anchor_train_jsonl))
    anc_lim = min(len(anchor_train_raw), max(400, args.train_limit)) if args.train_limit > 0 else None
    anchor_train = hash_doc_list(anchor_train_raw, rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, min_len=16, limit=anc_lim)
    anchor_eval_raw = load_jsonl_any(pathlib.Path(args.anchor_eval_jsonl))
    if args.skip_sealed_eval:
        # Keep balanced slice across all 4 strata for fast smoke check
        by_s = defaultdict(list)
        for r in anchor_eval_raw:
            by_s[r.get("stratum", "other")].append(r)
        anchor_eval_raw = [r for s in sorted(by_s) for r in by_s[s][:10]]
    anchor_eval = hash_doc_list(anchor_eval_raw, rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, min_len=16)

    sealed_dir = pathlib.Path(args.sealed_dir)
    enwiki_eval_raw = load_jsonl_any(sealed_dir / "sealed_prose" / "enwiki_clean_1k.jsonl.gz")[: args.eval_docs]
    enwiki_eval = hash_doc_list(enwiki_eval_raw, rec_tok, bridge, max_len=args.max_len, used_slots=used_slots, need_shuf=True, min_len=32)
    enwiki_perm = make_permuted_donor_list(enwiki_eval, used_slots)
    print(f"[{tag}] Data ready: prose_tr={len(prose_train)} qa_tr={len(qa_train)} anc_tr={len(anchor_train)} anc_ev={len(anchor_eval)} ew_ev={len(enwiki_eval)}", flush=True)

    # Load donor weights per UNIQUE slot (Dual-Tap L10+L22 shares slot 1 with zero extra VRAM/IO!)
    donor_dir = pathlib.Path(args.donor_dir)
    slot_mats: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}
    slot_center: dict[int, dict[str, torch.Tensor]] = {}
    slot_w_align: dict[int, torch.Tensor] = {}
    if not is_ffn:
        wa_ckpt = torch.load(donor_dir / "W_align_lex.pt", map_location="cpu", weights_only=False)
        slot_dtag = {0: "l1", 1: "l14"}
        slot_wv_only = {}
        for sl in used_slots:
            dtag = slot_dtag[sl]
            wv = torch.from_numpy(np.load(donor_dir / f"{dtag}_w_v_f16.npy")).to(device=device, dtype=torch.float16)
            wk = torch.from_numpy(np.load(donor_dir / f"{dtag}_w_k_f16.npy")).reshape(20480, 6144).to(device=device, dtype=torch.float16)
            qkw = torch.from_numpy(np.load(donor_dir / f"{dtag}_qk_weight_f32.npy")).to(device=device, dtype=torch.float32)
            slot_mats[sl] = (wv, wk, qkw)
            slot_wv_only[sl] = wv
        slot_center = compute_train_centering_stats(prose_train, table, slot_wv_only, device, n_docs=min(200, len(prose_train)), seed=args.seed)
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

    layers = get_decoder_layers(model)
    d_model = get_hidden_size(model)
    readers = torch.nn.ModuleDict()
    reader_map: dict[int, torch.nn.Module] = {}
    for li in hook_layers:
        sl = slot_for_layer[li]
        os_val = out_scales.get(li, 0.25)
        if is_ffn:
            ref = MultiHeadContextDonorReader(d_model=d_model, d_donor=5120, hc_mult=4, rank=args.rank, k_rank=args.k_rank)
            target_p = sum(p.numel() for p in ref.parameters())
            del ref
            mod = FFNOnlyControl(d_model=d_model, target_params=target_p).to(device=device, dtype=torch.float32)
        elif is_mh:
            sc = slot_center[sl]
            mod = MultiHeadContextDonorReader(
                d_model=d_model, d_donor=5120, hc_mult=4, rank=args.rank, k_rank=args.k_rank,
                tau=args.tau_final, init_bias=args.init_bias,
                v_mean=sc["v_mean"], v_post_mean=sc["v_post_mean"],
                v_mean_shuf=sc["v_mean_shuf"], v_post_mean_shuf=sc["v_post_mean_shuf"],
                w_align_lex=slot_w_align[li], out_scale=os_val,
            ).to(device=device, dtype=torch.float32)
        else:
            sc = slot_center[sl]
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

    n_reader_p = sum(p.numel() for p in readers.parameters())
    n_reader_tr = sum(p.numel() for p in readers.parameters() if p.requires_grad)
    n_lora_tr = sum(p.numel() for p in lora_wrappers.parameters() if p.requires_grad)
    scales_str = {li: round(out_scales.get(li, 0.25), 4) for li in hook_layers}
    print(f"[{tag}] hooks={slot_for_layer} scales={scales_str} reader_params={n_reader_p:,} (trainable={n_reader_tr:,}) lora_trainable={n_lora_tr:,}", flush=True)

    ctx: dict = {
        "v_true": {}, "v_shuf": {}, "k_true": {}, "k_shuf": {},
        "mode": "true", "tau": 0.0, "hard_deadzone": True, "gates": [],
    }
    handles = []
    for li, mod in reader_map.items():
        sl = slot_for_layer[li]
        def mk_hook(layer_idx: int, slot_idx: int, rmod: torch.nn.Module):
            def hook(_m, _inp, out):
                is_t = isinstance(out, tuple)
                h = out[0] if is_t else out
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
                )
                ctx["gates"].append(g)
                return (h_new,) + out[1:] if is_t else h_new
            return hook
        handles.append(layers[li].register_forward_hook(mk_hook(li, sl, mod)))

    def fill_ctx(rdict: dict[str, np.ndarray], *, mode: str, tau: float, shuf_dict: dict[str, np.ndarray] | None = None):
        if is_ffn or mode == "disabled":
            ctx.update({"v_true": {}, "v_shuf": {}, "k_true": {}, "k_shuf": {}, "mode": mode, "tau": tau, "hard_deadzone": True, "gates": []})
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
        ctx.update({"v_true": vt, "v_shuf": vs, "k_true": kt, "k_shuf": ks, "mode": mode, "tau": tau, "hard_deadzone": True, "gates": []})

    param_groups = []
    reader_tr_params = [p for p in readers.parameters() if p.requires_grad]
    if reader_tr_params:
        param_groups.append({"params": reader_tr_params, "lr": args.lr_reader, "weight_decay": 0.05})
    if args.use_lora:
        lora_tr_params = [p for p in lora_wrappers.parameters() if p.requires_grad]
        param_groups.append({"params": lora_tr_params, "lr": args.lr_lora, "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups)

    @torch.no_grad()
    def eval_anchor_by_stratum() -> dict:
        kl_sum: dict[str, float] = defaultdict(float)
        tok_sum: dict[str, int] = defaultdict(int)
        g_sum: dict[str, float] = defaultdict(float)
        g_cnt: dict[str, int] = defaultdict(int)
        for it in anchor_eval:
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
            by_s[st] = {
                "kl": round(kl_sum[st] / max(1, tok_sum[st]), 6),
                "mean_g": round(g_sum[st] / max(1, g_cnt[st]), 4),
            }
        return {"overall_kl": round(tot_kl / max(1, tot_tok), 6), "by_stratum": by_s}

    @torch.no_grad()
    def eval_enwiki_perm_sham() -> dict:
        tot_b = tot_t = tot_p = tot_tok = 0.0
        for i, it in enumerate(enwiki_eval):
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            set_lora_enabled(lora_wrappers, False)
            fill_ctx({}, mode="disabled", tau=args.tau_final)
            bl = model(input_ids=x, use_cache=False).logits.float()
            tot_b += float(F.cross_entropy(bl[:, :-1].reshape(-1, bl.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item())
            set_lora_enabled(lora_wrappers, True)
            rd = {f"r{sl}": it[f"r{sl}"][None] for sl in used_slots}
            fill_ctx(rd, mode="true", tau=args.tau_final)
            tl = model(input_ids=x, use_cache=False).logits.float()
            tot_t += float(F.cross_entropy(tl[:, :-1].reshape(-1, tl.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item())
            if not is_ffn:
                pd = {f"r{sl}": enwiki_perm[i][f"r{sl}"][None] for sl in used_slots}
                pmode = "perm_sham" if is_mh else "dose_matched_sham"
                fill_ctx(rd, mode=pmode, tau=args.tau_final, shuf_dict=pd)
                pl = model(input_ids=x, use_cache=False).logits.float()
                tot_p += float(F.cross_entropy(pl[:, :-1].reshape(-1, pl.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item())
            tot_tok += int(x.size(1) - 1)
        nb = tot_b / max(1, tot_tok)
        nt = tot_t / max(1, tot_tok)
        res = {"base_nll": round(nb, 5), "true_nll": round(nt, 5), "true_minus_base": round(nt - nb, 5)}
        if not is_ffn:
            np_ = tot_p / max(1, tot_tok)
            res["perm_sham_nll"] = round(np_, 5)
            res["perm_sham_minus_base"] = round(np_ - nb, 5)
            res["true_minus_perm_sham"] = round(nt - np_, 5)
        return res

    # Step-0 exact identity check
    s0_anc = eval_anchor_by_stratum()
    print(f"[{tag}] STEP-0 check: anchor={json.dumps(s0_anc)}", flush=True)

    # Training loop
    t_start = time.perf_counter()
    warmup_steps = min(100, max(1, args.steps // 10))
    prose_order = list(range(len(prose_train)))
    qa_order = list(range(len(qa_train)))
    anc_order = list(range(len(anchor_train)))
    random.shuffle(prose_order)
    random.shuffle(qa_order)
    random.shuffle(anc_order)
    p_ptr = q_ptr = a_ptr = 0

    def next_items(pool, order, ptr, count):
        chosen = []
        for _ in range(count):
            if ptr >= len(order):
                random.shuffle(order)
                ptr = 0
            chosen.append(pool[order[ptr]])
            ptr += 1
        return chosen, ptr

    log_path = out_dir / "train_log.jsonl"
    with log_path.open("w", encoding="utf-8") as log_fh:
        for step in range(1, args.steps + 1):
            frac = step / max(1, args.steps)
            if step <= warmup_steps:
                scale = step / warmup_steps
            else:
                c_frac = (step - warmup_steps) / max(1, args.steps - warmup_steps)
                scale = 0.5 * (1.0 + math.cos(math.pi * c_frac))
            gi = 0
            if reader_tr_params:
                opt.param_groups[gi]["lr"] = args.lr_reader * scale
                gi += 1
            if args.use_lora:
                opt.param_groups[gi]["lr"] = args.lr_lora * scale
            tau_now = min(args.tau_final, args.tau_final * (frac / 0.6)) if (not is_ffn and args.tau_final > 0.0) else 0.0

            opt.zero_grad(set_to_none=True)
            ce_acc = 0.0
            g_acc = 0.0
            for _ga in range(args.grad_accum):
                if qa_train and random.random() < args.qa_frac:
                    batch_items, q_ptr = next_items(qa_train, qa_order, q_ptr, args.micro_batch)
                else:
                    batch_items, p_ptr = next_items(prose_train, prose_order, p_ptr, args.micro_batch)
                xb, mb, lmb, rd = pad_batch_items(batch_items, pad_id, used_slots)
                xb = xb.to(device)
                mb = mb.to(device)
                lmb = lmb.to(device)
                targets = xb[:, 1:]
                # Optional surprisal-weighted CE (matched identically across Engram and FFNOnly)
                if args.surprisal_beta > 0.0:
                    with torch.no_grad():
                        set_lora_enabled(lora_wrappers, False)
                        fill_ctx({}, mode="disabled", tau=0.0)
                        blog = model(input_ids=xb, attention_mask=mb, use_cache=False).logits.float()
                        bnll = F.cross_entropy(blog[:, :-1].reshape(-1, blog.size(-1)), targets.reshape(-1), reduction="none").view(targets.shape)
                        set_lora_enabled(lora_wrappers, True)
                        w_t = 1.0 + args.surprisal_beta * torch.clamp((bnll - 2.0) / 4.0, 0.0, 2.0)
                        w_mask = w_t * lmb.float()
                        w_norm = w_mask / w_mask.sum().clamp(min=1e-6) * lmb.float().sum().clamp(min=1.0)
                else:
                    w_norm = lmb.float()

                fill_ctx(rd, mode="true", tau=tau_now)
                logits = model(input_ids=xb, attention_mask=mb, use_cache=False).logits.float()
                per_tok = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").view(targets.shape)
                loss_ce = (per_tok * w_norm).sum() / lmb.float().sum().clamp(min=1.0)
                mean_g = torch.stack([g.mean() for g in ctx["gates"]]).mean() if ctx["gates"] else torch.tensor(0.0, device=device)
                sp_loss = (args.lambda_sp * mean_g) if (not is_ffn and args.lambda_sp > 0.0) else torch.tensor(0.0, device=device)
                ((loss_ce + sp_loss) / args.grad_accum).backward()
                ce_acc += float(loss_ce.item()) / args.grad_accum
                g_acc += float(mean_g.item()) / args.grad_accum

            # Anchor KL step (format-symmetric mix of code, math, prose, chat)
            anc_items, a_ptr = next_items(anchor_train, anc_order, a_ptr, args.anchor_batch)
            xa, ma, _lma, rda = pad_batch_items(anc_items, pad_id, used_slots)
            xa = xa.to(device)
            ma = ma.to(device)
            with torch.no_grad():
                set_lora_enabled(lora_wrappers, False)
                fill_ctx({}, mode="disabled", tau=tau_now)
                blp = F.log_softmax(model(input_ids=xa, attention_mask=ma, use_cache=False).logits.float(), dim=-1)
                bp = blp.exp()
                set_lora_enabled(lora_wrappers, True)
            fill_ctx(rda, mode="true", tau=tau_now)
            glp = F.log_softmax(model(input_ids=xa, attention_mask=ma, use_cache=False).logits.float(), dim=-1)
            kl_tok = (bp * (blp - glp)).sum(dim=-1)
            loss_kl = (kl_tok * ma.float()).sum() / ma.float().sum().clamp(min=1.0)
            (args.lambda_kl * loss_kl).backward()

            all_params = list(reader_tr_params) + ([p for p in lora_wrappers.parameters() if p.requires_grad] if args.use_lora else [])
            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
            opt.step()

            if step == 1 or step % 10 == 0 or step == args.steps or (args.eval_every > 0 and step % args.eval_every == 0):
                rec = {
                    "step": step,
                    "ce": round(ce_acc, 5),
                    "kl": round(float(loss_kl.item()), 6),
                    "mean_g": round(g_acc, 4),
                    "grad_norm": round(grad_norm, 4),
                    "finite": bool(math.isfinite(ce_acc) and math.isfinite(float(loss_kl.item())) and math.isfinite(grad_norm)),
                    "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    "elapsed_s": round(time.perf_counter() - t_start, 2),
                }
                assert rec["finite"], f"Non-finite training state at step {step}: {rec}"
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
                print(f"[{tag}] step={step}/{args.steps} {json.dumps(rec)}", flush=True)

    # Save checkpoint
    ckpt = {"arm": args.arm, "tag": tag, "hooks": slot_for_layer, "readers": readers.state_dict()}
    if args.use_lora:
        ckpt["lora"] = lora_wrappers.state_dict()
    torch.save(ckpt, out_dir / "checkpoint.pt")

    if args.use_lora:
        model.gradient_checkpointing_disable()

    # Post-train quick leak-free diagnostics (always run!)
    final_ew = eval_enwiki_perm_sham()
    final_anc = eval_anchor_by_stratum()
    summary = {
        "tag": tag,
        "arm": args.arm,
        "hook_layers": list(hook_layers),
        "hook_slots": list(hook_slots),
        "steps": args.steps,
        "surprisal_beta": args.surprisal_beta,
        "reader_params": n_reader_p,
        "reader_trainable": n_reader_tr,
        "lora_trainable": n_lora_tr,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "step0_anchor": s0_anc,
        "final_enwiki_perm_sham": final_ew,
        "final_anchor_by_stratum": final_anc,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{tag}] SUMMARY: {json.dumps(summary)}", flush=True)
    table.close()


if __name__ == "__main__":
    main()
