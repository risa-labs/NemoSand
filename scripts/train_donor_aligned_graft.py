"""Step 5: Donor-aligned Engram grafting trainer & 4-arm controlled evaluator on Qwen3.5-4B (liberty).

Strictly Volta-safe (FP16 frozen backbone + FP16 donor W_V/W_K + FP32 readers/LoRA/norms/gates/loss).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import string
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from engram_graft.q8_mmap import EngramMmapTable
from engram_graft.torch_bridge import DS41CrossTokenizerBridge, load_ds41_engram_meta
from engram_graft.torch_reader import (
    ContextModulatedDonorReader,
    DonorProjectedGatedReader,
    DonorProjectedLinearReader,
    FFNOnlyControl,
    attach_matched_lora,
    set_lora_enabled,
)

QA_SYSTEM_PROMPT = "Answer with only the short entity or name, no extra words."
LAYER_HOOK_DEFAULTS = (2, 30)
LAYER_OUT_SCALES = {2: 0.065, 10: 0.175, 11: 0.182, 30: 1.069}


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


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_prehash_cache(args: argparse.Namespace, data_dir: pathlib.Path, cache_path: pathlib.Path) -> None:
    t0 = time.perf_counter()
    print(f"[cache] Building prehash cache -> {cache_path} ...", flush=True)
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
    bridge = DS41CrossTokenizerBridge(
        recipient_tokenizer=rec_tok,
        donor_tokenizer=don_tok,
        meta_json_path=args.meta_json,
        token_map_bin_path=args.token_map_bin,
        window_tokens=8,
    )

    def hash_docs(rows: list[dict], *, max_len: int, need_shuf: bool, min_len: int = 16, qa: bool = False):
        items = []
        for i, row in enumerate(rows):
            if qa:
                prefix = format_qa_prefix(rec_tok, row["question"])
                p_ids = rec_tok.encode(prefix, add_special_tokens=False)
                ans = row["answers"][0] if row.get("answers") else ""
                full_ids = rec_tok.encode(prefix + ans, add_special_tokens=False)[:max_len]
                if len(full_ids) <= len(p_ids):
                    continue
                loss_start = max(0, len(p_ids) - 1)
                ids = full_ids
                r_p_len = len(p_ids)
            else:
                ids = rec_tok.encode(row["text"], add_special_tokens=False)[:max_len]
                if len(ids) < min_len:
                    continue
                loss_start = 0
                r_p_len = 0
            r0 = bridge.hash_sequence(ids, slot=0, shuffled=False).astype(np.int32)
            r1 = bridge.hash_sequence(ids, slot=1, shuffled=False).astype(np.int32)
            item = {
                "ids": np.asarray(ids, dtype=np.int32),
                "loss_start": loss_start,
                "prefix_len": r_p_len,
                "r0": r0,
                "r1": r1,
            }
            if need_shuf:
                item["r0_s"] = bridge.hash_sequence(ids, slot=0, shuffled=True, shuffle_seed=142).astype(np.int32)
                item["r1_s"] = bridge.hash_sequence(ids, slot=1, shuffled=True, shuffle_seed=142).astype(np.int32)
            if qa:
                item["id"] = row.get("id", f"qa_{i}")
                item["question"] = row["question"]
                item["prefix_ids"] = np.asarray(p_ids, dtype=np.int32)
                item["answers"] = list(row["answers"])
            items.append(item)
            if (i + 1) % 2000 == 0:
                print(f"[cache]   hashed {i+1}/{len(rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        return items

    print("[cache] Hashing enwiki_train ...", flush=True)
    enwiki_train = hash_docs(load_jsonl(data_dir / "enwiki_train.jsonl"), max_len=args.max_len, need_shuf=False, min_len=32)
    print("[cache] Hashing enwiki_eval ...", flush=True)
    enwiki_eval = hash_docs(load_jsonl(data_dir / "enwiki_eval.jsonl"), max_len=args.max_len, need_shuf=True, min_len=32)
    print("[cache] Hashing anchor_train / anchor_eval ...", flush=True)
    anchor_train = hash_docs(load_jsonl(data_dir / "anchor_train.jsonl"), max_len=args.max_len, need_shuf=False, min_len=16)
    anchor_eval = hash_docs(load_jsonl(data_dir / "anchor_eval.jsonl"), max_len=args.max_len, need_shuf=True, min_len=16)
    print("[cache] Hashing popqa_eval_200 / triviaqa_eval_200 ...", flush=True)
    popqa_eval = hash_docs(load_jsonl(data_dir / "popqa_eval_200.jsonl"), max_len=args.max_len, need_shuf=True, min_len=4, qa=True)
    triviaqa_eval = hash_docs(load_jsonl(data_dir / "triviaqa_eval_200.jsonl"), max_len=args.max_len, need_shuf=True, min_len=4, qa=True)

    payload = {
        "max_len": args.max_len,
        "enwiki_train": enwiki_train,
        "enwiki_eval": enwiki_eval,
        "anchor_train": anchor_train,
        "anchor_eval": anchor_eval,
        "popqa_eval": popqa_eval,
        "triviaqa_eval": triviaqa_eval,
    }
    torch.save(payload, cache_path)
    print(
        f"[cache] DONE in {time.perf_counter()-t0:.1f}s: "
        f"ew_tr={len(enwiki_train)} ew_ev={len(enwiki_eval)} anc_tr={len(anchor_train)} anc_ev={len(anchor_eval)} "
        f"popqa={len(popqa_eval)} tqa={len(triviaqa_eval)}",
        flush=True,
    )


def pad_batch_items(items: list[dict], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, np.ndarray]]:
    max_t = max(len(it["ids"]) for it in items)
    bsz = len(items)
    x = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    n_cols = items[0]["r0"].shape[1]
    r0 = np.full((bsz, max_t, n_cols), -1, dtype=np.int64)
    r1 = np.full((bsz, max_t, n_cols), -1, dtype=np.int64)
    for b, it in enumerate(items):
        t = len(it["ids"])
        x[b, :t] = torch.from_numpy(it["ids"].astype(np.int64))
        mask[b, :t] = True
        r0[b, :t] = it["r0"]
        r1[b, :t] = it["r1"]
    return x, mask, {"r0": r0, "r1": r1}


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


def generate_qa_greedy(
    model: torch.nn.Module,
    rec_tok,
    bridge: DS41CrossTokenizerBridge | None,
    table: EngramMmapTable | None,
    donor_mats: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]],
    qa_items: list[dict],
    ctx: dict,
    *,
    slot_for_layer: dict[int, int] | None = None,
    mode: str,
    tau: float,
    max_new_tokens: int = 16,
    device: torch.device,
    need_engram: bool,
) -> tuple[float, list[dict]]:
    eos_id = rec_tok.eos_token_id
    nl_ids = set(rec_tok.encode("\n", add_special_tokens=False))
    correct = 0
    recs = []
    sl_map = slot_for_layer if slot_for_layer is not None else {2: 0, 30: 1}
    for item in qa_items:
        ids = item["prefix_ids"].astype(np.int64).tolist()
        p_len = len(ids)
        for _step in range(max_new_tokens):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            if need_engram and bridge is not None and table is not None:
                v_t, v_s, k_t, k_s = {}, {}, {}, {}
                for li, slot in sl_map.items():
                    wv, wk, qkw = donor_mats[li]
                    rt = bridge.hash_sequence(ids, slot=slot, shuffled=False)[None, :, :]
                    vt, kt = project_donor_rows(table, rt, wv, wk, qkw, device)
                    v_t[li] = vt
                    if kt is not None:
                        k_t[li] = kt
                    if mode in ("shuffled", "dose_matched_sham"):
                        rs = bridge.hash_sequence(ids, slot=slot, shuffled=True, shuffle_seed=142)[None, :, :]
                        vs, ks = project_donor_rows(table, rs, wv, wk, qkw, device)
                        v_s[li] = vs
                        if ks is not None:
                            k_s[li] = ks
                ctx.update({"v_true": v_t, "v_shuf": v_s, "k_true": k_t, "k_shuf": k_s, "mode": mode, "tau": tau, "hard_deadzone": True, "gates": []})
            else:
                ctx.update({"mode": mode, "tau": tau, "hard_deadzone": True, "gates": []})
            with torch.no_grad():
                logits = model(input_ids=x, use_cache=False).logits
            nxt = int(logits[0, -1].argmax().item())
            if eos_id is not None and nxt == eos_id:
                break
            ids.append(nxt)
            if nxt in nl_ids:
                break
        gen_text = rec_tok.decode(ids[p_len:], skip_special_tokens=True).strip()
        ok = answer_matches(gen_text, item["answers"])
        correct += int(ok)
        recs.append({"id": item["id"], "question": item["question"], "gold": item["answers"][:3], "pred": gen_text, "correct": ok})
    return correct / max(1, len(qa_items)), recs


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


def run_base_qa_eval(args: argparse.Namespace, cache: dict, out_path: pathlib.Path) -> None:
    device = torch.device("cuda:0")
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device)
    model.eval()
    t0 = time.perf_counter()
    print("[base_qa] Running PopQA-200 & TriviaQA-200 greedy base eval ...", flush=True)
    ctx: dict = {}
    pop_acc, pop_recs = generate_qa_greedy(model, rec_tok, None, None, {}, cache["popqa_eval"], ctx, mode="disabled", tau=0.0, device=device, need_engram=False)
    tqa_acc, tqa_recs = generate_qa_greedy(model, rec_tok, None, None, {}, cache["triviaqa_eval"], ctx, mode="disabled", tau=0.0, device=device, need_engram=False)
    out = {
        "popqa_acc": round(pop_acc, 4),
        "triviaqa_acc": round(tqa_acc, 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "popqa_recs": pop_recs,
        "triviaqa_recs": tqa_recs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[base_qa] DONE popqa_acc={pop_acc:.4f} triviaqa_acc={tqa_acc:.4f} ({out['elapsed_s']:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--donor-tok-id", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--donor-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-path", required=True)
    ap.add_argument("--base-qa-json", required=True)
    ap.add_argument("--engram-file", required=True)
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--token-map-bin", required=True)
    ap.add_argument("--build-cache-and-base-eval", action="store_true")
    ap.add_argument("--arm", choices=["donor_linear", "donor_gated", "donor_ctx", "ffn_only"], default="donor_linear")
    ap.add_argument("--hook-layers", default="2,30")
    ap.add_argument("--resume-readers-from", default="")
    ap.add_argument("--frozen-base-ffn", default="")
    ap.add_argument("--match-gated", action="store_true")
    ap.add_argument("--use-lora", action="store_true")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--rank", type=int, default=512)
    ap.add_argument("--k-rank", type=int, default=128)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--anchor-batch", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--lr-reader", type=float, default=3e-4)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lambda-kl", type=float, default=20.0)
    ap.add_argument("--lambda-sp", type=float, default=0.01)
    ap.add_argument("--tau-final", type=float, default=0.10)
    ap.add_argument("--init-bias", type=float, default=-0.5)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--skip-qa-gen", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    cache_path = pathlib.Path(args.cache_path)
    base_qa_path = pathlib.Path(args.base_qa_json)
    if args.build_cache_and_base_eval:
        build_prehash_cache(args, pathlib.Path(args.data_dir), cache_path)
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        run_base_qa_eval(args, cache, base_qa_path)
        return

    assert args.out_dir, "--out-dir is required for training"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tag = out_dir.name

    print(f"[{tag}] Loading cache {cache_path} ...", flush=True)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    enwiki_train = cache["enwiki_train"]
    enwiki_eval = cache["enwiki_eval"]
    anchor_train = cache["anchor_train"]
    anchor_eval = cache["anchor_eval"]
    popqa_eval = cache["popqa_eval"]
    triviaqa_eval = cache["triviaqa_eval"]
    base_qa = json.loads(base_qa_path.read_text(encoding="utf-8")) if base_qa_path.exists() else None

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

    print(f"[{tag}] Loading frozen FP16 Qwen3.5-4B ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    layers = get_decoder_layers(model)
    d_model = get_hidden_size(model)
    parsed_hooks = tuple(int(s.strip()) for s in args.hook_layers.split(",") if s.strip())
    assert len(parsed_hooks) == 2, f"Expected 2 comma-separated hook layers, got {args.hook_layers!r}"
    hook_layers = parsed_hooks
    slot_for_layer = {hook_layers[0]: 0, hook_layers[1]: 1}
    is_ffn = args.arm == "ffn_only"
    is_gated = args.arm in ("donor_gated", "donor_ctx")
    needs_k = is_gated
    active_out_scales = {li: LAYER_OUT_SCALES.get(li, 0.2) for li in hook_layers}
    has_frozen_ffn = bool(args.frozen_base_ffn)

    # Load donor weights on GPU
    donor_dir = pathlib.Path(args.donor_dir)
    donor_mats: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}
    v_means: dict[int, torch.Tensor] = {}
    w_aligns: dict[int, torch.Tensor] = {}
    if not is_ffn:
        vm_ckpt = torch.load(donor_dir / "v_means.pt", map_location="cpu", weights_only=False)
        wa_ckpt = torch.load(donor_dir / "W_align_lex.pt", map_location="cpu", weights_only=False)
        slot_vmean = {0: vm_ckpt["v1_mean"].float(), 1: vm_ckpt["v14_mean"].float()}
        slot_dtag = {0: "l1", 1: "l14"}
        for li, sl in slot_for_layer.items():
            v_means[li] = slot_vmean[sl]
            if li <= 4:
                w_aligns[li] = wa_ckpt["W_align_embed"].float()
            elif li >= 24:
                w_aligns[li] = wa_ckpt["W_align_head"].float()
            else:
                w_aligns[li] = wa_ckpt["W_align_lex"].float()
            dtag = slot_dtag[sl]
            wv = torch.from_numpy(np.load(donor_dir / f"{dtag}_w_v_f16.npy")).to(device=device, dtype=torch.float16)
            wk = None
            qkw = None
            if needs_k:
                wk = torch.from_numpy(np.load(donor_dir / f"{dtag}_w_k_f16.npy")).reshape(20480, 6144).to(device=device, dtype=torch.float16)
                qkw = torch.from_numpy(np.load(donor_dir / f"{dtag}_qk_weight_f32.npy")).to(device=device, dtype=torch.float32)
            donor_mats[li] = (wv, wk, qkw)

    readers = torch.nn.ModuleDict()
    reader_map: dict[int, torch.nn.Module] = {}
    for li in hook_layers:
        out_s = active_out_scales[li]
        if is_ffn:
            if args.match_gated:
                ref = DonorProjectedGatedReader(d_model=d_model, d_donor=5120, hc_mult=4, rank=args.rank, k_rank=args.k_rank)
            else:
                ref = DonorProjectedLinearReader(d_model=d_model, d_donor=5120, rank=args.rank)
            target_p = sum(p.numel() for p in ref.parameters())
            del ref
            mod = FFNOnlyControl(d_model=d_model, target_params=target_p).to(device=device, dtype=torch.float32)
        elif args.arm == "donor_ctx":
            mod = ContextModulatedDonorReader(
                d_model=d_model, d_donor=5120, hc_mult=4, rank=args.rank, k_rank=args.k_rank,
                tau=args.tau_final, init_bias=args.init_bias,
                v_mean=v_means[li], w_align_lex=w_aligns[li], out_scale=out_s,
            ).to(device=device, dtype=torch.float32)
        elif args.arm == "donor_gated":
            mod = DonorProjectedGatedReader(
                d_model=d_model, d_donor=5120, hc_mult=4, rank=args.rank, k_rank=args.k_rank,
                tau=args.tau_final, init_bias=args.init_bias,
                v_mean=v_means[li], w_align_lex=w_aligns[li], out_scale=out_s,
            ).to(device=device, dtype=torch.float32)
        else:
            mod = DonorProjectedLinearReader(
                d_model=d_model, d_donor=5120, rank=args.rank,
                v_mean=v_means[li], w_align_lex=w_aligns[li], out_scale=out_s,
            ).to(device=device, dtype=torch.float32)
        readers[str(li)] = mod
        reader_map[li] = mod

    if args.resume_readers_from:
        r_ckpt = torch.load(args.resume_readers_from, map_location="cpu", weights_only=False)
        readers.load_state_dict(r_ckpt["readers"], strict=True)
        print(f"[{tag}] Warm-started readers from {args.resume_readers_from}", flush=True)
    print(f"[{tag}] hook_layers={hook_layers} out_scales={active_out_scales}", flush=True)

    # Optional frozen base FFN control (for orthogonality test: Frozen_FFN + Engram vs Frozen_FFN alone)
    base_ffn_map: dict[int, torch.nn.Module] = {}
    if has_frozen_ffn:
        f_ckpt = torch.load(args.frozen_base_ffn, map_location="cpu", weights_only=False)
        f_sd = f_ckpt["readers"]
        for li in hook_layers:
            d_mid_inferred = int(f_sd[f"{li}.w_1.weight"].shape[0])
            fmod = FFNOnlyControl(d_model=d_model, target_params=3 * d_model * d_mid_inferred + d_model)
            assert fmod.d_mid == d_mid_inferred, f"d_mid mismatch: {fmod.d_mid} vs {d_mid_inferred}"
            sub_sd = {k[len(f"{li}."):]: v for k, v in f_sd.items() if k.startswith(f"{li}.")}
            fmod.load_state_dict(sub_sd, strict=True)
            fmod.to(device=device, dtype=torch.float32).eval()
            for p in fmod.parameters():
                p.requires_grad_(False)
            base_ffn_map[li] = fmod
        print(f"[{tag}] Loaded & froze base FFNOnly from {args.frozen_base_ffn}", flush=True)

    lora_wrappers = torch.nn.ModuleList()
    if args.use_lora:
        lora_wrappers = attach_matched_lora(
            layers, start_layer=3, target_proj_names=("q_proj", "k_proj", "v_proj", "o_proj"),
            rank=args.lora_rank, alpha=args.lora_alpha,
        )
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    n_reader_params = sum(p.numel() for p in readers.parameters())
    n_lora_params = sum(p.numel() for p in lora_wrappers.parameters() if p.requires_grad)
    print(f"[{tag}] reader_params={n_reader_params:,} lora_params={n_lora_params:,} total={n_reader_params+n_lora_params:,}", flush=True)

    ctx: dict = {
        "v_true": {}, "v_shuf": {}, "k_true": {}, "k_shuf": {},
        "mode": "true", "base_ffn_mode": "true", "tau": 0.0, "hard_deadzone": True, "gates": [],
    }
    # Register frozen base FFN hooks FIRST so readers compose on top of (h + FFN(h))
    base_ffn_handles = []
    for li, fmod in base_ffn_map.items():
        def make_ffn_hook(rmod: torch.nn.Module):
            def hook(_m, _inp, out):
                is_t = isinstance(out, tuple)
                h = out[0] if is_t else out
                h_new = rmod(h, mode=ctx["base_ffn_mode"])
                return (h_new,) + out[1:] if is_t else h_new
            return hook
        base_ffn_handles.append(layers[li].register_forward_hook(make_ffn_hook(fmod)))

    handles = []
    for li, mod in reader_map.items():
        def make_hook(layer_idx: int, rmod: torch.nn.Module):
            def hook(_m, _inp, out):
                is_t = isinstance(out, tuple)
                h = out[0] if is_t else out
                h_new, g = rmod(
                    h,
                    ctx["v_true"].get(layer_idx),
                    k_true=ctx["k_true"].get(layer_idx),
                    v_shuf=ctx["v_shuf"].get(layer_idx),
                    k_shuf=ctx["k_shuf"].get(layer_idx),
                    mode=ctx["mode"],
                    tau=ctx["tau"],
                    hard_deadzone=ctx["hard_deadzone"],
                    return_gate=True,
                )
                ctx["gates"].append(g)
                return (h_new,) + out[1:] if is_t else h_new
            return hook
        handles.append(layers[li].register_forward_hook(make_hook(li, mod)))

    param_groups = [{"params": list(readers.parameters()), "lr": args.lr_reader, "weight_decay": 0.05}]
    if args.use_lora:
        lora_params = [p for p in lora_wrappers.parameters() if p.requires_grad]
        param_groups.append({"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups)

    # Helper to populate ctx for a batch
    def fill_ctx(rdict: dict[str, np.ndarray], *, mode: str, tau: float, need_shuf: bool = False):
        if is_ffn:
            ctx.update({"v_true": {}, "v_shuf": {}, "k_true": {}, "k_shuf": {}, "mode": mode, "tau": tau, "hard_deadzone": True, "gates": []})
            return
        vt, vs, kt, ks = {}, {}, {}, {}
        for li, slot in slot_for_layer.items():
            wv, wk, qkw = donor_mats[li]
            v, k = project_donor_rows(table, rdict[f"r{slot}"], wv, wk, qkw, device)
            vt[li] = v
            if k is not None:
                kt[li] = k
            if need_shuf:
                vs_, ks_ = project_donor_rows(table, rdict[f"r{slot}_s"], wv, wk, qkw, device)
                vs[li] = vs_
                if ks_ is not None:
                    ks[li] = ks_
        ctx.update({"v_true": vt, "v_shuf": vs, "k_true": kt, "k_shuf": ks, "mode": mode, "tau": tau, "hard_deadzone": True, "gates": []})

    @torch.no_grad()
    def quick_val(n_docs: int = 50):
        # Compute base NLL / true NLL / shuf NLL on first n_docs enwiki_eval & anchor_eval KL
        tot_b = tot_t = tot_s = 0.0
        tot_tok = 0
        ew_g_sum = 0.0
        ew_g_n = 0
        sub_ew = enwiki_eval[:n_docs]
        for it in sub_ew:
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            set_lora_enabled(lora_wrappers, False)
            ctx["mode"] = "disabled"
            ctx["base_ffn_mode"] = "disabled"
            bl = model(input_ids=x, use_cache=False).logits.float()
            tot_b += float(F.cross_entropy(bl[:, :-1].reshape(-1, bl.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item())
            set_lora_enabled(lora_wrappers, True)
            ctx["base_ffn_mode"] = "true"
            rd = {"r0": it["r0"][None], "r1": it["r1"][None], "r0_s": it["r0_s"][None], "r1_s": it["r1_s"][None]}
            fill_ctx(rd, mode="true", tau=args.tau_final, need_shuf=(not is_ffn))
            tl = model(input_ids=x, use_cache=False).logits.float()
            tot_t += float(F.cross_entropy(tl[:, :-1].reshape(-1, tl.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item())
            if ctx["gates"]:
                for g in ctx["gates"]:
                    ew_g_sum += float(g.sum().item())
                    ew_g_n += int(g.numel())
            if not is_ffn:
                fill_ctx(rd, mode=("shuffled" if not is_gated else "dose_matched_sham"), tau=args.tau_final, need_shuf=True)
                sl = model(input_ids=x, use_cache=False).logits.float()
                tot_s += float(F.cross_entropy(sl[:, :-1].reshape(-1, sl.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item())
            tot_tok += int(x.size(1) - 1)
        kl_sum = 0.0
        kl_tok = 0
        anc_g_sum = 0.0
        anc_g_n = 0
        for it in anchor_eval[:50]:
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            set_lora_enabled(lora_wrappers, False)
            ctx["mode"] = "disabled"
            ctx["base_ffn_mode"] = "disabled"
            blp = F.log_softmax(model(input_ids=x, use_cache=False).logits.float(), dim=-1)
            set_lora_enabled(lora_wrappers, True)
            ctx["base_ffn_mode"] = "true"
            rd = {"r0": it["r0"][None], "r1": it["r1"][None]}
            fill_ctx(rd, mode="true", tau=args.tau_final, need_shuf=False)
            glp = F.log_softmax(model(input_ids=x, use_cache=False).logits.float(), dim=-1)
            if ctx["gates"]:
                for g in ctx["gates"]:
                    anc_g_sum += float(g.sum().item())
                    anc_g_n += int(g.numel())
            kl_sum += float((blp.exp() * (blp - glp)).sum(dim=-1).sum().item())
            kl_tok += int(x.size(1))
        return {
            "val_base": round(tot_b / max(1, tot_tok), 5),
            "val_true": round(tot_t / max(1, tot_tok), 5),
            "val_sham": round(tot_s / max(1, tot_tok), 5) if not is_ffn else None,
            "val_t_minus_s": round((tot_t - tot_s) / max(1, tot_tok), 5) if not is_ffn else None,
            "val_kl": round(kl_sum / max(1, kl_tok), 5),
            "mean_g_enwiki": round(ew_g_sum / max(1, ew_g_n), 4),
            "mean_g_anchor": round(anc_g_sum / max(1, anc_g_n), 4),
        }

    # Training loop
    t_start = time.perf_counter()
    warmup_steps = min(100, max(1, args.steps // 10))
    n_ew = len(enwiki_train)
    n_anc = len(anchor_train)
    ew_ptr = 0
    anc_ptr = 0
    log_path = out_dir / "train_log.jsonl"
    ew_order = list(range(n_ew))
    random.shuffle(ew_order)
    anc_order = list(range(n_anc))
    random.shuffle(anc_order)

    def next_items(pool, order, ptr, count):
        chosen = []
        for _ in range(count):
            if ptr >= len(order):
                random.shuffle(order)
                ptr = 0
            chosen.append(pool[order[ptr]])
            ptr += 1
        return chosen, ptr

    with log_path.open("w", encoding="utf-8") as log_fh:
        for step in range(1, args.steps + 1):
            frac = step / max(1, args.steps)
            if step <= warmup_steps:
                scale = step / warmup_steps
            else:
                c_frac = (step - warmup_steps) / max(1, args.steps - warmup_steps)
                scale = 0.5 * (1.0 + math.cos(math.pi * c_frac))
            opt.param_groups[0]["lr"] = args.lr_reader * scale
            if args.use_lora:
                opt.param_groups[1]["lr"] = args.lr_lora * scale
            tau_now = min(args.tau_final, args.tau_final * (frac / 0.6)) if is_gated else 0.0

            opt.zero_grad(set_to_none=True)
            ce_acc = 0.0
            g_acc = 0.0
            for _ga in range(args.grad_accum):
                batch_items, ew_ptr = next_items(enwiki_train, ew_order, ew_ptr, args.micro_batch)
                xb, mb, rd = pad_batch_items(batch_items, pad_id)
                xb = xb.to(device)
                mb = mb.to(device)
                fill_ctx(rd, mode="true", tau=tau_now, need_shuf=False)
                logits = model(input_ids=xb, attention_mask=mb, use_cache=False).logits.float()
                targets = xb[:, 1:]
                t_mask = mb[:, 1:]
                per_tok = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").view(targets.shape)
                loss_ce = (per_tok * t_mask.float()).sum() / t_mask.float().sum().clamp(min=1.0)
                mean_g = torch.stack([g.mean() for g in ctx["gates"]]).mean() if ctx["gates"] else torch.tensor(0.0, device=device)
                sp_loss = (args.lambda_sp * mean_g) if is_gated else torch.tensor(0.0, device=device)
                ((loss_ce + sp_loss) / args.grad_accum).backward()
                ce_acc += float(loss_ce.item()) / args.grad_accum
                g_acc += float(mean_g.item()) / args.grad_accum

            # Anchor KL step
            anc_items, anc_ptr = next_items(anchor_train, anc_order, anc_ptr, args.anchor_batch)
            xa, ma, rda = pad_batch_items(anc_items, pad_id)
            xa = xa.to(device)
            ma = ma.to(device)
            with torch.no_grad():
                set_lora_enabled(lora_wrappers, False)
                ctx["mode"] = "disabled"
                ctx["base_ffn_mode"] = "disabled"
                blp = F.log_softmax(model(input_ids=xa, attention_mask=ma, use_cache=False).logits.float(), dim=-1)
                bp = blp.exp()
                set_lora_enabled(lora_wrappers, True)
                ctx["base_ffn_mode"] = "true"
            fill_ctx(rda, mode="true", tau=tau_now, need_shuf=False)
            glp = F.log_softmax(model(input_ids=xa, attention_mask=ma, use_cache=False).logits.float(), dim=-1)
            kl_tok = (bp * (blp - glp)).sum(dim=-1)
            loss_kl = (kl_tok * ma.float()).sum() / ma.float().sum().clamp(min=1.0)
            (args.lambda_kl * loss_kl).backward()

            all_params = list(readers.parameters()) + ([p for p in lora_wrappers.parameters() if p.requires_grad] if args.use_lora else [])
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()

            if step == 1 or step % 100 == 0 or step == args.steps or (args.eval_every > 0 and step % args.eval_every == 0):
                rec = {
                    "step": step,
                    "ce": round(ce_acc, 5),
                    "kl": round(float(loss_kl.item()), 6),
                    "mean_g": round(g_acc, 4),
                    "tau": round(tau_now, 4),
                    "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    "elapsed_s": round(time.perf_counter() - t_start, 2),
                }
                if args.eval_every > 0 and step % args.eval_every == 0:
                    rec.update(quick_val(50))
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
                print(f"[{tag}] step={step}/{args.steps} {json.dumps(rec)}", flush=True)

    # Save weights
    ckpt = {"arm": args.arm, "tag": tag, "hooks": slot_for_layer, "readers": readers.state_dict()}
    if args.use_lora:
        ckpt["lora"] = lora_wrappers.state_dict()
    torch.save(ckpt, out_dir / "checkpoint.pt")

    # Disable gradient checkpointing for fast eval
    if args.use_lora:
        model.gradient_checkpointing_disable()

    # Full Evaluation Suite
    print(f"[{tag}] Running full evaluation suite ...", flush=True)
    @torch.no_grad()
    def get_base_nlls(items: list[dict]) -> list[torch.Tensor]:
        set_lora_enabled(lora_wrappers, False)
        ctx["mode"] = "disabled"
        ctx["base_ffn_mode"] = "disabled"
        out = []
        for it in items:
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            logits = model(input_ids=x, use_cache=False).logits.float()
            ls = it["loss_start"]
            nll = F.cross_entropy(logits[:, ls:-1].reshape(-1, logits.size(-1)), x[:, ls + 1:].reshape(-1), reduction="none").cpu()
            out.append(nll)
        set_lora_enabled(lora_wrappers, True)
        ctx["base_ffn_mode"] = "true"
        return out

    base_ew = get_base_nlls(enwiki_eval)
    base_pop = get_base_nlls(popqa_eval)
    base_tqa = get_base_nlls(triviaqa_eval)

    base_anc_lp = []
    with torch.no_grad():
        set_lora_enabled(lora_wrappers, False)
        ctx["mode"] = "disabled"
        ctx["base_ffn_mode"] = "disabled"
        for it in anchor_eval:
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            lp = F.log_softmax(model(input_ids=x, use_cache=False).logits.float(), dim=-1).cpu()
            base_anc_lp.append((lp.exp(), lp))
        set_lora_enabled(lora_wrappers, True)
        ctx["base_ffn_mode"] = "true"

    @torch.no_grad()
    def eval_nll_suite(items: list[dict], base_nlls: list[torch.Tensor], mode: str, *, collect_tokens: bool = False):
        tot_nll = tot_base = hi_nll = hi_base = 0.0
        tot_tok = hi_tok = 0
        doc_nlls = []
        tok_recs = []
        for di, (it, bn) in enumerate(zip(items, base_nlls)):
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            rd = {"r0": it["r0"][None], "r1": it["r1"][None]}
            need_s = mode in ("shuffled", "dose_matched_sham") and (not is_ffn)
            if need_s:
                rd["r0_s"] = it["r0_s"][None]
                rd["r1_s"] = it["r1_s"][None]
            fill_ctx(rd, mode=mode, tau=args.tau_final, need_shuf=need_s)
            logits = model(input_ids=x, use_cache=False).logits.float()
            ls = it["loss_start"]
            tn = F.cross_entropy(logits[:, ls:-1].reshape(-1, logits.size(-1)), x[:, ls + 1:].reshape(-1), reduction="none").cpu()
            tot_nll += float(tn.sum().item())
            tot_base += float(bn.sum().item())
            tot_tok += int(tn.numel())
            doc_nlls.append(float(tn.mean().item()))
            hmask = bn > 4.0
            if hmask.any():
                hi_nll += float(tn[hmask].sum().item())
                hi_base += float(bn[hmask].sum().item())
                hi_tok += int(hmask.sum().item())
            if collect_tokens:
                ids_l = it["ids"].tolist()
                for rel_i in range(len(tn)):
                    pos = ls + rel_i
                    tok_recs.append({
                        "doc_i": di, "pos": pos,
                        "nll": float(tn[rel_i].item()),
                        "base_nll": float(bn[rel_i].item()),
                        "ctx": rec_tok.decode(ids_l[max(0, pos - 4): pos + 1]),
                        "tgt": rec_tok.decode([ids_l[pos + 1]]),
                    })
        return {
            "mode": mode,
            "n_tokens": tot_tok,
            "base_nll": round(tot_base / max(1, tot_tok), 5),
            "mean_nll": round(tot_nll / max(1, tot_tok), 5),
            "delta_vs_base": round((tot_nll - tot_base) / max(1, tot_tok), 5),
            "hi_surprisal_tokens": hi_tok,
            "hi_base_nll": round(hi_base / max(1, hi_tok), 5) if hi_tok else None,
            "hi_mean_nll": round(hi_nll / max(1, hi_tok), 5) if hi_tok else None,
            "hi_delta_vs_base": round((hi_nll - hi_base) / max(1, hi_tok), 5) if hi_tok else None,
        }, doc_nlls, tok_recs

    @torch.no_grad()
    def eval_anchor_kl(mode: str) -> float:
        ks = 0.0
        kt = 0
        for it, (bp, blp) in zip(anchor_eval, base_anc_lp):
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            rd = {"r0": it["r0"][None], "r1": it["r1"][None]}
            need_s = mode in ("shuffled", "dose_matched_sham") and (not is_ffn)
            if need_s:
                rd["r0_s"] = it["r0_s"][None]
                rd["r1_s"] = it["r1_s"][None]
            fill_ctx(rd, mode=mode, tau=args.tau_final, need_shuf=need_s)
            glp = F.log_softmax(model(input_ids=x, use_cache=False).logits.float(), dim=-1).cpu()
            ks += float((bp * (blp - glp)).sum(dim=-1).sum().item())
            kt += int(x.size(1))
        return round(ks / max(1, kt), 6)

    want_disabled = args.use_lora or has_frozen_ffn
    if is_ffn:
        eval_modes = ["true"] + (["disabled"] if want_disabled else [])
    elif is_gated:
        eval_modes = ["true", "shuffled", "dose_matched_sham"] + (["disabled"] if want_disabled else [])
    else:
        eval_modes = ["true", "shuffled"] + (["disabled"] if want_disabled else [])

    sham_key = "dose_matched_sham" if is_gated else "shuffled"
    ew_res, pop_nll, tqa_nll, anc_kls = {}, {}, {}, {}
    doc_by_mode, tok_by_mode = {}, {}
    for m in eval_modes:
        ew_res[m], doc_by_mode[m], tok_by_mode[m] = eval_nll_suite(enwiki_eval, base_ew, m, collect_tokens=(m in ("true", sham_key)))
        pop_nll[m], _, _ = eval_nll_suite(popqa_eval, base_pop, m)
        tqa_nll[m], _, _ = eval_nll_suite(triviaqa_eval, base_tqa, m)
        anc_kls[m] = eval_anchor_kl(m)

    paired_ew = None
    top_wins = []
    if "true" in doc_by_mode and sham_key in doc_by_mode:
        diffs = [a - b for a, b in zip(doc_by_mode["true"], doc_by_mode[sham_key])]
        md = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((d - md) ** 2 for d in diffs) / max(1, len(diffs) - 1))
        se = sd / math.sqrt(len(diffs))
        paired_ew = {
            "contrast": f"true - {sham_key}",
            "n_docs": len(diffs),
            "mean_dNLL": round(md, 6),
            "se": round(se, 6),
            "t_stat": round(md / max(1e-12, se), 3),
            "true_wins": sum(1 for d in diffs if d < 0),
            "sham_wins": sum(1 for d in diffs if d > 0),
        }
        pairs = []
        for a, b in zip(tok_by_mode["true"], tok_by_mode[sham_key]):
            if a["doc_i"] == b["doc_i"] and a["pos"] == b["pos"]:
                pairs.append({
                    "d_t_minus_s": round(a["nll"] - b["nll"], 3),
                    "d_t_minus_b": round(a["nll"] - a["base_nll"], 3),
                    "ctx": a["ctx"], "tgt": a["tgt"],
                })
        pairs.sort(key=lambda z: z["d_t_minus_s"])
        top_wins = pairs[:20]

    # Per-slot ablation on first 100 enwiki_eval docs for non-FFN arms
    slot_ablation: dict = {}
    if not is_ffn:
        for hdl in handles:
            hdl.remove()
        sub_ew = enwiki_eval[:100]
        sub_base = base_ew[:100]
        for label, active_layers in [(f"layer_{hook_layers[0]}_only", (hook_layers[0],)), (f"layer_{hook_layers[1]}_only", (hook_layers[1],)), ("both", hook_layers)]:
            sub_handles = []
            for li in active_layers:
                def mk_abl(layer_idx: int, rmod: torch.nn.Module):
                    def hk(_m, _inp, out):
                        is_t = isinstance(out, tuple)
                        h = out[0] if is_t else out
                        hn, _ = rmod(
                            h, ctx["v_true"].get(layer_idx),
                            k_true=ctx["k_true"].get(layer_idx),
                            v_shuf=ctx["v_shuf"].get(layer_idx),
                            k_shuf=ctx["k_shuf"].get(layer_idx),
                            mode=ctx["mode"], tau=args.tau_final, hard_deadzone=True, return_gate=True,
                        )
                        return (hn,) + out[1:] if is_t else hn
                    return hk
                sub_handles.append(layers[li].register_forward_hook(mk_abl(li, reader_map[li])))
            s_t, _, _ = eval_nll_suite(sub_ew, sub_base, "true")
            s_s, _, _ = eval_nll_suite(sub_ew, sub_base, sham_key)
            slot_ablation[label] = {
                "base_nll": s_t["base_nll"],
                "true_nll": s_t["mean_nll"],
                "sham_nll": s_s["mean_nll"],
                "true_minus_sham": round(s_t["mean_nll"] - s_s["mean_nll"], 5),
                "true_minus_base": s_t["delta_vs_base"],
            }
            for hdl in sub_handles:
                hdl.remove()
        for li, mod in reader_map.items():
            def make_hook_restore(layer_idx: int, rmod: torch.nn.Module):
                def hook(_m, _inp, out):
                    is_t = isinstance(out, tuple)
                    h = out[0] if is_t else out
                    h_new, g = rmod(
                        h, ctx["v_true"].get(layer_idx),
                        k_true=ctx["k_true"].get(layer_idx),
                        v_shuf=ctx["v_shuf"].get(layer_idx),
                        k_shuf=ctx["k_shuf"].get(layer_idx),
                        mode=ctx["mode"], tau=ctx["tau"], hard_deadzone=ctx["hard_deadzone"], return_gate=True,
                    )
                    ctx["gates"].append(g)
                    return (h_new,) + out[1:] if is_t else h_new
                return hook
            handles.append(layers[li].register_forward_hook(make_hook_restore(li, mod)))
        print(f"[{tag}] slot_ablation={json.dumps(slot_ablation)}", flush=True)

    # Greedy generative QA eval
    qa_gen_summary = {}
    if not args.skip_qa_gen:
        gen_recs_by_mode: dict[str, dict[str, list[dict]]] = {"popqa": {}, "triviaqa": {}}
        for m in eval_modes:
            p_acc, p_recs = generate_qa_greedy(
                model, rec_tok, bridge, table, donor_mats, popqa_eval, ctx,
                slot_for_layer=slot_for_layer,
                mode=m, tau=args.tau_final, device=device, need_engram=(not is_ffn and m != "disabled"),
            )
            t_acc, t_recs = generate_qa_greedy(
                model, rec_tok, bridge, table, donor_mats, triviaqa_eval, ctx,
                slot_for_layer=slot_for_layer,
                mode=m, tau=args.tau_final, device=device, need_engram=(not is_ffn and m != "disabled"),
            )
            gen_recs_by_mode["popqa"][m] = p_recs
            gen_recs_by_mode["triviaqa"][m] = t_recs
            (out_dir / f"popqa_gen_{m}.jsonl").write_text("\n".join(json.dumps(r) for r in p_recs) + "\n", encoding="utf-8")
            (out_dir / f"triviaqa_gen_{m}.jsonl").write_text("\n".join(json.dumps(r) for r in t_recs) + "\n", encoding="utf-8")
            qa_gen_summary[m] = {"popqa_acc": round(p_acc, 4), "triviaqa_acc": round(t_acc, 4)}
            if base_qa is not None:
                qa_gen_summary[m]["popqa_vs_base"] = mcnemar_counts(p_recs, base_qa["popqa_recs"])
                qa_gen_summary[m]["triviaqa_vs_base"] = mcnemar_counts(t_recs, base_qa["triviaqa_recs"])
        if sham_key in gen_recs_by_mode["popqa"]:
            qa_gen_summary["true_vs_sham_popqa"] = mcnemar_counts(gen_recs_by_mode["popqa"]["true"], gen_recs_by_mode["popqa"][sham_key])
            qa_gen_summary["true_vs_sham_triviaqa"] = mcnemar_counts(gen_recs_by_mode["triviaqa"]["true"], gen_recs_by_mode["triviaqa"][sham_key])

    summary = {
        "tag": tag,
        "arm": args.arm,
        "use_lora": args.use_lora,
        "match_gated": args.match_gated,
        "hooks": slot_for_layer,
        "layer_out_scales": active_out_scales,
        "resume_readers_from": args.resume_readers_from,
        "n_reader_params": n_reader_params,
        "n_lora_params": n_lora_params,
        "steps": args.steps,
        "tokens_seen": args.steps * args.micro_batch * args.grad_accum * args.max_len,
        "lambda_kl": args.lambda_kl,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "anchor_kl": anc_kls,
        "enwiki_eval": ew_res,
        "paired_enwiki": paired_ew,
        "slot_ablation": slot_ablation,
        "popqa_nll": pop_nll,
        "triviaqa_nll": tqa_nll,
        "qa_gen": qa_gen_summary,
        "top_20_enwiki_wins_true_vs_sham": top_wins,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{tag}] DONE summary={json.dumps(summary)}", flush=True)
    table.close()


if __name__ == "__main__":
    main()
