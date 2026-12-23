"""Phase A Step 3: Sealed Eval Vault Base baseline + Multi-Domain Donor Headroom Probe.

Modes:
  --run-base-eval    Evaluate frozen FP16 Qwen3.5-4B on sealed prose (EN, ZH, PMC, Tech),
                     measure per-layer residual RMS (incl. L22), verify KV-cache greedy parity,
                     and evaluate greedy QA on PopQA-1000 (deciles 1..10), TriviaQA-1000,
                     EntityQuestions-1000, and SimpleQA.
  --run-donor-probe  Measure DeepSeek-V4.1 donor Engram SNR (L1 & L14), logit-lens examples,
                     and 0-step zero-shot aligned injection TRUE - PERM_SHAM across L2, L10, L22
                     for EN, ZH, PMC, Tech (plus PopQA bottom-3 deciles and OOD nonce SNR).

Strictly Volta-safe (FP16 frozen backbone + FP16 donor W_V + FP32 norms/metrics).
Never modifies or trains on sealed eval data.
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

QA_SYSTEM_PROMPT = "Answer with only the short entity or name, no extra words."
RMS_LAYERS = [2, 7, 10, 11, 14, 15, 18, 22, 23, 27, 30]
OOD_NONCES = [
    "zxqjvkpw mtrbfhld",
    "qqq99182 zzz00471",
    "blyfkrtn xomqvzpw",
    "kjhgfdsa poiuytre",
    "vbnmzxas qwertypl",
    "19482736 58392014",
    "xprtlkmn dfghjkqw",
    "znqmwpkl rtyuiopa",
    "gfbvxczs lkjhgfda",
    "plmoknij buhvygct",
    "tgbnhyuj mkilopzx",
    "qazwsxed crfvtgby",
    "wertyuio asdfghjk",
    "mnbvcxzl kjhgpoui",
    "fghrtyvb nmjuiklo",
    "99887766 55443322",
    "aaabbbcc dddeeeff",
    "zzxxccvv bbnnmmll",
    "xjvkwpqt mznbrylc",
    "hklqwzpm trxbvngd",
]


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(model).__name__}")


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


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def decode_greedy_nocache(model, rec_tok, prefix_ids: list[int], max_new_tokens: int, device: torch.device) -> tuple[list[int], str]:
    eos_id = rec_tok.eos_token_id
    nl_ids = set(rec_tok.encode("\n", add_special_tokens=False))
    ids = list(prefix_ids)
    p_len = len(ids)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(input_ids=x, use_cache=False).logits
            nxt = int(logits[0, -1].argmax().item())
            if eos_id is not None and nxt == eos_id:
                break
            ids.append(nxt)
            if nxt in nl_ids:
                break
    gen_ids = ids[p_len:]
    return gen_ids, rec_tok.decode(gen_ids, skip_special_tokens=True).strip()


def decode_greedy_cache_b1(model, rec_tok, prefix_ids: list[int], max_new_tokens: int, device: torch.device) -> tuple[list[int], str]:
    eos_id = rec_tok.eos_token_id
    nl_ids = set(rec_tok.encode("\n", add_special_tokens=False))
    x = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=(rec_tok.pad_token_id if rec_tok.pad_token_id is not None else eos_id),
            eos_token_id=eos_id,
        )
    raw = out[0, len(prefix_ids):].tolist()
    gen_ids = []
    for tid in raw:
        if eos_id is not None and tid == eos_id:
            break
        gen_ids.append(tid)
        if tid in nl_ids:
            break
    return gen_ids, rec_tok.decode(gen_ids, skip_special_tokens=True).strip()


def decode_greedy_cache_batch(
    model, rec_tok, prefix_ids_list: list[list[int]], max_new_tokens: int, batch_size: int, device: torch.device
) -> list[tuple[list[int], str]]:
    eos_id = rec_tok.eos_token_id
    pad_id = rec_tok.pad_token_id if rec_tok.pad_token_id is not None else (eos_id or 0)
    nl_ids = set(rec_tok.encode("\n", add_special_tokens=False))
    results: list[tuple[list[int], str]] = []
    for i in range(0, len(prefix_ids_list), batch_size):
        chunk = prefix_ids_list[i: i + batch_size]
        max_len = max(len(c) for c in chunk)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for bi, seq in enumerate(chunk):
            inp[bi, max_len - len(seq):] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[bi, max_len - len(seq):] = 1
        with torch.no_grad():
            out = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        for bi in range(len(chunk)):
            raw = out[bi, max_len:].tolist()
            gen_ids = []
            for tid in raw:
                if eos_id is not None and tid == eos_id:
                    break
                gen_ids.append(tid)
                if tid in nl_ids:
                    break
            results.append((gen_ids, rec_tok.decode(gen_ids, skip_special_tokens=True).strip()))
    return results


def run_base_eval(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_dir = pathlib.Path(args.df_dir)

    print(f"[base_eval] Loading FP16 Qwen3.5-4B from {args.model_dir} ...", flush=True)
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device)
    model.eval()
    layers = get_decoder_layers(model)

    # 1. Sealed prose NLL + high-surprisal (>4.0) NLL + per-layer RMS on first 50 EN docs
    prose_files = {
        "enwiki_clean_1k": df_dir / "sealed_prose" / "enwiki_clean_1k.jsonl.gz",
        "zhwiki_clean_500": df_dir / "sealed_prose" / "zhwiki_clean_500.jsonl.gz",
        "pubmed_eval_500": df_dir / "sealed_prose" / "pubmed_eval_500.jsonl.gz",
        "tech_docs_eval_500": df_dir / "sealed_prose" / "tech_docs_eval_500.jsonl.gz",
    }
    prose_summary: dict = {}
    layer_rms_sum = {li: 0.0 for li in RMS_LAYERS}
    layer_rms_cnt = {li: 0 for li in RMS_LAYERS}

    for name, fpath in prose_files.items():
        rows = load_jsonl_any(fpath)
        handles = []
        if name == "enwiki_clean_1k":
            for li in RMS_LAYERS:
                def mk_rms(idx: int):
                    def hk(_m, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        layer_rms_sum[idx] += float(h.float().pow(2).mean(dim=-1).sqrt().mean().item())
                        layer_rms_cnt[idx] += 1
                    return hk
                handles.append(layers[li].register_forward_hook(mk_rms(li)))

        tot_nll = 0.0
        tot_tok = 0
        hi_nll = 0.0
        hi_tok = 0
        used_docs = 0
        with torch.no_grad():
            for di, r in enumerate(rows):
                ids = rec_tok.encode(r["text"], add_special_tokens=False)[: args.max_len]
                if len(ids) < 16:
                    continue
                if name == "enwiki_clean_1k" and di == 50 and handles:
                    for hdl in handles:
                        hdl.remove()
                    handles = []
                x = torch.tensor([ids], dtype=torch.long, device=device)
                logits = model(input_ids=x, use_cache=False).logits.float()
                tn = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none")
                tot_nll += float(tn.sum().item())
                tot_tok += int(tn.numel())
                hm = tn > 4.0
                if hm.any():
                    hi_nll += float(tn[hm].sum().item())
                    hi_tok += int(hm.sum().item())
                used_docs += 1
        for hdl in handles:
            hdl.remove()
        prose_summary[name] = {
            "docs": used_docs,
            "n_tokens": tot_tok,
            "base_nll": round(tot_nll / max(1, tot_tok), 5),
            "hi_surprisal_tokens": hi_tok,
            "hi_surprisal_frac": round(hi_tok / max(1, tot_tok), 4),
            "hi_base_nll": round(hi_nll / max(1, hi_tok), 5) if hi_tok else None,
        }
        print(f"[base_eval] prose {name}: {prose_summary[name]}", flush=True)

    layer_rms = {str(li): round(layer_rms_sum[li] / max(1, layer_rms_cnt[li]), 4) for li in RMS_LAYERS}
    print(f"[base_eval] layer_rms={layer_rms}", flush=True)

    # 2. KV-cache greedy parity check on first 20 PopQA items
    popqa_rows = load_jsonl_any(df_dir / "sealed_qa" / "popqa-1000.jsonl")
    parity_prefixes = [rec_tok.encode(format_qa_prefix(rec_tok, r["question"]), add_special_tokens=False) for r in popqa_rows[:20]]
    ref_out = [decode_greedy_nocache(model, rec_tok, p, 16, device) for p in parity_prefixes]
    t_b1 = time.perf_counter()
    c1_out = [decode_greedy_cache_b1(model, rec_tok, p, 16, device) for p in parity_prefixes]
    dt_b1 = time.perf_counter() - t_b1
    t_b16 = time.perf_counter()
    cb_out = decode_greedy_cache_batch(model, rec_tok, parity_prefixes, 16, 16, device)
    dt_b16 = time.perf_counter() - t_b16

    exact_b1 = sum(1 for a, b in zip(ref_out, c1_out) if a[0] == b[0])
    exact_b16 = sum(1 for a, b in zip(ref_out, cb_out) if a[0] == b[0])
    text_b16 = sum(1 for a, b in zip(ref_out, cb_out) if a[1] == b[1])
    if exact_b16 == 20:
        decode_mode = "cache_b16"
    elif exact_b1 == 20:
        decode_mode = "cache_b1"
    else:
        decode_mode = "nocache_b1"
    parity_info = {
        "n_items": 20,
        "cache_b1_exact_tok": exact_b1,
        "cache_b1_elapsed_s": round(dt_b1, 2),
        "cache_b16_exact_tok": exact_b16,
        "cache_b16_exact_text": text_b16,
        "cache_b16_elapsed_s": round(dt_b16, 2),
        "selected_mode": decode_mode,
    }
    print(f"[base_eval] KV-cache parity: {parity_info}", flush=True)

    # 3. Full sealed greedy QA eval
    qa_sets = [
        ("popqa-1000", popqa_rows),
        ("triviaqa-1000", load_jsonl_any(df_dir / "sealed_qa" / "triviaqa-1000.jsonl")),
        ("entityquestions-1000", load_jsonl_any(df_dir / "sealed_qa" / "entityquestions-1000.jsonl")),
        ("simpleqa-1000", load_jsonl_any(df_dir / "sealed_qa" / "simpleqa-full.jsonl")[: args.simpleqa_limit]),
    ]
    qa_summary: dict = {}
    for qname, qrows in qa_sets:
        tq0 = time.perf_counter()
        prefixes = [rec_tok.encode(format_qa_prefix(rec_tok, r["question"]), add_special_tokens=False) for r in qrows]
        if decode_mode == "cache_b16":
            preds = decode_greedy_cache_batch(model, rec_tok, prefixes, 16, 16, device)
        elif decode_mode == "cache_b1":
            preds = [decode_greedy_cache_b1(model, rec_tok, p, 16, device) for p in prefixes]
        else:
            preds = [decode_greedy_nocache(model, rec_tok, p, 16, device) for p in prefixes]
        correct = 0
        dec_ok: dict[int, int] = defaultdict(int)
        dec_n: dict[int, int] = defaultdict(int)
        recs = []
        for r, (_gids, ptxt) in zip(qrows, preds):
            ok = answer_matches(ptxt, r["answers"])
            correct += int(ok)
            rec = {"id": r.get("id"), "question": r["question"], "gold": r["answers"][:3], "pred": ptxt, "correct": ok}
            if "popularity_decile" in r:
                d = int(r["popularity_decile"])
                dec_ok[d] += int(ok)
                dec_n[d] += 1
                rec["popularity_decile"] = d
            recs.append(rec)
        pred_path = out_dir / f"{qname}_base_preds.jsonl"
        pred_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n", encoding="utf-8")
        entry = {
            "n": len(qrows),
            "correct": correct,
            "acc": round(correct / max(1, len(qrows)), 4),
            "elapsed_s": round(time.perf_counter() - tq0, 2),
        }
        if dec_n:
            entry["by_popularity_decile"] = {
                str(d): {"n": dec_n[d], "correct": dec_ok[d], "acc": round(dec_ok[d] / max(1, dec_n[d]), 4)}
                for d in sorted(dec_n.keys())
            }
        qa_summary[qname] = entry
        print(f"[base_eval] QA {qname}: {entry}", flush=True)

    out = {
        "model_dir": args.model_dir,
        "max_len": args.max_len,
        "layer_rms": layer_rms,
        "prose": prose_summary,
        "kv_cache_parity": parity_info,
        "qa": qa_summary,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = out_dir / "base_sealed_eval.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[base_eval] DONE -> {out_path} ({out['elapsed_s']:.1f}s)", flush=True)


def run_donor_probe(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_dir = pathlib.Path(args.df_dir)
    donor_dir = pathlib.Path(args.donor_dir)

    meta = load_ds41_engram_meta(args.meta_json)
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
    bridge = DS41CrossTokenizerBridge(
        recipient_tokenizer=rec_tok,
        donor_tokenizer=don_tok,
        meta_json_path=args.meta_json,
        token_map_bin_path=args.token_map_bin,
        window_tokens=8,
    )
    table = EngramMmapTable(
        args.engram_file,
        data_offset=int(meta["engram_data_offset"]),
        num_rows=int(meta["engram_ne1"]),
        head_dim=int(meta["ple_head_dim"]),
    )

    print("[donor_probe] Loading donor W_V, embed, head, norm, v_means, W_align_lex ...", flush=True)
    w_v1 = torch.from_numpy(np.load(donor_dir / "l1_w_v_f16.npy")).to(device=device, dtype=torch.float16)
    w_v14 = torch.from_numpy(np.load(donor_dir / "l14_w_v_f16.npy")).to(device=device, dtype=torch.float16)
    ds_emb = F.normalize(torch.from_numpy(np.load(donor_dir / "ds41_embed_f16.npy")).to(device=device, dtype=torch.float16).float(), dim=-1)
    ds_head = torch.from_numpy(np.load(donor_dir / "ds41_head_f16.npy")).to(device=device, dtype=torch.float16)
    ds_norm = torch.from_numpy(np.load(donor_dir / "ds41_norm_f32.npy")).to(device=device, dtype=torch.float32)
    vm_ckpt = torch.load(donor_dir / "v_means.pt", map_location="cpu", weights_only=False)
    v1_mean = vm_ckpt["v1_mean"].to(device=device, dtype=torch.float32)
    v14_mean = vm_ckpt["v14_mean"].to(device=device, dtype=torch.float32)
    wa_ckpt = torch.load(donor_dir / "W_align_lex.pt", map_location="cpu", weights_only=False)
    w_align_lex = wa_ckpt["W_align_lex"].to(device=device, dtype=torch.float32)
    w_align_embed = wa_ckpt["W_align_embed"].to(device=device, dtype=torch.float32)

    def top_tokens(vec: torch.Tensor, k: int = 5) -> tuple[list[str], list[str]]:
        vc = F.normalize(vec.float(), dim=-1)
        sim_e = vc @ ds_emb.T
        emb_toks = [don_tok.decode([i]) for i in sim_e.topk(k).indices.tolist()]
        vn = (rms_norm(vec) * ds_norm).to(torch.float16)
        head_toks = [don_tok.decode([i]) for i in (vn @ ds_head.T).float().topk(k).indices.tolist()]
        return emb_toks, head_toks

    domain_texts: dict[str, list[str]] = {
        "enwiki": [r["text"] for r in load_jsonl_any(df_dir / "sealed_prose" / "enwiki_clean_1k.jsonl.gz")[:100]],
        "zhwiki": [r["text"] for r in load_jsonl_any(df_dir / "sealed_prose" / "zhwiki_clean_500.jsonl.gz")[:100]],
        "pubmed": [r["text"] for r in load_jsonl_any(df_dir / "sealed_prose" / "pubmed_eval_500.jsonl.gz")[:100]],
        "tech_docs": [r["text"] for r in load_jsonl_any(df_dir / "sealed_prose" / "tech_docs_eval_500.jsonl.gz")[:100]],
        "popqa_bottom3": [
            r["question"] for r in load_jsonl_any(df_dir / "sealed_qa" / "popqa-1000.jsonl")
            if int(r.get("popularity_decile", 0)) >= 8
        ][:100],
        "ood_nonce": list(OOD_NONCES),
    }

    snr_summary: dict = {}
    lens_examples: dict = {}
    for dname, texts in domain_texts.items():
        stats = {}
        for slot, tag, wv, vm in [(0, "l1", w_v1, v1_mean), (1, "l14", w_v14, v14_mean)]:
            nt_sum = ns_sum = ct_sum = cs_sum = 0.0
            n_tok = 0
            for txt in texts:
                ids = rec_tok.encode(txt, add_special_tokens=False)[: args.max_len]
                if len(ids) < 2:
                    continue
                rt = bridge.hash_sequence(ids, slot=slot, shuffled=False)
                rs = bridge.hash_sequence(ids, slot=slot, shuffled=True, shuffle_seed=142)
                et = torch.from_numpy(table.fetch_rows_batch(rt).reshape(len(ids), -1)).to(device=device, dtype=torch.float16)
                es = torch.from_numpy(table.fetch_rows_batch(rs).reshape(len(ids), -1)).to(device=device, dtype=torch.float16)
                vt = (et @ wv.T).float()
                vs = (es @ wv.T).float()
                nt_sum += float(vt.norm(dim=-1).sum().item())
                ns_sum += float(vs.norm(dim=-1).sum().item())
                ct_sum += float((vt - vm).norm(dim=-1).sum().item())
                cs_sum += float((vs - vm).norm(dim=-1).sum().item())
                n_tok += len(ids)
            stats[tag] = {
                "n_tokens": n_tok,
                "mean_norm_true": round(nt_sum / max(1, n_tok), 4),
                "mean_norm_shuf": round(ns_sum / max(1, n_tok), 4),
                "norm_ratio": round(nt_sum / max(1e-8, ns_sum), 4),
                "mean_centered_norm_true": round(ct_sum / max(1, n_tok), 4),
                "mean_centered_norm_shuf": round(cs_sum / max(1, n_tok), 4),
            }
        snr_summary[dname] = stats
        # 5 qualitative logit-lens examples per domain (last content token of short excerpt)
        exs = []
        for txt in texts[:5]:
            ids = rec_tok.encode(txt, add_special_tokens=False)[:24]
            if len(ids) < 2:
                continue
            r14 = bridge.hash_sequence(ids, slot=1, shuffled=False)
            e14 = torch.from_numpy(table.fetch_rows_batch(r14[-1:]).reshape(1, -1)).to(device=device, dtype=torch.float16)
            v14 = (e14 @ w_v14.T).float()[0]
            emb_t, head_t = top_tokens(v14 - v14_mean, k=5)
            exs.append({
                "excerpt": rec_tok.decode(ids[-8:]),
                "l14_embed_nn": emb_t,
                "l14_head_top": head_t,
            })
        lens_examples[dname] = exs
        print(f"[donor_probe] SNR {dname}: {stats}", flush=True)

    # Free donor embed/head before loading Qwen3.5-4B for 0-step aligned injection probe
    del ds_emb, ds_head, ds_norm
    torch.cuda.empty_cache()

    print(f"[donor_probe] Loading FP16 Qwen3.5-4B for 0-step L2/L10/L22 TRUE vs PERM_SHAM sweep ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device)
    model.eval()
    layers = get_decoder_layers(model)

    sweep_domains = ["enwiki", "zhwiki", "pubmed", "tech_docs"]
    sweep_plan = [("l1", 0, 2, w_v1, v1_mean, w_align_embed), ("l14", 1, 10, w_v14, v14_mean, w_align_lex), ("l14", 1, 22, w_v14, v14_mean, w_align_lex)]
    sweep_results: dict = {}

    for dname in sweep_domains:
        texts = domain_texts[dname][:50]
        items = []
        for txt in texts:
            ids = rec_tok.encode(txt, add_special_tokens=False)[: args.max_len]
            if len(ids) < 16:
                continue
            items.append({
                "ids": ids,
                "r0": bridge.hash_sequence(ids, slot=0, shuffled=False),
                "r1": bridge.hash_sequence(ids, slot=1, shuffled=False),
            })
        n_d = len(items)
        # Base NLL + layer RMS
        rms_layers = [2, 10, 22]
        rms_sum = {li: 0.0 for li in rms_layers}
        rms_cnt = {li: 0 for li in rms_layers}
        r_hdls = []
        for li in rms_layers:
            def mk_r(idx: int):
                def hk(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    rms_sum[idx] += float(h.float().pow(2).mean(dim=-1).sqrt().mean().item())
                    rms_cnt[idx] += 1
                return hk
            r_hdls.append(layers[li].register_forward_hook(mk_r(li)))
        base_nll_sum = 0.0
        tok_sum = 0
        with torch.no_grad():
            for it in items:
                x = torch.tensor([it["ids"]], dtype=torch.long, device=device)
                logits = model(input_ids=x, use_cache=False).logits.float()
                base_nll_sum += float(F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item())
                tok_sum += int(x.size(1) - 1)
        for hdl in r_hdls:
            hdl.remove()
        base_nll = base_nll_sum / max(1, tok_sum)
        d_rms = {li: rms_sum[li] / max(1, rms_cnt[li]) for li in rms_layers}

        dom_entries = []
        for tag, slot, li, wv, vm, wa in sweep_plan:
            alpha = args.alpha_frac * d_rms[li]
            # Precompute donor vectors on CPU for clean cross-doc permutation
            rkey = f"r{slot}"
            v_list = []
            for it in items:
                e = torch.from_numpy(table.fetch_rows_batch(it[rkey]).reshape(len(it["ids"]), -1)).to(device=device, dtype=torch.float16)
                vd = (e @ wv.T).float()
                v_list.append((rms_norm(vd - vm) @ wa).cpu())
            # Exact post-RMS zero-mean centering of projected delta for clean zero-shot comparison
            cur_v: dict[str, torch.Tensor | None] = {"v": None}

            def hook(_m, _inp, out):
                is_t = isinstance(out, tuple)
                h = out[0] if is_t else out
                h_new = (h.float() + cur_v["v"]).to(h.dtype)
                return (h_new,) + out[1:] if is_t else h_new

            hdl = layers[li].register_forward_hook(hook)
            res = {"donor_slot": tag, "inject_layer": li, "layer_rms": round(d_rms[li], 4), "alpha": round(alpha, 5)}
            for mode in ("true", "perm_sham"):
                ns = 0.0
                ts = 0
                with torch.no_grad():
                    for i, it in enumerate(items):
                        x = torch.tensor([it["ids"]], dtype=torch.long, device=device)
                        if mode == "true":
                            vv = v_list[i]
                        else:
                            j = (i + n_d // 2) % n_d
                            src = v_list[j]
                            tlen = len(it["ids"])
                            if src.size(0) >= tlen:
                                vv = src[:tlen]
                            else:
                                reps = (tlen + src.size(0) - 1) // src.size(0)
                                vv = src.repeat(reps, 1)[:tlen]
                        cur_v["v"] = (alpha * rms_norm(vv.to(device))).unsqueeze(0)
                        logits = model(input_ids=x, use_cache=False).logits.float()
                        ns += float(F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item())
                        ts += int(x.size(1) - 1)
                res[f"nll_{mode}"] = round(ns / max(1, ts), 5)
            hdl.remove()
            res["base_nll"] = round(base_nll, 5)
            res["true_minus_perm_sham"] = round(res["nll_true"] - res["nll_perm_sham"], 5)
            res["true_minus_base"] = round(res["nll_true"] - base_nll, 5)
            dom_entries.append(res)
            print(f"[donor_probe] 0-step {dname} {tag}@L{li}: base={base_nll:.5f} true={res['nll_true']:.5f} perm={res['nll_perm_sham']:.5f} t-p={res['true_minus_perm_sham']:+.5f}", flush=True)
        sweep_results[dname] = dom_entries

    out = {
        "alpha_frac": args.alpha_frac,
        "snr_by_domain": snr_summary,
        "zero_shot_l2_l10_l22_perm_sham": sweep_results,
        "logit_lens_examples": lens_examples,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = out_dir / "donor_multidomain_probe.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[donor_probe] DONE -> {out_path} ({out['elapsed_s']:.1f}s)", flush=True)
    table.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/ces/nemosand/models/Qwen3.5-4B")
    ap.add_argument("--donor-tok-id", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--donor-dir", default="/home/ces/nemosand/data/ds41_donor_weights")
    ap.add_argument("--df-dir", default="/home/ces/nemosand/data/df_v1")
    ap.add_argument("--engram-file", default="/home/ces/nemosand/data/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file")
    ap.add_argument("--meta-json", default="/home/ces/nemosand/NemoSand/data/ds41_engram_meta.json")
    ap.add_argument("--token-map-bin", default="/home/ces/nemosand/NemoSand/data/ds41_token_map.bin")
    ap.add_argument("--out-dir", default="/home/ces/nemosand/NemoSand/results/phase_a_headroom")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--alpha-frac", type=float, default=0.03)
    ap.add_argument("--simpleqa-limit", type=int, default=1000)
    ap.add_argument("--run-base-eval", action="store_true")
    ap.add_argument("--run-donor-probe", action="store_true")
    args = ap.parse_args()
    if args.run_base_eval:
        run_base_eval(args)
    if args.run_donor_probe:
        run_donor_probe(args)


if __name__ == "__main__":
    main()
