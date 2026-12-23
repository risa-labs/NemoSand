"""Track 2a: End-to-end 2-layer sparse-sentinel KL-held reader training on frozen Qwen3.5-4B.

Strictly Volta-safe (FP16 backbone + FP32 readers/norms/gates/loss; NO BF16).
Key design points:
  - Uses ``use_cache=False`` on every forward pass.
  - Supports optional ``"prefix"`` field in JSONL rows -> CE loss masked to answer tokens only.
  - Pre-hashes all train/eval/anchor sequences ONCE upfront into compact int64 row-ID arrays.
  - Trains with ``hard_deadzone=True`` and ``tau`` annealed smoothly from ``0.0 -> tau_final``
    over the first 60% of steps, matching the exact eval regime.
  - Reports held-out clean Wikipedia NLL (with top-15 fired token audit), TriviaQA answer NLL,
    PopQA answer NLL, fired vs silent NLL deltas, and active-mode anchor KL(p_base || p_graft).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from engram_graft.q8_mmap import EngramMmapTable
from engram_graft.torch_bridge import DS41CrossTokenizerBridge, load_ds41_engram_meta
from engram_graft.torch_reader import FFNOnlyControl, GatedEngramReader, UngatedLinearEngramReader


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


def fetch_slot_tensor(table: EngramMmapTable, rids: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = table.fetch_rows_batch(rids)
    flat = arr.reshape(1, rids.shape[0], -1)
    return torch.from_numpy(flat).to(device=device, dtype=torch.float32, non_blocking=True)


def build_reader_hooks(layers: torch.nn.ModuleList, readers: dict[int, torch.nn.Module], ctx: dict) -> list:
    handles = []
    for layer_idx, reader in readers.items():
        def make_hook(li: int, mod: torch.nn.Module):
            def hook(_module, _inp, output):
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output
                e_t = ctx["e_true"].get(li)
                e_s = ctx["e_shuf"].get(li)
                h_new, g = mod(
                    h,
                    e_t,
                    e_shuf=e_s,
                    mode=ctx["mode"],
                    tau=ctx["tau"],
                    hard_deadzone=ctx["hard_deadzone"],
                    return_gate=True,
                )
                ctx["gates"].append(g)
                if is_tuple:
                    return (h_new,) + output[1:]
                return h_new
            return hook
        handles.append(layers[layer_idx].register_forward_hook(make_hook(layer_idx, reader)))
    return handles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--donor-tok-id", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--engram-file", required=True)
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--token-map-bin", required=True)
    ap.add_argument("--factual-train-jsonl", required=True)
    ap.add_argument("--wiki-eval-jsonl", required=True)
    ap.add_argument("--triviaqa-eval-jsonl", default="")
    ap.add_argument("--popqa-eval-jsonl", default="")
    ap.add_argument("--anchor-train-jsonl", required=True)
    ap.add_argument("--anchor-eval-jsonl", required=True)
    ap.add_argument("--arm", choices=["l1_only", "l14_only", "l1_plus_l14", "trained_shuffled", "ffn_only"], required=True)
    ap.add_argument("--reader-type", choices=["gated", "ungated_linear", "ffn_only"], default="gated")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lambda-kl", type=float, default=10.0)
    ap.add_argument("--lambda-sp", type=float, default=0.02)
    ap.add_argument("--d-mid", type=int, default=512)
    ap.add_argument("--tau-final", type=float, default=0.20)
    ap.add_argument("--init-bias", type=float, default=-0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    meta = load_ds41_engram_meta(args.meta_json)
    d_eng = int(meta["n_cols_per_layer"]) * int(meta["ple_head_dim"])

    print(f"[{args.arm}] Loading tokenizer & frozen FP16 backbone from {args.model_dir}", flush=True)
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    layers = get_decoder_layers(model)
    n_layers = len(layers)
    d_model = get_hidden_size(model)
    il_0 = 1
    il_1 = max(2, round(14.0 / 61.0 * n_layers))
    print(f"[{args.arm}] n_layers={n_layers} d_model={d_model} d_eng={d_eng} hooks=({il_0}, {il_1})", flush=True)

    slot_for_layer: dict[int, int] = {}
    if args.arm == "l1_only":
        slot_for_layer[il_0] = 0
    elif args.arm == "l14_only":
        slot_for_layer[il_1] = 1
    else:
        slot_for_layer[il_0] = 0
        slot_for_layer[il_1] = 1

    readers = torch.nn.ModuleDict()
    reader_map: dict[int, torch.nn.Module] = {}
    is_ffn_ctrl = (args.arm == "ffn_only" or args.reader_type == "ffn_only")
    if is_ffn_ctrl:
        ref = UngatedLinearEngramReader(d_model=d_model, d_eng=d_eng, rank=args.d_mid) if args.arm != "ffn_only" else GatedEngramReader(d_model=d_model, d_eng=d_eng, d_gate=256, d_mid=args.d_mid, tau=args.tau_final, init_bias=args.init_bias)
        target_p = sum(p.numel() for p in ref.parameters())
        del ref
        for li in slot_for_layer:
            mod = FFNOnlyControl(d_model=d_model, target_params=target_p).to(device=device, dtype=torch.float32)
            readers[str(li)] = mod
            reader_map[li] = mod
    else:
        for li in slot_for_layer:
            if args.reader_type == "ungated_linear":
                mod = UngatedLinearEngramReader(d_model=d_model, d_eng=d_eng, rank=args.d_mid).to(
                    device=device, dtype=torch.float32
                )
            else:
                mod = GatedEngramReader(
                    d_model=d_model, d_eng=d_eng, d_gate=256, d_mid=args.d_mid,
                    tau=args.tau_final, init_bias=args.init_bias,
                ).to(device=device, dtype=torch.float32)
            readers[str(li)] = mod
            reader_map[li] = mod

    n_train_params = sum(p.numel() for p in readers.parameters())
    print(f"[{args.arm}] Trainable reader params: {n_train_params:,}", flush=True)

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

    def load_rows(path: str) -> list[dict]:
        if not path:
            return []
        lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
        return [json.loads(l) for l in lines if l.strip()]

    train_shuf = args.arm == "trained_shuffled"

    def prehash_rows(rows: list[dict], *, need_shuf_eval: bool, min_len: int = 4) -> list[dict]:
        items: list[dict] = []
        for row in rows:
            ids = rec_tok.encode(row["text"], add_special_tokens=False)[: args.max_len]
            if len(ids) < min_len:
                continue
            loss_start = 0
            if "prefix" in row and row["prefix"]:
                p_ids = rec_tok.encode(row["prefix"], add_special_tokens=False)
                loss_start = max(0, min(len(ids) - 2, len(p_ids) - 1))
            r_main: dict[int, np.ndarray] = {}
            r_shuf: dict[int, np.ndarray] = {}
            if not is_ffn_ctrl:
                for li, sl in slot_for_layer.items():
                    r_main[li] = bridge.hash_sequence(ids, slot=sl, shuffled=train_shuf, shuffle_seed=args.seed)
                    if need_shuf_eval:
                        r_shuf[li] = bridge.hash_sequence(ids, slot=sl, shuffled=True, shuffle_seed=args.seed + 100)
            items.append({"ids": ids, "loss_start": loss_start, "r_main": r_main, "r_shuf": r_shuf})
        return items

    t_ph = time.perf_counter()
    fact_train_items = prehash_rows(load_rows(args.factual_train_jsonl), need_shuf_eval=False, min_len=6)
    wiki_eval_items = prehash_rows(load_rows(args.wiki_eval_jsonl), need_shuf_eval=True, min_len=16)
    tqa_eval_items = prehash_rows(load_rows(args.triviaqa_eval_jsonl), need_shuf_eval=True, min_len=4)
    popqa_eval_items = prehash_rows(load_rows(args.popqa_eval_jsonl), need_shuf_eval=True, min_len=4)
    anchor_train_items = prehash_rows(load_rows(args.anchor_train_jsonl), need_shuf_eval=False, min_len=16)
    anchor_eval_items = prehash_rows(load_rows(args.anchor_eval_jsonl), need_shuf_eval=True, min_len=16)
    print(
        f"[{args.arm}] Prehashed docs in {time.perf_counter() - t_ph:.1f}s: "
        f"fact_tr={len(fact_train_items)} wiki_ev={len(wiki_eval_items)} tqa_ev={len(tqa_eval_items)} "
        f"popqa_ev={len(popqa_eval_items)} anc_tr={len(anchor_train_items)} anc_ev={len(anchor_eval_items)}",
        flush=True,
    )

    def fetch_item_tensors(item: dict, *, need_shuf: bool = False):
        x = torch.tensor([item["ids"]], dtype=torch.long, device=device)
        e_true: dict[int, torch.Tensor] = {}
        e_shuf: dict[int, torch.Tensor] = {}
        if not is_ffn_ctrl:
            for li in slot_for_layer:
                e_true[li] = fetch_slot_tensor(table, item["r_main"][li], device)
                if need_shuf:
                    e_shuf[li] = fetch_slot_tensor(table, item["r_shuf"][li], device)
        return x, e_true, e_shuf

    ctx: dict = {"e_true": {}, "e_shuf": {}, "mode": "true", "tau": 0.0, "hard_deadzone": True, "gates": []}
    handles = build_reader_hooks(layers, reader_map, ctx)
    opt = torch.optim.AdamW(readers.parameters(), lr=args.lr, weight_decay=0.05)

    t_start = time.perf_counter()
    log_path = out_dir / "train_log.jsonl"
    warmup_steps = min(100, max(1, args.steps // 10))
    with log_path.open("w", encoding="utf-8") as log_fh:
        for step in range(1, args.steps + 1):
            frac = step / max(1, args.steps)
            if step <= warmup_steps:
                lr_now = args.lr * (step / warmup_steps)
            else:
                c_frac = (step - warmup_steps) / max(1, args.steps - warmup_steps)
                lr_now = args.lr * 0.5 * (1.0 + math.cos(math.pi * c_frac))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            tau_now = min(args.tau_final, args.tau_final * (frac / 0.6))

            f_item = fact_train_items[(step - 1) % len(fact_train_items)]
            a_item = anchor_train_items[(step - 1) % len(anchor_train_items)]
            xf, ef_t, _ = fetch_item_tensors(f_item)
            xa, ea_t, _ = fetch_item_tensors(a_item)

            opt.zero_grad(set_to_none=True)

            ctx.update({"e_true": ef_t, "e_shuf": {}, "mode": "true", "tau": tau_now, "hard_deadzone": True, "gates": []})
            logits_f = model(input_ids=xf, use_cache=False).logits.float()
            ls = f_item["loss_start"]
            loss_ce = F.cross_entropy(logits_f[:, ls:-1, :].reshape(-1, logits_f.size(-1)), xf[:, ls + 1:].reshape(-1))
            mean_g = torch.stack([g.mean() for g in ctx["gates"]]).mean() if ctx["gates"] else torch.tensor(0.0, device=device)

            with torch.no_grad():
                for hdl in handles:
                    hdl.remove()
                base_logits_a = model(input_ids=xa, use_cache=False).logits.float()
                base_logp_a = F.log_softmax(base_logits_a, dim=-1)
                base_p_a = base_logp_a.exp()
                handles = build_reader_hooks(layers, reader_map, ctx)

            ctx.update({"e_true": ea_t, "e_shuf": {}, "mode": "true", "tau": tau_now, "hard_deadzone": True, "gates": []})
            graft_logits_a = model(input_ids=xa, use_cache=False).logits.float()
            graft_logp_a = F.log_softmax(graft_logits_a, dim=-1)
            loss_kl = (base_p_a * (base_logp_a - graft_logp_a)).sum(dim=-1).mean()

            loss = loss_ce + args.lambda_kl * loss_kl + args.lambda_sp * mean_g
            loss.backward()
            torch.nn.utils.clip_grad_norm_(readers.parameters(), 1.0)
            opt.step()

            if step == 1 or step % 100 == 0 or step == args.steps:
                rec = {
                    "step": step,
                    "loss": round(float(loss.item()), 5),
                    "ce": round(float(loss_ce.item()), 5),
                    "kl": round(float(loss_kl.item()), 6),
                    "mean_g": round(float(mean_g.item()), 5),
                    "tau": round(tau_now, 4),
                    "lr": round(lr_now, 7),
                    "elapsed_s": round(time.perf_counter() - t_start, 2),
                }
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
                print(
                    f"[{args.arm}] step={step}/{args.steps} ce={rec['ce']:.4f} kl={rec['kl']:.5f} g={rec['mean_g']:.4f} tau={tau_now:.3f} t={rec['elapsed_s']:.1f}s",
                    flush=True,
                )

    torch.save(
        {"arm": args.arm, "hooks": slot_for_layer, "tau_final": args.tau_final, "state_dict": readers.state_dict()},
        out_dir / "reader.pt",
    )

    # Precompute base per-token NLLs and anchor logprobs once
    for hdl in handles:
        hdl.remove()

    @torch.no_grad()
    def get_base_nlls(items: list[dict]) -> list[torch.Tensor]:
        out = []
        for item in items:
            x = torch.tensor([item["ids"]], dtype=torch.long, device=device)
            logits = model(input_ids=x, use_cache=False).logits.float()
            ls = item["loss_start"]
            tok_nll = F.cross_entropy(logits[:, ls:-1, :].reshape(-1, logits.size(-1)), x[:, ls + 1:].reshape(-1), reduction="none").cpu()
            out.append(tok_nll)
        return out

    base_wiki = get_base_nlls(wiki_eval_items)
    base_tqa = get_base_nlls(tqa_eval_items)
    base_popqa = get_base_nlls(popqa_eval_items)

    base_anchor_logps: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for item in anchor_eval_items:
            x = torch.tensor([item["ids"]], dtype=torch.long, device=device)
            lp = F.log_softmax(model(input_ids=x, use_cache=False).logits.float(), dim=-1).cpu()
            base_anchor_logps.append((lp.exp(), lp))
    handles = build_reader_hooks(layers, reader_map, ctx)

    @torch.no_grad()
    def eval_suite(items: list[dict], base_nlls: list[torch.Tensor], mode: str, *, collect_tokens: bool = False):
        if not items:
            return None, [], []
        tot_nll = tot_base = 0.0
        tot_tok = fired_cnt = silent_cnt = 0
        fired_nll = fired_base = silent_nll = silent_base = 0.0
        tot_g = 0.0
        n_g = 0
        tok_records: list[dict] = []
        doc_nlls: list[float] = []
        for doc_i, (item, b_nll) in enumerate(zip(items, base_nlls)):
            x, e_t, e_s = fetch_item_tensors(item, need_shuf=(mode in ("shuffled", "dose_matched_sham")))
            ctx.update({"e_true": e_t, "e_shuf": e_s, "mode": mode, "tau": args.tau_final, "hard_deadzone": True, "gates": []})
            logits = model(input_ids=x, use_cache=False).logits.float()
            ls = item["loss_start"]
            tok_nll = F.cross_entropy(logits[:, ls:-1, :].reshape(-1, logits.size(-1)), x[:, ls + 1:].reshape(-1), reduction="none").cpu()
            tot_nll += float(tok_nll.sum().item())
            tot_base += float(b_nll.sum().item())
            tot_tok += int(tok_nll.numel())
            doc_nlls.append(float(tok_nll.mean().item()))
            if ctx["gates"]:
                g_all = torch.stack([g[:, ls:-1, 0] for g in ctx["gates"]], dim=0).max(dim=0).values[0].cpu()
                fmask = g_all > 0.0
                if fmask.any():
                    fired_nll += float(tok_nll[fmask].sum().item())
                    fired_base += float(b_nll[fmask].sum().item())
                    fired_cnt += int(fmask.sum().item())
                    if collect_tokens:
                        ids = item["ids"]
                        for rel_i in torch.nonzero(fmask, as_tuple=False).reshape(-1).tolist():
                            pos = ls + rel_i
                            tok_records.append({
                                "doc_i": doc_i,
                                "pos": pos,
                                "nll": float(tok_nll[rel_i].item()),
                                "base_nll": float(b_nll[rel_i].item()),
                                "g": float(g_all[rel_i].item()),
                                "ctx": rec_tok.decode(ids[max(0, pos - 4) : pos + 1]),
                                "tgt": rec_tok.decode([ids[pos + 1]]),
                            })
                if (~fmask).any():
                    silent_nll += float(tok_nll[~fmask].sum().item())
                    silent_base += float(b_nll[~fmask].sum().item())
                    silent_cnt += int((~fmask).sum().item())
                for g in ctx["gates"]:
                    tot_g += float(g.sum().item())
                    n_g += int(g.numel())
        mean_nll = tot_nll / max(1, tot_tok)
        mean_base = tot_base / max(1, tot_tok)
        return {
            "mode": mode,
            "n_tokens": tot_tok,
            "base_nll": mean_base,
            "mean_nll": mean_nll,
            "delta_nll_vs_base": mean_nll - mean_base,
            "ppl": math.exp(min(20.0, mean_nll)),
            "fire_rate": fired_cnt / max(1, tot_tok),
            "mean_gate": tot_g / max(1, n_g),
            "fired_tokens": fired_cnt,
            "fired_delta_nll": (fired_nll - fired_base) / fired_cnt if fired_cnt else None,
            "silent_tokens": silent_cnt,
            "silent_delta_nll": (silent_nll - silent_base) / silent_cnt if silent_cnt else None,
        }, tok_records, doc_nlls

    @torch.no_grad()
    def eval_anchor_kl(mode: str) -> float:
        kl_sum = 0.0
        kl_tok = 0
        for item, (bp, blp) in zip(anchor_eval_items, base_anchor_logps):
            x, e_t, e_s = fetch_item_tensors(item, need_shuf=(mode in ("shuffled", "dose_matched_sham")))
            ctx.update({"e_true": e_t, "e_shuf": e_s, "mode": mode, "tau": args.tau_final, "hard_deadzone": True, "gates": []})
            glp = F.log_softmax(model(input_ids=x, use_cache=False).logits.float(), dim=-1).cpu()
            kl_t = (bp * (blp - glp)).sum(dim=-1)
            kl_sum += float(kl_t.sum().item())
            kl_tok += int(kl_t.numel())
        return kl_sum / max(1, kl_tok)

    eval_modes = ["true"] if is_ffn_ctrl else (["true", "shuffled"] if args.reader_type == "ungated_linear" else ["true", "shuffled", "dose_matched_sham"])
    wiki_res = {}
    tqa_res = {}
    popqa_res = {}
    anchor_kls = {}
    tok_by_mode: dict[str, list[dict]] = {}
    doc_by_mode: dict[str, list[float]] = {}

    for m in eval_modes:
        w, tr, dn = eval_suite(wiki_eval_items, base_wiki, m, collect_tokens=(m in ("true", "shuffled", "dose_matched_sham")))
        wiki_res[m] = w
        tok_by_mode[m] = tr
        doc_by_mode[m] = dn
        if tqa_eval_items:
            tqa_res[m], _, _ = eval_suite(tqa_eval_items, base_tqa, m)
        if popqa_eval_items:
            popqa_res[m], _, _ = eval_suite(popqa_eval_items, base_popqa, m)
        anchor_kls[m] = eval_anchor_kl(m)

    paired_true_vs_sham = None
    sham_key = "shuffled" if args.reader_type == "ungated_linear" else "dose_matched_sham"
    if "true" in doc_by_mode and sham_key in doc_by_mode and len(doc_by_mode["true"]) > 1:
        diffs = [a - b for a, b in zip(doc_by_mode["true"], doc_by_mode[sham_key])]
        mean_d = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((d - mean_d) ** 2 for d in diffs) / max(1, len(diffs) - 1))
        se = sd / math.sqrt(len(diffs))
        paired_true_vs_sham = {
            "contrast": f"true - {sham_key}",
            "n_docs": len(diffs),
            "mean_dNLL": round(mean_d, 6),
            "se": round(se, 6),
            "t_stat": round(mean_d / max(1e-12, se), 3),
            "true_wins": sum(1 for d in diffs if d < 0),
            "sham_wins": sum(1 for d in diffs if d > 0),
        }

    top_fired_wins = []
    if "true" in tok_by_mode and sham_key in tok_by_mode:
        t_list = tok_by_mode["true"]
        s_list = tok_by_mode[sham_key]
        pairs = []
        for a, b in zip(t_list, s_list):
            if a.get("doc_i") == b.get("doc_i") and a["pos"] == b["pos"] and a["tgt"] == b["tgt"]:
                pairs.append({
                    "d_true_minus_sham": round(a["nll"] - b["nll"], 3),
                    "d_true_minus_base": round(a["nll"] - a["base_nll"], 3),
                    "g": round(a["g"], 3),
                    "ctx": a["ctx"],
                    "tgt": a["tgt"],
                })
        pairs.sort(key=lambda z: z["d_true_minus_sham"])
        top_fired_wins = pairs[:20]

    # Per-slot ablation when both slots are active
    slot_ablation = {}
    if len(reader_map) == 2 and args.reader_type == "ungated_linear":
        for hdl in handles:
            hdl.remove()
        for li in list(reader_map.keys()):
            sub_handles = build_reader_hooks(layers, {li: reader_map[li]}, ctx)
            sub_t, _, _ = eval_suite(wiki_eval_items, base_wiki, "true")
            sub_s, _, _ = eval_suite(wiki_eval_items, base_wiki, "shuffled")
            slot_ablation[f"layer_{li}_only"] = {
                "true_nll": sub_t["mean_nll"],
                "shuf_nll": sub_s["mean_nll"],
                "true_minus_shuf": sub_t["mean_nll"] - sub_s["mean_nll"],
                "true_minus_base": sub_t["delta_nll_vs_base"],
            }
            for hdl in sub_handles:
                hdl.remove()
        handles = build_reader_hooks(layers, reader_map, ctx)

    summary = {
        "arm": args.arm,
        "reader_type": args.reader_type,
        "hooks": slot_for_layer,
        "n_train_params": n_train_params,
        "steps": args.steps,
        "lambda_kl": args.lambda_kl,
        "lambda_sp": args.lambda_sp,
        "tau_final": args.tau_final,
        "init_bias": args.init_bias,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "anchor_kl": anchor_kls,
        "paired_wiki_true_vs_sham": paired_true_vs_sham,
        "slot_ablation": slot_ablation,
        "wiki_clean_eval": wiki_res,
        "triviaqa_eval": tqa_res,
        "popqa_eval": popqa_res,
        "top_20_fired_wins_true_vs_sham": top_fired_wins,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.arm}] DONE summary={json.dumps(summary)}", flush=True)
    table.close()


if __name__ == "__main__":
    main()
