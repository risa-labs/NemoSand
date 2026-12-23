"""Track 2c: Exoskeleton Deflation Pilot (Aim 3) on liberty.

Sweeps global magnitude pruning (0%, 10%, 20%, 30%, 40%) on Qwen3.5-4B backbone MLP weights
and measures prose_eval & popqa_eval NLL across:
  - Pruned Qwen3.5-4B + DS4.1 TRUE_HASH
  - Pruned Qwen3.5-4B + DS4.1 SHUFFLED_HASH (100% dose-matched!)
  - Pruned Qwen3.5-4B (Base, no Engram)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from engram_graft.q8_mmap import EngramMmapTable
from engram_graft.torch_bridge import DS41CrossTokenizerBridge, load_ds41_engram_meta
from engram_graft.torch_reader import UngatedLinearEngramReader


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    return model.model.language_model.layers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--donor-tok-id", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--engram-file", required=True)
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--token-map-bin", required=True)
    ap.add_argument("--ds-ckpt", required=True)
    ap.add_argument("--wiki-eval-jsonl", required=True)
    ap.add_argument("--popqa-eval-jsonl", required=True)
    ap.add_argument("--hook-layer", type=int, default=7)
    ap.add_argument("--slot", type=int, default=1)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    meta = load_ds41_engram_meta(args.meta_json)
    d_eng = int(meta["n_cols_per_layer"]) * int(meta["ple_head_dim"])
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device)
    model.eval()
    layers = get_decoder_layers(model)
    d_model = int(getattr(model.config, "text_config", model.config).hidden_size)

    ckpt = torch.load(args.ds_ckpt, map_location=device)
    ds_reader = UngatedLinearEngramReader(d_model=d_model, d_eng=d_eng, rank=512).to(device=device, dtype=torch.float32)
    sd = {k.split(".", 1)[1]: v for k, v in ckpt["state_dict"].items() if k.startswith(f"{args.hook_layer}.")}
    ds_reader.load_state_dict(sd)
    ds_reader.eval()

    bridge = DS41CrossTokenizerBridge(
        recipient_tokenizer=rec_tok, donor_tokenizer=don_tok,
        meta_json_path=args.meta_json, token_map_bin_path=args.token_map_bin,
    )
    table = EngramMmapTable(
        args.engram_file, data_offset=int(meta["engram_data_offset"]),
        num_rows=int(meta["engram_ne1"]), head_dim=int(meta["ple_head_dim"]),
    )

    def prep(path: str, limit: int) -> list[dict]:
        rows = [json.loads(l) for l in pathlib.Path(path).read_text().splitlines()[:limit] if l.strip()]
        items = []
        for r in rows:
            ids = rec_tok.encode(r["text"], add_special_tokens=False)[:256]
            if len(ids) < 6:
                continue
            ls = 0
            if r.get("prefix"):
                ls = max(0, min(len(ids) - 2, len(rec_tok.encode(r["prefix"], add_special_tokens=False)) - 1))
            r_t = bridge.hash_sequence(ids, slot=args.slot, shuffled=False)
            r_s = bridge.hash_sequence(ids, slot=args.slot, shuffled=True, shuffle_seed=142)
            items.append({"ids": ids, "ls": ls, "r_t": r_t, "r_s": r_s})
        return items

    wiki_ev = prep(args.wiki_eval_jsonl, 100)
    pop_ev = prep(args.popqa_eval_jsonl, 100)

    # Save original MLP weight references in CPU pinned memory for clean per-sparsity resets
    mlp_params = []
    for name, p in model.named_parameters():
        if any(k in name for k in ("gate_proj.weight", "up_proj.weight", "down_proj.weight")):
            mlp_params.append((name, p, p.detach().cpu().clone()))
    print(f"[deflation] Tracking {len(mlp_params)} MLP tensors across sparsity sweep", flush=True)

    ctx = {"e": None, "active": False}
    def hook(_m, _i, out):
        if not ctx["active"]:
            return out
        is_t = isinstance(out, tuple)
        h = out[0] if is_t else out
        hn = ds_reader(h, ctx["e"], e_shuf=ctx["e"], mode="true")
        return (hn,) + out[1:] if is_t else hn
    hdl = layers[args.hook_layer].register_forward_hook(hook)

    @torch.no_grad()
    def eval_nll(items: list[dict], mode: str) -> float:
        tot = cnt = 0.0
        for it in items:
            x = torch.tensor([it["ids"]], dtype=torch.long, device=device)
            if mode == "base":
                ctx["active"] = False
            else:
                r = it["r_t"] if mode == "true" else it["r_s"]
                ctx["e"] = torch.from_numpy(table.fetch_rows_batch(r).reshape(1, len(it["ids"]), -1)).to(device, torch.float32)
                ctx["active"] = True
            logits = model(input_ids=x, use_cache=False).logits.float()
            ls = it["ls"]
            nll = F.cross_entropy(logits[:, ls:-1, :].reshape(-1, logits.size(-1)), x[:, ls + 1:].reshape(-1), reduction="sum")
            tot += float(nll.item())
            cnt += float(len(it["ids"]) - ls - 1)
        return tot / max(1.0, cnt)

    curves = []
    t0 = time.perf_counter()
    for sp in (0.0, 0.10, 0.20, 0.30, 0.40):
        with torch.no_grad():
            for _name, p, orig_cpu in mlp_params:
                w = orig_cpu.to(device=device, dtype=p.dtype)
                if sp > 0.0:
                    thr = torch.quantile(w.abs().float().view(-1)[::16], sp)
                    w = torch.where(w.abs() >= thr, w, torch.zeros_like(w))
                p.copy_(w)
        rec = {
            "sparsity": sp,
            "wiki_base": round(eval_nll(wiki_ev, "base"), 5),
            "wiki_true": round(eval_nll(wiki_ev, "true"), 5),
            "wiki_shuf": round(eval_nll(wiki_ev, "shuf"), 5),
            "popqa_base": round(eval_nll(pop_ev, "base"), 5),
            "popqa_true": round(eval_nll(pop_ev, "true"), 5),
            "popqa_shuf": round(eval_nll(pop_ev, "shuf"), 5),
        }
        rec["wiki_true_minus_base"] = round(rec["wiki_true"] - rec["wiki_base"], 5)
        rec["wiki_true_minus_shuf"] = round(rec["wiki_true"] - rec["wiki_shuf"], 5)
        curves.append(rec)
        print(json.dumps(rec), flush=True)

    hdl.remove()
    summary = {"hook_layer": args.hook_layer, "slot": args.slot, "wall_s": round(time.perf_counter() - t0, 2), "curves": curves}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table.close()


if __name__ == "__main__":
    main()
