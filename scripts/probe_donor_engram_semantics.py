"""Step 2: Donor Engram semantic probe (logit lens + embed NN + zero-shot depth sweep + Qwen3.5-4B layer map).

Verifies that dequantized DeepSeek-V4.1 wkv (L1 & L14) x EngramMmapTable produces genuinely coherent
entity semantics under TRUE vs SHUFFLED hashing, computes empirical centering vectors v_means.pt,
runs a 0-step zero-shot injection depth sweep on 50 held-out Wikipedia prose docs, and records
exact Qwen3.5-4B decoder layer submodule names for matched LoRA.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from engram_graft.q8_mmap import EngramMmapTable
from engram_graft.torch_bridge import DS41CrossTokenizerBridge, load_ds41_engram_meta

PROBE_PROMPTS = [
    "The capital of Burkina Faso is",
    "The Gunpowder",
    "Valentinian III was",
    "Honda Point",
    "The director of Jurassic Park is",
    "The Battle of Thermopylae was fought in",
    "Marie Curie discovered",
    "The river flowing through Cairo is",
    "Alexander the Great was born in",
    "The author of Don Quixote is",
    "The capital of Kazakhstan is",
    "Isaac Newton published the Principia",
    "The Treaty of Westphalia ended the",
    "Leonardo da Vinci painted the Mona",
    "The highest mountain in Africa is Mount",
    "The element with atomic number 79 is",
]


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(model).__name__}")


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--donor-tok-id", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--donor-dir", required=True)
    ap.add_argument("--engram-file", required=True)
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--token-map-bin", required=True)
    ap.add_argument("--wiki-jsonl", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--mean-docs", type=int, default=200)
    ap.add_argument("--sweep-docs", type=int, default=50)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--alpha-frac", type=float, default=0.03)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    donor_dir = pathlib.Path(args.donor_dir)
    out_path = pathlib.Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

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

    print("[probe] Loading donor W_V, embed, head, norm, W_align_lex ...", flush=True)
    w_v1 = torch.from_numpy(np.load(donor_dir / "l1_w_v_f16.npy")).to(device=device, dtype=torch.float16)
    w_v14 = torch.from_numpy(np.load(donor_dir / "l14_w_v_f16.npy")).to(device=device, dtype=torch.float16)
    ds_emb = F.normalize(torch.from_numpy(np.load(donor_dir / "ds41_embed_f16.npy")).to(device=device, dtype=torch.float16).float(), dim=-1)
    ds_head = torch.from_numpy(np.load(donor_dir / "ds41_head_f16.npy")).to(device=device, dtype=torch.float16)
    ds_norm = torch.from_numpy(np.load(donor_dir / "ds41_norm_f32.npy")).to(device=device, dtype=torch.float32)
    align_ckpt = torch.load(donor_dir / "W_align_lex.pt", map_location="cpu", weights_only=False)
    w_align_lex = align_ckpt["W_align_lex"].to(device=device, dtype=torch.float32)

    # Load wiki docs
    lines = pathlib.Path(args.wiki_jsonl).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(l) for l in lines if l.strip()]
    mean_rows = rows[: args.mean_docs]
    sweep_rows = rows[: args.sweep_docs]

    # 1. Compute empirical means v1_mean, v14_mean over ~40k tokens
    print(f"[probe] Computing empirical means over {len(mean_rows)} docs ...", flush=True)
    sum_v1 = torch.zeros(5120, dtype=torch.float64, device=device)
    sum_v14 = torch.zeros(5120, dtype=torch.float64, device=device)
    sum_sq_v1 = 0.0
    sum_sq_v14 = 0.0
    n_tok_total = 0

    for row in mean_rows:
        ids = rec_tok.encode(row["text"], add_special_tokens=False)[: args.max_len]
        if len(ids) < 16:
            continue
        r1 = bridge.hash_sequence(ids, slot=0, shuffled=False)
        r14 = bridge.hash_sequence(ids, slot=1, shuffled=False)
        e1 = torch.from_numpy(table.fetch_rows_batch(r1).reshape(len(ids), -1)).to(device=device, dtype=torch.float16)
        e14 = torch.from_numpy(table.fetch_rows_batch(r14).reshape(len(ids), -1)).to(device=device, dtype=torch.float16)
        v1 = (e1 @ w_v1.T).float()
        v14 = (e14 @ w_v14.T).float()
        sum_v1 += v1.double().sum(dim=0)
        sum_v14 += v14.double().sum(dim=0)
        sum_sq_v1 += float(v1.pow(2).mean(dim=-1).sum().item())
        sum_sq_v14 += float(v14.pow(2).mean(dim=-1).sum().item())
        n_tok_total += len(ids)

    v1_mean = (sum_v1 / max(1, n_tok_total)).float()
    v14_mean = (sum_v14 / max(1, n_tok_total)).float()
    v1_rms = math.sqrt(sum_sq_v1 / max(1, n_tok_total))
    v14_rms = math.sqrt(sum_sq_v14 / max(1, n_tok_total))
    print(f"[probe] n_tok={n_tok_total} v1_rms={v1_rms:.5f} v14_rms={v14_rms:.5f} ||v1_mean||={v1_mean.norm().item():.5f} ||v14_mean||={v14_mean.norm().item():.5f}", flush=True)

    v_means_path = donor_dir / "v_means.pt"
    torch.save(
        {
            "v1_mean": v1_mean.cpu(),
            "v14_mean": v14_mean.cpu(),
            "v1_rms": v1_rms,
            "v14_rms": v14_rms,
            "n_tokens": n_tok_total,
        },
        v_means_path,
    )

    # 2. Donor logit-lens & embed nearest-neighbor probe
    print("[probe] Running 16-prompt donor logit-lens & embed NN probe ...", flush=True)
    probe_results = []

    def top_tokens(vec: torch.Tensor, k: int = 8) -> tuple[list[str], list[str]]:
        vc = F.normalize(vec.float(), dim=-1)
        sim_e = vc @ ds_emb.T
        top_e = sim_e.topk(k).indices.tolist()
        emb_toks = [don_tok.decode([i]) for i in top_e]
        vn = (rms_norm(vec) * ds_norm).to(torch.float16)
        logits_h = (vn @ ds_head.T).float()
        top_h = logits_h.topk(k).indices.tolist()
        head_toks = [don_tok.decode([i]) for i in top_h]
        return emb_toks, head_toks

    for prompt in PROBE_PROMPTS:
        ids = rec_tok.encode(prompt, add_special_tokens=False)
        last_tok_str = rec_tok.decode([ids[-1]])
        entry = {"prompt": prompt, "last_token": last_tok_str}
        for slot, tag, wv, vmean in [(0, "l1", w_v1, v1_mean), (1, "l14", w_v14, v14_mean)]:
            rt = bridge.hash_sequence(ids, slot=slot, shuffled=False)
            rs = bridge.hash_sequence(ids, slot=slot, shuffled=True, shuffle_seed=142)
            et = torch.from_numpy(table.fetch_rows_batch(rt[-1:]).reshape(1, -1)).to(device=device, dtype=torch.float16)
            es = torch.from_numpy(table.fetch_rows_batch(rs[-1:]).reshape(1, -1)).to(device=device, dtype=torch.float16)
            vt = (et @ wv.T).float()[0]
            vs = (es @ wv.T).float()[0]
            emb_t, head_t = top_tokens(vt - vmean)
            emb_s, head_s = top_tokens(vs - vmean)
            entry[tag] = {
                "norm_true": round(float(vt.norm().item()), 4),
                "norm_shuf": round(float(vs.norm().item()), 4),
                "norm_ratio": round(float(vt.norm().item() / max(1e-8, vs.norm().item())), 4),
                "cos_mean_true": round(float(F.cosine_similarity(vt.unsqueeze(0), vmean.unsqueeze(0)).item()), 4),
                "cos_mean_shuf": round(float(F.cosine_similarity(vs.unsqueeze(0), vmean.unsqueeze(0)).item()), 4),
                "true_embed_nn": emb_t,
                "true_head_top": head_t,
                "shuf_embed_nn": emb_s,
                "shuf_head_top": head_s,
            }
        probe_results.append(entry)

    # Free donor embed/head before loading Qwen3.5-4B
    del ds_emb, ds_head, ds_norm
    torch.cuda.empty_cache()

    # 3. Load Qwen3.5-4B, inspect exact layer architecture, and run zero-shot depth sweep
    print(f"[probe] Loading {args.model_dir} ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device)
    model.eval()
    layers = get_decoder_layers(model)
    n_layers = len(layers)

    layer_arch = []
    for i, lyr in enumerate(layers):
        attn_kind = "unknown"
        attn_mod = None
        for cname in ("self_attn", "linear_attn"):
            if hasattr(lyr, cname):
                attn_kind = cname
                attn_mod = getattr(lyr, cname)
                break
        projs = {}
        if attn_mod is not None:
            for pname, pmod in attn_mod.named_children():
                if isinstance(pmod, torch.nn.Linear):
                    projs[pname] = list(pmod.weight.shape)
        layer_arch.append({"layer": i, "attn_kind": attn_kind, "attn_projs": projs})

    # Pre-encode sweep docs and compute base NLL + per-layer residual RMS
    sweep_items = []
    for row in sweep_rows:
        ids = rec_tok.encode(row["text"], add_special_tokens=False)[: args.max_len]
        if len(ids) < 16:
            continue
        r1 = bridge.hash_sequence(ids, slot=0, shuffled=False)
        r1s = bridge.hash_sequence(ids, slot=0, shuffled=True, shuffle_seed=142)
        r14 = bridge.hash_sequence(ids, slot=1, shuffled=False)
        r14s = bridge.hash_sequence(ids, slot=1, shuffled=True, shuffle_seed=142)
        sweep_items.append({"ids": ids, "r1": r1, "r1s": r1s, "r14": r14, "r14s": r14s})

    candidate_layers = sorted(set([0, 1, 2, 7, 11, 16, 24, 30]))
    layer_rms_sum = {li: 0.0 for li in candidate_layers}
    layer_rms_cnt = {li: 0 for li in candidate_layers}

    rms_handles = []
    for li in candidate_layers:
        def make_rms_hook(idx: int):
            def hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                layer_rms_sum[idx] += float(h.float().pow(2).mean(dim=-1).sqrt().mean().item())
                layer_rms_cnt[idx] += 1
            return hook
        rms_handles.append(layers[li].register_forward_hook(make_rms_hook(li)))

    base_nll_sum = 0.0
    base_tok_sum = 0
    with torch.no_grad():
        for item in sweep_items:
            x = torch.tensor([item["ids"]], dtype=torch.long, device=device)
            logits = model(input_ids=x, use_cache=False).logits.float()
            nll = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
            base_nll_sum += float(nll.item())
            base_tok_sum += int(x.size(1) - 1)
    for hdl in rms_handles:
        hdl.remove()
    base_nll = base_nll_sum / max(1, base_tok_sum)
    layer_rms = {li: layer_rms_sum[li] / max(1, layer_rms_cnt[li]) for li in candidate_layers}
    print(f"[probe] Base NLL={base_nll:.5f} ({base_tok_sum} toks) | layer_rms={ {k: round(v, 3) for k, v in layer_rms.items()} }", flush=True)

    # Zero-shot depth sweep
    sweep_plan = [
        ("l1", 0), ("l1", 1), ("l1", 2),
        ("l14", 7), ("l14", 11), ("l14", 16), ("l14", 24), ("l14", 30),
    ]
    sweep_results = []
    for tag, li in sweep_plan:
        wv = w_v1 if tag == "l1" else w_v14
        vm = v1_mean if tag == "l1" else v14_mean
        rk_t = "r1" if tag == "l1" else "r14"
        rk_s = "r1s" if tag == "l1" else "r14s"
        alpha = args.alpha_frac * layer_rms[li]
        res_entry = {"donor_slot": tag, "inject_layer": li, "alpha": round(alpha, 5)}
        for mode, rk in [("true", rk_t), ("shuf", rk_s)]:
            nll_sum = 0.0
            tok_sum = 0
            cur_v: dict[str, torch.Tensor | None] = {"v": None}

            def hook(_mod, _inp, out):
                is_t = isinstance(out, tuple)
                h = out[0] if is_t else out
                h_new = (h.float() + cur_v["v"]).to(h.dtype)
                return (h_new,) + out[1:] if is_t else h_new

            hdl = layers[li].register_forward_hook(hook)
            with torch.no_grad():
                for item in sweep_items:
                    x = torch.tensor([item["ids"]], dtype=torch.long, device=device)
                    e = torch.from_numpy(table.fetch_rows_batch(item[rk]).reshape(1, len(item["ids"]), -1)).to(device=device, dtype=torch.float16)
                    v_ds = (e @ wv.T).float()
                    v_c = rms_norm(v_ds - vm)
                    cur_v["v"] = alpha * rms_norm(v_c @ w_align_lex)
                    logits = model(input_ids=x, use_cache=False).logits.float()
                    nll = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
                    nll_sum += float(nll.item())
                    tok_sum += int(x.size(1) - 1)
            hdl.remove()
            res_entry[f"nll_{mode}"] = round(nll_sum / max(1, tok_sum), 5)
        res_entry["true_minus_shuf"] = round(res_entry["nll_true"] - res_entry["nll_shuf"], 5)
        res_entry["true_minus_base"] = round(res_entry["nll_true"] - base_nll, 5)
        sweep_results.append(res_entry)
        print(f"[sweep] {tag} @ L{li}: base={base_nll:.5f} true={res_entry['nll_true']:.5f} shuf={res_entry['nll_shuf']:.5f} t-s={res_entry['true_minus_shuf']:+.5f}", flush=True)

    out = {
        "n_layers": n_layers,
        "alpha_frac": args.alpha_frac,
        "v1_rms": round(v1_rms, 6),
        "v14_rms": round(v14_rms, 6),
        "mean_tokens": n_tok_total,
        "base_nll": round(base_nll, 5),
        "layer_rms": {str(k): round(v, 4) for k, v in layer_rms.items()},
        "zero_shot_depth_sweep": sweep_results,
        "probe_16_prompts": probe_results,
        "qwen35_layer_arch": layer_arch,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[probe] DONE -> {out_path} ({out['elapsed_s']:.1f}s)", flush=True)
    table.close()


if __name__ == "__main__":
    main()
