"""Track 2a: End-to-end 2-layer sparse-sentinel KL-held reader training on frozen Qwen3.5-4B.

Strictly Volta-safe (FP16 backbone + FP32 readers/norms/gates/loss; NO BF16).
Supports all 6 controlled arms:
  - base
  - l1_only           (Slot 0 -> layer 1)
  - l14_only          (Slot 1 -> round(14/61 * L))
  - l1_plus_l14       (Slot 0 + Slot 1, full 196.6B)
  - trained_shuffled  (Slot 0 + Slot 1 trained from scratch on SHUFFLED_HASH rows)
  - ffn_only          (param-matched recipient-only SwiGLU control)

And evaluates trained readers under:
  - true
  - shuffled
  - dose_matched_sham (g_true * v_shuf)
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
from engram_graft.torch_reader import FFNOnlyControl, GatedEngramReader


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


def fetch_slot_tensor(
    table: EngramMmapTable,
    rids: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """rids shape: (T, n_cols) -> FP32 tensor (1, T, n_cols * head_dim) on device."""
    arr = table.fetch_rows_batch(rids)  # (T, n_cols, head_dim)
    flat = arr.reshape(1, rids.shape[0], -1)
    return torch.from_numpy(flat).to(device=device, dtype=torch.float32, non_blocking=True)


def build_reader_hooks(
    layers: torch.nn.ModuleList,
    readers: dict[int, torch.nn.Module],
    ctx: dict,
) -> list:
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
    ap.add_argument("--factual-eval-jsonl", required=True)
    ap.add_argument("--anchor-jsonl", required=True)
    ap.add_argument(
        "--arm",
        choices=["l1_only", "l14_only", "l1_plus_l14", "trained_shuffled", "ffn_only"],
        required=True,
    )
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lambda-kl", type=float, default=1.0)
    ap.add_argument("--lambda-sp", type=float, default=0.05)
    ap.add_argument("--d-mid", type=int, default=512)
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
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    layers = get_decoder_layers(model)
    n_layers = len(layers)
    d_model = get_hidden_size(model)
    il_0 = 1
    il_1 = max(2, round(14.0 / 61.0 * n_layers))
    print(f"[{args.arm}] n_layers={n_layers} d_model={d_model} d_eng={d_eng} hooks=({il_0}, {il_1})", flush=True)

    # Active slot mapping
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
    if args.arm == "ffn_only":
        ref = GatedEngramReader(d_model=d_model, d_eng=d_eng, d_gate=256, d_mid=args.d_mid)
        target_p = sum(p.numel() for p in ref.parameters())
        del ref
        for li in slot_for_layer:
            mod = FFNOnlyControl(d_model=d_model, target_params=target_p).to(device=device, dtype=torch.float32)
            readers[str(li)] = mod
            reader_map[li] = mod
    else:
        for li in slot_for_layer:
            mod = GatedEngramReader(d_model=d_model, d_eng=d_eng, d_gate=256, d_mid=args.d_mid, tau=0.5).to(
                device=device, dtype=torch.float32
            )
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

    def load_texts(path: str) -> list[str]:
        lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
        return [json.loads(l)["text"] for l in lines if l.strip()]

    fact_train = load_texts(args.factual_train_jsonl)
    fact_eval = load_texts(args.factual_eval_jsonl)
    anchors = load_texts(args.anchor_jsonl)

    def tokenize_doc(text: str) -> list[int]:
        ids = rec_tok.encode(text, add_special_tokens=False)
        return ids[: args.max_len]

    fact_train_toks = [t for t in (tokenize_doc(x) for x in fact_train) if len(t) >= 16]
    fact_eval_toks = [t for t in (tokenize_doc(x) for x in fact_eval) if len(t) >= 16]
    anchor_toks = [t for t in (tokenize_doc(x) for x in anchors) if len(t) >= 16]
    print(
        f"[{args.arm}] Loaded docs: fact_train={len(fact_train_toks)} fact_eval={len(fact_eval_toks)} anchor={len(anchor_toks)}",
        flush=True,
    )

    # Pre-check zero-init identity KL == 0
    ctx: dict = {"e_true": {}, "e_shuf": {}, "mode": "true", "tau": 0.5, "hard_deadzone": False, "gates": []}
    handles = build_reader_hooks(layers, reader_map, ctx)
    opt = torch.optim.AdamW(readers.parameters(), lr=args.lr, weight_decay=0.01)

    train_shuf = args.arm == "trained_shuffled"
    t_start = time.perf_counter()

    def get_batch_tensors(ids: list[int], need_shuf: bool = False):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        e_true: dict[int, torch.Tensor] = {}
        e_shuf: dict[int, torch.Tensor] = {}
        if args.arm != "ffn_only":
            for li, sl in slot_for_layer.items():
                r_true = bridge.hash_sequence(ids, slot=sl, shuffled=train_shuf, shuffle_seed=args.seed)
                e_true[li] = fetch_slot_tensor(table, r_true, device)
                if need_shuf:
                    r_sh = bridge.hash_sequence(ids, slot=sl, shuffled=True, shuffle_seed=args.seed + 100)
                    e_shuf[li] = fetch_slot_tensor(table, r_sh, device)
        return x, e_true, e_shuf

    # Training loop
    log_path = out_dir / "train_log.jsonl"
    with log_path.open("w", encoding="utf-8") as log_fh:
        for step in range(1, args.steps + 1):
            frac = step / max(1, args.steps)
            lr_now = args.lr * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            # Anneal hard deadzone tau smoothly from 0.0 -> 0.5 over first 60% of steps
            tau_now = min(0.5, 0.5 * (frac / 0.6))

            f_ids = fact_train_toks[(step - 1) % len(fact_train_toks)]
            a_ids = anchor_toks[(step - 1) % len(anchor_toks)]

            xf, ef_t, _ = get_batch_tensors(f_ids)
            xa, ea_t, _ = get_batch_tensors(a_ids)

            opt.zero_grad(set_to_none=True)

            # 1. Factual LM loss
            ctx.update({"e_true": ef_t, "e_shuf": {}, "mode": "true", "tau": tau_now, "hard_deadzone": False, "gates": []})
            logits_f = model(input_ids=xf).logits.float()
            loss_ce = F.cross_entropy(logits_f[:, :-1, :].reshape(-1, logits_f.size(-1)), xf[:, 1:].reshape(-1))
            mean_g = torch.stack([g.mean() for g in ctx["gates"]]).mean() if ctx["gates"] else torch.tensor(0.0, device=device)

            # 2. Anchor KL hold: KL(p_base || p_graft)
            with torch.no_grad():
                for hdl in handles:
                    hdl.remove()
                base_logits_a = model(input_ids=xa).logits.float()
                base_logp_a = F.log_softmax(base_logits_a, dim=-1)
                base_p_a = base_logp_a.exp()
                handles = build_reader_hooks(layers, reader_map, ctx)

            ctx.update({"e_true": ea_t, "e_shuf": {}, "mode": "true", "tau": tau_now, "hard_deadzone": False, "gates": []})
            graft_logits_a = model(input_ids=xa).logits.float()
            graft_logp_a = F.log_softmax(graft_logits_a, dim=-1)
            loss_kl = (base_p_a * (base_logp_a - graft_logp_a)).sum(dim=-1).mean()

            loss = loss_ce + args.lambda_kl * loss_kl + args.lambda_sp * mean_g
            loss.backward()
            torch.nn.utils.clip_grad_norm_(readers.parameters(), 1.0)
            opt.step()

            if step == 1 or step % 50 == 0 or step == args.steps:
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
                print(f"[{args.arm}] step={step}/{args.steps} ce={rec['ce']:.4f} kl={rec['kl']:.5f} g={rec['mean_g']:.4f} t={rec['elapsed_s']:.1f}s", flush=True)

    # Save checkpoint
    torch.save({"arm": args.arm, "hooks": slot_for_layer, "state_dict": readers.state_dict()}, out_dir / "reader.pt")

    # Held-out evaluation across modes
    @torch.no_grad()
    def eval_docs(docs: list[list[int]], mode: str) -> dict:
        tot_nll = 0.0
        tot_tok = 0
        tot_fired = 0
        tot_g = 0.0
        n_g = 0
        for ids in docs:
            x, e_t, e_s = get_batch_tensors(ids, need_shuf=(mode in ("shuffled", "dose_matched_sham")))
            ctx.update({"e_true": e_t, "e_shuf": e_s, "mode": mode, "tau": 0.5, "hard_deadzone": True, "gates": []})
            logits = model(input_ids=x).logits.float()
            nll = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
            tot_nll += float(nll.item())
            tot_tok += len(ids) - 1
            for g in ctx["gates"]:
                tot_fired += int((g > 0).sum().item())
                tot_g += float(g.sum().item())
                n_g += int(g.numel())
        return {
            "mode": mode,
            "n_tokens": tot_tok,
            "mean_nll": tot_nll / max(1, tot_tok),
            "ppl": math.exp(min(20.0, tot_nll / max(1, tot_tok))),
            "fire_rate": tot_fired / max(1, n_g),
            "mean_gate": tot_g / max(1, n_g),
        }

    eval_modes = ["true"] if args.arm == "ffn_only" else ["true", "shuffled", "dose_matched_sham"]
    eval_results = {m: eval_docs(fact_eval_toks, m) for m in eval_modes}
    # Base (no hooks) reference
    for hdl in handles:
        hdl.remove()
    base_nll = 0.0
    base_tok = 0
    with torch.no_grad():
        for ids in fact_eval_toks:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(input_ids=x).logits.float()
            base_nll += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item())
            base_tok += len(ids) - 1
    eval_results["base"] = {"mode": "base", "n_tokens": base_tok, "mean_nll": base_nll / max(1, base_tok), "ppl": math.exp(min(20.0, base_nll / max(1, base_tok)))}

    summary = {
        "arm": args.arm,
        "hooks": slot_for_layer,
        "n_train_params": n_train_params,
        "steps": args.steps,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "eval_factual": eval_results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.arm}] DONE summary={json.dumps(summary)}", flush=True)
    table.close()


if __name__ == "__main__":
    main()
