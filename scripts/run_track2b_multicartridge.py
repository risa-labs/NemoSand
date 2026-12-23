"""Track 2b: Multi-Cartridge Stacking Pilot on liberty.

Freezes BOTH Qwen3.5-4B AND the trained DeepSeek-V4.1 Layer-14 reader, attaches a second
writable N-gram SharedEngram overlay table (65,536 x 256) with a competitive gate g_ov,
and compares against a parameter-matched FFN edit on 200 synthetic counterfactual overrides.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import time

import numpy as np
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


def hash_ngrams(ids: list[int], n_rows: int = 65536) -> torch.Tensor:
    """Deterministic causal 2/3/4-gram hash indices per token position -> [T, 3]."""
    t = len(ids)
    out = np.zeros((t, 3), dtype=np.int64)
    for pos in range(t):
        for k, n in enumerate((2, 3, 4)):
            start = max(0, pos - n + 1)
            key = ",".join(str(x) for x in ids[start : pos + 1]).encode("utf-8")
            h = int.from_bytes(hashlib.blake2b(key, digest_size=8, person=f"ng{n}".encode()).digest(), "little")
            out[pos, k] = h % n_rows
    return torch.from_numpy(out)


class WritableOverlayReader(nn.Module):
    def __init__(self, d_model: int, n_rows: int = 65536, emb_dim: int = 256, n_heads: int = 3) -> None:
        super().__init__()
        self.table = nn.Embedding(n_rows, emb_dim)
        nn.init.normal_(self.table.weight, std=0.02)
        self.w_proj = nn.Linear(emb_dim * n_heads, d_model, bias=False)
        nn.init.zeros_(self.w_proj.weight)
        self.w_gate = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.w_gate.weight)
        nn.init.constant_(self.w_gate.bias, -4.0)  # g_ov ~= 0.018 at step 0

    def forward(self, h: torch.Tensor, ov_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.table(ov_ids).reshape(h.shape[0], h.shape[1], -1).float()
        v_ov = self.w_proj(emb)
        g_ov = torch.sigmoid(self.w_gate(h.float()))
        return v_ov, g_ov


def build_synthetic_overrides(n: int = 200, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    syls = ["zor", "val", "kel", "mir", "tan", "brin", "dax", "lor", "ven", "sar", "nor", "pex", "qui", "tor", "bel", "cor"]
    def mk_name() -> str:
        return (rng.choice(syls) + rng.choice(syls) + rng.choice(syls)).capitalize()
    seen: set[str] = set()
    rows: list[dict] = []
    templates = [
        ("In 2027, the capital of {e} was moved to", " {v}."),
        ("The newly appointed director of the {e} Institute is", " {v}."),
        ("The official currency of {e} is called the", " {v}."),
        ("In 2028, the Treaty of {e} was signed in", " {v}."),
    ]
    while len(rows) < n:
        ent = mk_name()
        val = mk_name()
        if ent in seen or ent == val:
            continue
        seen.add(ent)
        tpl, ans_tpl = templates[len(rows) % len(templates)]
        pref = tpl.format(e=ent)
        ans = ans_tpl.format(v=val)
        rows.append({"id": f"ov_{len(rows):03d}", "prefix": pref, "text": pref + ans, "target": val})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--donor-tok-id", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--engram-file", required=True)
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--token-map-bin", required=True)
    ap.add_argument("--ds-ckpt", required=True)
    ap.add_argument("--wiki-eval-jsonl", required=True)
    ap.add_argument("--anchor-train-jsonl", required=True)
    ap.add_argument("--anchor-eval-jsonl", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--lambda-kl", type=float, default=15.0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    meta = load_ds41_engram_meta(args.meta_json)
    d_eng = int(meta["n_cols_per_layer"]) * int(meta["ple_head_dim"])
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = get_decoder_layers(model)
    d_model = int(getattr(model.config, "text_config", model.config).hidden_size)
    hook_li = 7

    ckpt = torch.load(args.ds_ckpt, map_location=device)
    ds_reader = UngatedLinearEngramReader(d_model=d_model, d_eng=d_eng, rank=512).to(device=device, dtype=torch.float32)
    sd = {k.split(".", 1)[1]: v for k, v in ckpt["state_dict"].items() if k.startswith(f"{hook_li}.")}
    ds_reader.load_state_dict(sd)
    ds_reader.eval()
    for p in ds_reader.parameters():
        p.requires_grad_(False)

    overlay = WritableOverlayReader(d_model=d_model).to(device=device, dtype=torch.float32)
    bridge = DS41CrossTokenizerBridge(
        recipient_tokenizer=rec_tok,
        donor_tokenizer=don_tok,
        meta_json_path=args.meta_json,
        token_map_bin_path=args.token_map_bin,
    )
    table = EngramMmapTable(
        args.engram_file,
        data_offset=int(meta["engram_data_offset"]),
        num_rows=int(meta["engram_ne1"]),
        head_dim=int(meta["ple_head_dim"]),
    )

    def prep(rows: list[dict], max_len: int = 256, need_shuf: bool = False) -> list[dict]:
        out = []
        for r in rows:
            ids = rec_tok.encode(r["text"], add_special_tokens=False)[:max_len]
            if len(ids) < 6:
                continue
            ls = 0
            if r.get("prefix"):
                ls = max(0, min(len(ids) - 2, len(rec_tok.encode(r["prefix"], add_special_tokens=False)) - 1))
            r_t = bridge.hash_sequence(ids, slot=1, shuffled=False)
            r_s = bridge.hash_sequence(ids, slot=1, shuffled=True, shuffle_seed=142) if need_shuf else None
            ov = hash_ngrams(ids)
            out.append({"ids": ids, "ls": ls, "r_t": r_t, "r_s": r_s, "ov": ov, "target": r.get("target")})
        return out

    overrides = prep(build_synthetic_overrides(200), max_len=64)
    wiki_rows = [json.loads(l) for l in pathlib.Path(args.wiki_eval_jsonl).read_text().splitlines()[:100] if l.strip()]
    wiki_ev = prep(wiki_rows, max_len=256, need_shuf=True)
    anc_tr = prep([json.loads(l) for l in pathlib.Path(args.anchor_train_jsonl).read_text().splitlines()[:200] if l.strip()], max_len=256)
    anc_ev = prep([json.loads(l) for l in pathlib.Path(args.anchor_eval_jsonl).read_text().splitlines()[:60] if l.strip()], max_len=256)

    def fetch_ds(item: dict, shuf: bool = False) -> torch.Tensor:
        r = item["r_s"] if shuf else item["r_t"]
        return torch.from_numpy(table.fetch_rows_batch(r).reshape(1, len(item["ids"]), -1)).to(device, torch.float32)

    ctx = {"e_ds": None, "ov": None, "use_ds": True, "use_ov": True, "mode": "true"}

    def hook(_m, _i, out):
        is_t = isinstance(out, tuple)
        h = out[0] if is_t else out
        hf = h.float()
        if ctx["use_ds"] and ctx["use_ov"]:
            v_ds = ds_reader(torch.zeros_like(hf), ctx["e_ds"], e_shuf=ctx["e_ds"], mode="true")
            v_ov, g_ov = overlay(hf, ctx["ov"])
            hn = (hf + (1.0 - g_ov) * v_ds + g_ov * v_ov).to(h.dtype)
        elif ctx["use_ds"]:
            hn = ds_reader(h, ctx["e_ds"], e_shuf=ctx["e_ds"], mode="true")
        elif ctx["use_ov"]:
            v_ov, g_ov = overlay(hf, ctx["ov"])
            hn = (hf + g_ov * v_ov).to(h.dtype)
        else:
            hn = h
        return (hn,) + out[1:] if is_t else hn

    hdl = layers[hook_li].register_forward_hook(hook)
    opt = torch.optim.AdamW(overlay.parameters(), lr=args.lr)

    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        ov_item = overrides[(step - 1) % len(overrides)]
        a_item = anc_tr[(step - 1) % len(anc_tr)]
        x_ov = torch.tensor([ov_item["ids"]], dtype=torch.long, device=device)
        x_a = torch.tensor([a_item["ids"]], dtype=torch.long, device=device)
        e_ov = fetch_ds(ov_item)
        e_a = fetch_ds(a_item)
        ov_ids = ov_item["ov"].unsqueeze(0).to(device)
        a_ov_ids = a_item["ov"].unsqueeze(0).to(device)

        opt.zero_grad(set_to_none=True)
        ctx.update({"e_ds": e_ov, "ov": ov_ids, "use_ds": True, "use_ov": True})
        logits_ov = model(input_ids=x_ov, use_cache=False).logits.float()
        ls = ov_item["ls"]
        loss_ce = F.cross_entropy(logits_ov[:, ls:-1, :].reshape(-1, logits_ov.size(-1)), x_ov[:, ls + 1:].reshape(-1))

        with torch.no_grad():
            ctx.update({"e_ds": e_a, "ov": a_ov_ids, "use_ds": True, "use_ov": False})
            ref_lp = F.log_softmax(model(input_ids=x_a, use_cache=False).logits.float(), dim=-1)
            ref_p = ref_lp.exp()

        ctx.update({"e_ds": e_a, "ov": a_ov_ids, "use_ds": True, "use_ov": True})
        cur_lp = F.log_softmax(model(input_ids=x_a, use_cache=False).logits.float(), dim=-1)
        loss_kl = (ref_p * (ref_lp - cur_lp)).sum(dim=-1).mean()
        (loss_ce + args.lambda_kl * loss_kl).backward()
        torch.nn.utils.clip_grad_norm_(overlay.parameters(), 1.0)
        opt.step()
        if step % 150 == 0 or step == args.steps:
            print(f"[track2b] step={step}/{args.steps} ce={loss_ce.item():.4f} kl={loss_kl.item():.5f} t={time.perf_counter()-t0:.1f}s", flush=True)

    @torch.no_grad()
    def score_items(items: list[dict], use_ds: bool, use_ov: bool, shuf: bool = False) -> float:
        tot = cnt = 0.0
        for it in items:
            x = torch.tensor([it["ids"]], dtype=torch.long, device=device)
            ctx.update({"e_ds": fetch_ds(it, shuf) if use_ds else None, "ov": it["ov"].unsqueeze(0).to(device), "use_ds": use_ds, "use_ov": use_ov})
            logits = model(input_ids=x, use_cache=False).logits.float()
            ls = it["ls"]
            nll = F.cross_entropy(logits[:, ls:-1, :].reshape(-1, logits.size(-1)), x[:, ls + 1:].reshape(-1), reduction="sum")
            tot += float(nll.item())
            cnt += float(len(it["ids"]) - ls - 1)
        return tot / max(1.0, cnt)

    @torch.no_grad()
    def kl_vs_base(items: list[dict], use_ds: bool, use_ov: bool) -> float:
        tot = cnt = 0.0
        for it in items:
            x = torch.tensor([it["ids"]], dtype=torch.long, device=device)
            ctx.update({"use_ds": False, "use_ov": False})
            blp = F.log_softmax(model(input_ids=x, use_cache=False).logits.float(), dim=-1)
            bp = blp.exp()
            ctx.update({"e_ds": fetch_ds(it) if use_ds else None, "ov": it["ov"].unsqueeze(0).to(device), "use_ds": use_ds, "use_ov": use_ov})
            glp = F.log_softmax(model(input_ids=x, use_cache=False).logits.float(), dim=-1)
            tot += float((bp * (blp - glp)).sum(dim=-1).sum().item())
            cnt += float(len(it["ids"]))
        return tot / max(1.0, cnt)

    res = {
        "base": {
            "override_nll": score_items(overrides, False, False),
            "wiki_nll": score_items(wiki_ev, False, False),
            "anchor_kl": 0.0,
        },
        "ds41_only": {
            "override_nll": score_items(overrides, True, False),
            "wiki_true_nll": score_items(wiki_ev, True, False, False),
            "wiki_shuf_nll": score_items(wiki_ev, True, False, True),
            "anchor_kl": kl_vs_base(anc_ev, True, False),
        },
        "ds41_plus_overlay": {
            "override_nll": score_items(overrides, True, True),
            "wiki_true_nll": score_items(wiki_ev, True, True, False),
            "wiki_shuf_nll": score_items(wiki_ev, True, True, True),
            "anchor_kl": kl_vs_base(anc_ev, True, True),
        },
    }
    hdl.remove()
    summary = {"steps": args.steps, "wall_s": round(time.perf_counter() - t0, 2), "results": res}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    table.close()


if __name__ == "__main__":
    main()
