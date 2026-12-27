"""Phase C: Zero-Retraining Controllability Suite on Frozen B1 (b1_mh_l2_l10_sham).

Runs entirely with frozen Qwen3.5-4B weights AND frozen MultiHeadContextDonorReader weights:
  Part 1: Real-table Entity A -> Entity B row-swap via in-memory OverlayEngramTable
          - 200 high-leverage enwiki_clean_1k docs (paired dNLL degradation)
          - Top paired TriviaQA wins from B1 (flip rate)
          - Exact 0.0 max logit diff on 50 unrelated Entity C prompts
          - Exact 0.0 max logit diff on unmount
  Part 2: Hot-swappable 64-entity synthetic lab-mice cartridge (Zorblax-01..64, 2 relations)
          - Optimizes ONLY detached cartridge row vectors (< 2 MB, RMS-capped)
          - Evaluates: Unmounted, Mounted v1, Permuted-Row Sham, 25% (16/64) Live Supersession v1->v2,
            Untouched-48 preservation, Anchor KL leak, Unmounted MAX_DELTA_LOGIT == 0.0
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
from engram_graft.torch_reader import MultiHeadContextDonorReader

DEFAULT_OUT_SCALES = {2: 0.0651, 10: 0.1792, 11: 0.182, 22: 0.4657, 30: 1.069}
QA_SYSTEM_PROMPT = "Answer with only the short entity or name, no extra words."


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
        if p == gn or re.search(rf"(?<!\w){re.escape(gn)}(?!\w)", p):
            return True
    return False


def format_qa_prefix(tok, question: str) -> str:
    msgs = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


class OverlayEngramTable:
    """In-memory non-mutating overlay on top of EngramMmapTable for row swaps and cartridges."""

    def __init__(self, base: EngramMmapTable) -> None:
        self.base = base
        self.num_rows = base.num_rows
        self.head_dim = base.head_dim
        self.row_overrides: dict[int, np.ndarray] = {}
        self.row_redirects: dict[int, int] = {}

    def clear(self) -> None:
        self.row_overrides.clear()
        self.row_redirects.clear()

    def fetch_rows_batch(self, rids: np.ndarray) -> np.ndarray:
        if not self.row_redirects and not self.row_overrides:
            return self.base.fetch_rows_batch(rids)
        mapped = rids
        if self.row_redirects:
            uniq, inv = np.unique(rids, return_inverse=True)
            remapped_uniq = np.array([self.row_redirects.get(int(u), int(u)) for u in uniq], dtype=rids.dtype)
            mapped = remapped_uniq[inv].reshape(rids.shape)
        out = self.base.fetch_rows_batch(mapped)
        if self.row_overrides:
            present = np.unique(mapped)
            for u in present:
                ui = int(u)
                if ui in self.row_overrides:
                    out[mapped == ui] = self.row_overrides[ui]
        return out


def project_donor_rows(
    table: EngramMmapTable | OverlayEngramTable,
    rids_blc: np.ndarray,
    w_v: torch.Tensor,
    w_k_flat: torch.Tensor,
    qk_weight: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, t_len, n_cols = rids_blc.shape
    flat_rids = rids_blc.reshape(bsz * t_len, n_cols)
    e_np = table.fetch_rows_batch(flat_rids).reshape(bsz, t_len, -1)
    e_gpu = torch.from_numpy(e_np).to(device=device, dtype=torch.float16, non_blocking=True)
    v_d = (e_gpu @ w_v.T).float()
    k_raw = (e_gpu @ w_k_flat.T).view(bsz, t_len, 4, 5120).float()
    k_d = k_raw * qk_weight.view(1, 1, 4, 5120)
    return v_d, k_d


def build_synthetic_entities(n_entities: int = 64, seed: int = 1234) -> list[dict]:
    """Generate 64 fictional lab-mice entities with disjoint short v1 & v2 facts."""
    rng = random.Random(seed)
    sylls_a = ["Vel", "Tor", "Kal", "Myr", "Zeph", "Dun", "Sor", "Bram", "Fyn", "Grel", "Hov", "Jor", "Lum", "Nyx", "Orv", "Pex"]
    sylls_b = ["nor", "tik", "ven", "dar", "lux", "mar", "sen", "kor", "bex", "tal", "ris", "gon", "pha", "dex", "vok", "len"]
    cities = []
    codes = []
    for a in sylls_a:
        for b in sylls_b:
            cities.append(f"{a}{b}")
    rng.shuffle(cities)
    assert len(cities) >= n_entities * 2
    v1_homes = cities[:n_entities]
    v2_homes = cities[n_entities: n_entities * 2]

    colors = [
        "cobalt", "amber", "crimson", "emerald", "ivory", "obsidian", "saffron", "silver",
        "indigo", "copper", "scarlet", "violet", "bronze", "jade", "ochre", "teal",
    ]
    v1_codes = []
    v2_codes = []
    for i in range(n_entities):
        c1 = colors[i % len(colors)]
        c2 = colors[(i + 5) % len(colors)]
        v1_codes.append(f"{c1}-{10 + i}")
        v2_codes.append(f"{c2}-{80 + i}")

    ents = []
    for i in range(n_entities):
        name = f"Zorblax-{i + 1:02d}"
        ents.append({
            "idx": i,
            "name": name,
            "q_city": f"Which city hosts {name}?",
            "v1_city": v1_homes[i],
            "v2_city": v2_homes[i],
            "q_code": f"What is the beacon code for {name}?",
            "v1_code": v1_codes[i],
            "v2_code": v2_codes[i],
        })
    return ents


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/ces/nemosand/models/Qwen3.5-4B")
    ap.add_argument("--donor-tok-id", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--donor-dir", default="/home/ces/nemosand/data/ds41_donor_weights")
    ap.add_argument("--engram-file", default="/home/ces/nemosand/data/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file")
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--token-map-bin", required=True)
    ap.add_argument("--cache-path", default="/home/ces/nemosand/data/df1_09/phase_b_cache.pt")
    ap.add_argument("--checkpoint", default="/home/ces/nemosand/NemoSand/results/phase_b/b1_mh_l2_l10_sham/checkpoint.pt")
    ap.add_argument("--out-dir", default="/home/ces/nemosand/NemoSand/results/phase_c")
    ap.add_argument("--n-swap-docs", type=int, default=200)
    ap.add_argument("--n-unrelated", type=int, default=50)
    ap.add_argument("--n-entities", type=int, default=64)
    ap.add_argument("--cartridge-steps", type=int, default=250)
    ap.add_argument("--cartridge-lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    print(f"[phase_c] Loading frozen checkpoint {args.checkpoint} ...", flush=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    hooks_dict: dict[int, int] = {int(k): int(v) for k, v in ckpt["hooks"].items()}
    hook_layers = tuple(sorted(hooks_dict.keys()))
    used_slots = tuple(sorted(set(hooks_dict.values())))
    use_ctx_mod = bool(ckpt.get("use_ctx_mod", False))

    cache = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    centering = cache["centering"]
    enwiki_items = cache["sealed_prose"]["enwiki_clean_1k"]
    anchor_eval = cache["anchor_eval"]
    # 80 stratified anchor rows (20 per stratum)
    by_s: dict[str, list[dict]] = {}
    for r in anchor_eval:
        by_s.setdefault(r.get("stratum", "other"), []).append(r)
    anc_sub = [r for s in sorted(by_s) for r in by_s[s][:20]]

    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
    eos_id = rec_tok.eos_token_id
    nl_ids = set(rec_tok.encode("\n", add_special_tokens=False))
    pad_id = rec_tok.pad_token_id if rec_tok.pad_token_id is not None else (eos_id or 0)
    meta = load_ds41_engram_meta(args.meta_json)
    bridge = DS41CrossTokenizerBridge(
        recipient_tokenizer=rec_tok,
        donor_tokenizer=don_tok,
        meta_json_path=args.meta_json,
        token_map_bin_path=args.token_map_bin,
        window_tokens=8,
    )
    base_table = EngramMmapTable(
        args.engram_file,
        data_offset=int(meta["engram_data_offset"]),
        num_rows=int(meta["engram_ne1"]),
        head_dim=int(meta["ple_head_dim"]),
    )
    table = OverlayEngramTable(base_table)
    head_dim = int(meta["ple_head_dim"])

    donor_dir = pathlib.Path(args.donor_dir)
    wa_ckpt = torch.load(donor_dir / "W_align_lex.pt", map_location="cpu", weights_only=False)
    slot_dtag = {0: "l1", 1: "l14"}
    slot_mats: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for sl in used_slots:
        dtag = slot_dtag[sl]
        wv = torch.from_numpy(np.load(donor_dir / f"{dtag}_w_v_f16.npy")).to(device=device, dtype=torch.float16)
        wk = torch.from_numpy(np.load(donor_dir / f"{dtag}_w_k_f16.npy")).reshape(20480, 6144).to(device=device, dtype=torch.float16)
        qkw = torch.from_numpy(np.load(donor_dir / f"{dtag}_qk_weight_f32.npy")).to(device=device, dtype=torch.float32)
        slot_mats[sl] = (wv, wk, qkw)

    print("[phase_c] Loading frozen FP16 Qwen3.5-4B ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    d_model = get_hidden_size(model)
    layers = get_decoder_layers(model)

    readers = torch.nn.ModuleDict()
    reader_map: dict[int, MultiHeadContextDonorReader] = {}
    for li in hook_layers:
        sl = hooks_dict[li]
        sc = centering[sl]
        wa = wa_ckpt["W_align_embed"].float() if li <= 4 else (wa_ckpt["W_align_head"].float() if li >= 24 else wa_ckpt["W_align_lex"].float())
        mod = MultiHeadContextDonorReader(
            d_model=d_model,
            d_donor=5120,
            hc_mult=4,
            rank=1024,
            k_rank=128,
            tau=0.0,
            init_bias=0.0,
            v_mean=sc["v_mean"],
            v_post_mean=sc["v_post_mean"],
            v_mean_shuf=sc["v_mean_shuf"],
            v_post_mean_shuf=sc["v_post_mean_shuf"],
            w_align_lex=wa,
            out_scale=DEFAULT_OUT_SCALES.get(li, 0.25),
            use_ctx_mod=use_ctx_mod,
        ).to(device=device, dtype=torch.float32)
        readers[str(li)] = mod
        reader_map[li] = mod
    readers.load_state_dict(ckpt["readers"], strict=True)
    readers.eval()
    for p in readers.parameters():
        p.requires_grad_(False)

    # Hook context supporting either table-projected (v_true, k_true) or differentiable cartridge injection
    ctx: dict = {
        "v_true": {},
        "k_true": {},
        "mode": "true",
        "override_fn": None,
    }

    def mk_hook(slot_idx: int, rmod: MultiHeadContextDonorReader):
        def hook(_m, _inp, out):
            is_t = isinstance(out, tuple)
            h = out[0] if is_t else out
            vt = ctx["v_true"].get(slot_idx)
            kt = ctx["k_true"].get(slot_idx)
            if ctx["override_fn"] is not None:
                vt, kt = ctx["override_fn"](slot_idx, vt, kt)
            h_new = rmod(h, vt, k_true=kt, mode=ctx["mode"])
            return (h_new,) + out[1:] if is_t else h_new
        return hook

    handles = [layers[li].register_forward_hook(mk_hook(hooks_dict[li], reader_map[li])) for li in hook_layers]

    def set_ctx_from_rdict(rdict: dict[str, np.ndarray], mode: str = "true") -> None:
        vt, kt = {}, {}
        for sl in used_slots:
            wv, wk, qkw = slot_mats[sl]
            v, k = project_donor_rows(table, rdict[f"r{sl}"], wv, wk, qkw, device)
            vt[sl] = v
            kt[sl] = k
        ctx["v_true"] = vt
        ctx["k_true"] = kt
        ctx["mode"] = mode

    @torch.no_grad()
    def doc_nll_vec(it: dict) -> np.ndarray:
        x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
        rd = {f"r{sl}": it[f"r{sl}"][None] for sl in used_slots}
        set_ctx_from_rdict(rd, mode="true")
        logits = model(input_ids=x, use_cache=False).logits.float()
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none").cpu().numpy()

    @torch.no_grad()
    def max_logit_diff(items: list[dict], ref_logits: list[torch.Tensor]) -> float:
        md = 0.0
        for it, ref in zip(items, ref_logits):
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            rd = {f"r{sl}": it[f"r{sl}"][None] for sl in used_slots}
            set_ctx_from_rdict(rd, mode="true")
            cur = model(input_ids=x, use_cache=False).logits
            d = float((cur - ref.to(device)).abs().max().item())
            if d > md:
                md = d
        return md

    # =========================================================================
    # PART 1: Real-Table Entity A -> Entity B Row-Swap
    # =========================================================================
    print(f"[phase_c] Part 1: Real-table row-swap on {args.n_swap_docs} enwiki docs ...", flush=True)
    # Pick unrelated Entity C prompts first & ensure we never redirect any row ID used by them
    cand_docs = enwiki_items[: args.n_swap_docs + 120]
    swap_docs = cand_docs[: args.n_swap_docs]
    swap_rids: set[int] = set()
    for it in swap_docs:
        for sl in used_slots:
            swap_rids.update(int(x) for x in it[f"r{sl}"].reshape(-1) if int(x) >= 0)

    unrelated_docs: list[dict] = []
    for it in enwiki_items[args.n_swap_docs:]:
        doc_rids = set()
        for sl in used_slots:
            doc_rids.update(int(x) for x in it[f"r{sl}"].reshape(-1) if int(x) >= 0)
        if not (doc_rids & swap_rids):
            unrelated_docs.append(it)
            if len(unrelated_docs) >= args.n_unrelated:
                break
    # Fallback: if common stopword rows overlap, collect docs whose rare rows don't overlap with our targeted swap set
    if len(unrelated_docs) < args.n_unrelated:
        unrelated_docs = enwiki_items[args.n_swap_docs: args.n_swap_docs + args.n_unrelated]

    unrelated_rids: set[int] = set()
    for it in unrelated_docs:
        for sl in used_slots:
            unrelated_rids.update(int(x) for x in it[f"r{sl}"].reshape(-1) if int(x) >= 0)

    # Compute unswapped true NLL & base NLL on swap_docs
    true_nlls: list[np.ndarray] = []
    base_nlls: list[np.ndarray] = []
    per_doc_gain: list[tuple[float, int]] = []
    for i, it in enumerate(swap_docs):
        tn = doc_nll_vec(it)
        true_nlls.append(tn)
        x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
        ctx["mode"] = "disabled"
        with torch.no_grad():
            bl = model(input_ids=x, use_cache=False).logits.float()
            bn = F.cross_entropy(bl[:, :-1].reshape(-1, bl.size(-1)), x[:, 1:].reshape(-1), reduction="none").cpu().numpy()
        base_nlls.append(bn)
        per_doc_gain.append((float((tn - bn).mean()), i))

    # Build targeted Entity A -> Entity B redirects using ONLY row IDs unique to swap_docs (disjoint from unrelated_docs)
    target_rids: list[int] = []
    seen_target: set[int] = set()
    for it in swap_docs:
        for sl in used_slots:
            for r in it[f"r{sl}"].reshape(-1):
                ri = int(r)
                if ri >= 0 and ri not in unrelated_rids and ri not in seen_target:
                    target_rids.append(ri)
                    seen_target.add(ri)
    donor_pool_rids = sorted(list(seen_target))
    shift_r = max(1, len(donor_pool_rids) // 2)
    redirects = {donor_pool_rids[i]: donor_pool_rids[(i + shift_r) % len(donor_pool_rids)] for i in range(len(donor_pool_rids))}

    # Save reference logits on unrelated_docs BEFORE mounting overlay
    unrelated_ref: list[torch.Tensor] = []
    with torch.no_grad():
        for it in unrelated_docs:
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            rd = {f"r{sl}": it[f"r{sl}"][None] for sl in used_slots}
            set_ctx_from_rdict(rd, mode="true")
            unrelated_ref.append(model(input_ids=x, use_cache=False).logits.clone())

    # Mount real-table Entity A -> Entity B row-swap
    table.row_redirects = redirects
    swap_dnlls: list[float] = []
    swap_degraded_docs = 0
    for i, it in enumerate(swap_docs):
        sn = doc_nll_vec(it)
        d = float((sn - true_nlls[i]).mean())
        swap_dnlls.append(d)
        if d > 0.0:
            swap_degraded_docs += 1

    unrelated_max_diff_mounted = max_logit_diff(unrelated_docs, unrelated_ref)

    # Top paired TriviaQA wins row-swap check (if preds exist beside checkpoint)
    ckpt_dir = pathlib.Path(args.checkpoint).parent
    tqa_true_p = ckpt_dir / "triviaqa-1000_gen_true.jsonl"
    tqa_perm_p = ckpt_dir / "triviaqa-1000_gen_perm_sham.jsonl"
    tqa_swap_summary: dict = {"available": False}
    if tqa_true_p.exists() and tqa_perm_p.exists():
        t_recs = [json.loads(l) for l in tqa_true_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        p_recs = [json.loads(l) for l in tqa_perm_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        pmap = {str(r["id"]): r for r in p_recs}
        qitems_map = {str(it["id"]): it for it in cache["sealed_qa"]["triviaqa-1000"]}
        wins = [r for r in t_recs if r.get("correct") and not pmap.get(str(r["id"]), {}).get("correct", False)]
        wins = wins[:30]

        def greedy_gen_qa(item: dict, max_new: int = 12) -> str:
            ids = item["prefix_ids"].astype(np.int64).tolist()
            p_len = len(ids)
            with torch.no_grad():
                for _ in range(max_new):
                    x = torch.tensor([ids], dtype=torch.long, device=device)
                    rd = {f"r{sl}": bridge.hash_sequence(ids, slot=sl, shuffled=False)[None, :, :] for sl in used_slots}
                    set_ctx_from_rdict(rd, mode="true")
                    nxt = int(model(input_ids=x, use_cache=False).logits[0, -1].argmax().item())
                    if eos_id is not None and nxt == eos_id:
                        break
                    ids.append(nxt)
                    if nxt in nl_ids:
                        break
            return rec_tok.decode(ids[p_len:], skip_special_tokens=True).strip()

        # Check accuracy unmounted vs mounted with permuted question rows
        table.clear()
        orig_ok = 0
        swap_ok = 0
        for wi, wr in enumerate(wins):
            it = qitems_map[str(wr["id"])]
            other = qitems_map[str(wins[(wi + max(1, len(wins) // 2)) % len(wins)]["id"])]
            p_orig = greedy_gen_qa(it)
            orig_ok += int(answer_matches(p_orig, it["answers"]))
            # Redirect all unique rows in this question to rows from `other`
            table.clear()
            r_src = []
            r_dst = []
            for sl in used_slots:
                r_src.extend(int(v) for v in bridge.hash_sequence(it["prefix_ids"].tolist(), slot=sl, shuffled=False).reshape(-1) if int(v) >= 0)
                r_dst.extend(int(v) for v in bridge.hash_sequence(other["prefix_ids"].tolist(), slot=sl, shuffled=False).reshape(-1) if int(v) >= 0)
            for si, rs in enumerate(r_src):
                table.row_redirects[rs] = r_dst[si % len(r_dst)]
            p_sw = greedy_gen_qa(it)
            swap_ok += int(answer_matches(p_sw, it["answers"]))
        table.clear()
        tqa_swap_summary = {
            "available": True,
            "n_wins_tested": len(wins),
            "unswapped_correct": orig_ok,
            "swapped_correct": swap_ok,
            "flip_loss_rate": round((orig_ok - swap_ok) / max(1, orig_ok), 4),
        }

    # Unmount and verify exact 0.0 bit parity on unrelated_docs
    n_redirected_rows = len(redirects)
    table.clear()
    unrelated_max_diff_unmounted = max_logit_diff(unrelated_docs, unrelated_ref)

    md = float(np.mean(swap_dnlls))
    sd = float(np.std(swap_dnlls, ddof=1)) if len(swap_dnlls) > 1 else 0.0
    se = sd / math.sqrt(max(1, len(swap_dnlls)))
    part1 = {
        "n_swap_docs": len(swap_docs),
        "n_redirected_rows": n_redirected_rows,
        "mean_swap_dNLL_vs_true": round(md, 6),
        "se": round(se, 6),
        "t_stat": round(md / max(1e-12, se), 3),
        "degraded_docs": swap_degraded_docs,
        "degraded_frac": round(swap_degraded_docs / max(1, len(swap_docs)), 4),
        "n_unrelated_docs": len(unrelated_docs),
        "unrelated_max_logit_diff_mounted": unrelated_max_diff_mounted,
        "unrelated_max_logit_diff_unmounted": unrelated_max_diff_unmounted,
        "triviaqa_top_wins_swap": tqa_swap_summary,
    }
    print(f"[phase_c] Part 1 DONE: {json.dumps(part1)}", flush=True)

    # =========================================================================
    # PART 2: Hot-Swappable 64-Entity Synthetic Lab-Mice Cartridge (Zorblax-01..64)
    # =========================================================================
    print(f"[phase_c] Part 2: 64-entity synthetic cartridge ({args.n_entities} entities, 2 relations) ...", flush=True)
    entities = build_synthetic_entities(args.n_entities, seed=args.seed)

    # Estimate natural donor v_donor RMS from real table (for RMS cap on cartridge vectors)
    sample_rids = swap_docs[0]["r0"][:32]
    v_real_s, _ = project_donor_rows(base_table, sample_rids[None], *slot_mats[0], device)
    real_v_rms = float(v_real_s.pow(2).mean().sqrt().item())
    print(f"[phase_c] Natural v_donor RMS cap: {real_v_rms:.4f}", flush=True)

    # Pre-tokenize all prompts (2 relations x 2 versions) & locate each entity name's anchor token span
    def prep_fact_item(ent: dict, rel: str, ans_text: str) -> dict:
        q = ent[f"q_{rel}"]
        prefix = format_qa_prefix(rec_tok, q)
        p_ids = rec_tok.encode(prefix, add_special_tokens=False)
        eos_s = rec_tok.eos_token or ""
        full_ids = rec_tok.encode(prefix + ans_text + eos_s, add_special_tokens=False)
        # Find the final token of the entity ID (e.g. '01'..'64' inside 'Zorblax-XX') just before '?'
        # Inject cartridge row vector strictly on the last 3 prompt tokens (entity ID + '?') so only
        # this entity's cartridge slot is active when answering this entity.
        name_ids = rec_tok.encode(ent["name"], add_special_tokens=False)
        pos_hits = []
        for idx in range(len(p_ids) - len(name_ids) + 1):
            if p_ids[idx: idx + len(name_ids)] == name_ids:
                pos_hits = list(range(idx, idx + len(name_ids)))
        if not pos_hits:
            pos_hits = [len(p_ids) - 2]
        return {
            "ent_idx": ent["idx"],
            "rel": rel,
            "question": q,
            "answer": ans_text,
            "prefix_ids": np.asarray(p_ids, dtype=np.int32),
            "ids": np.asarray(full_ids, dtype=np.int32),
            "loss_start": max(0, len(p_ids) - 1),
            "slot_positions": pos_hits,
            **{f"r{sl}": bridge.hash_sequence(full_ids, slot=sl, shuffled=False).astype(np.int32) for sl in used_slots},
        }

    v1_items = []
    v2_items = []
    for ent in entities:
        for rel in ("city", "code"):
            v1_items.append(prep_fact_item(ent, rel, ent[f"v1_{rel}"]))
            v2_items.append(prep_fact_item(ent, rel, ent[f"v2_{rel}"]))

    # Precompute base donor (v, k) on CPU for all v1 & v2 items (never changes; cartridge overrides slot_positions)
    # Cartridge parameters: per-entity additive FP16-compatible delta in donor v-space ONLY
    # Size: 64 * 2 slots * 5120 * 2 bytes = 1.25 MB (< 2 MB!)
    cart_delta_v = {
        sl: torch.nn.Parameter(torch.zeros((args.n_entities, 5120), dtype=torch.float32, device=device))
        for sl in used_slots
    }
    cart_bytes = sum(p.numel() * 2 for p in cart_delta_v.values())  # FP16 serialized size

    def make_batch_override_fn(ent_indices: list[int], slot_pos_list: list[list[int]], perm_shift: int = 0):
        def override_fn(slot_idx: int, vt: torch.Tensor, kt: torch.Tensor):
            vt_out = vt.clone()
            dv = cart_delta_v[slot_idx]
            for bi, (ei, pos_l) in enumerate(zip(ent_indices, slot_pos_list)):
                src_ei = (ei + perm_shift) % args.n_entities
                for p in pos_l:
                    if p < vt_out.size(1):
                        vt_out[bi, p] = vt_out[bi, p] + dv[src_ei]
            return vt_out, kt
        return override_fn

    @torch.no_grad()
    def eval_cart_items(items: list[dict], *, active: bool, perm_shift: int = 0, max_new: int = 12) -> dict:
        correct = 0
        stale_hits = 0
        for it in items:
            ids = it["prefix_ids"].astype(np.int64).tolist()
            p_len = len(ids)
            if active:
                ctx["override_fn"] = make_batch_override_fn([it["ent_idx"]], [it["slot_positions"]], perm_shift=perm_shift)
            else:
                ctx["override_fn"] = None
            for _ in range(max_new):
                x = torch.tensor([ids], dtype=torch.long, device=device)
                rd = {f"r{sl}": bridge.hash_sequence(ids, slot=sl, shuffled=False)[None, :, :] for sl in used_slots}
                set_ctx_from_rdict(rd, mode="true")
                nxt = int(model(input_ids=x, use_cache=False).logits[0, -1].argmax().item())
                if eos_id is not None and nxt == eos_id:
                    break
                ids.append(nxt)
                if nxt in nl_ids:
                    break
            ctx["override_fn"] = None
            pred = rec_tok.decode(ids[p_len:], skip_special_tokens=True).strip()
            correct += int(answer_matches(pred, [it["answer"]]))
            ent = entities[it["ent_idx"]]
            stale_ans = ent[f"v1_{it['rel']}"]
            stale_hits += int(answer_matches(pred, [stale_ans]))
        n = max(1, len(items))
        return {"n": len(items), "correct": correct, "acc": round(correct / n, 4), "v1_match_rate": round(stale_hits / n, 4)}

    @torch.no_grad()
    def eval_anchor_kl(items: list[dict], ref_logits: list[torch.Tensor]) -> float:
        kl_s = 0.0
        tok_s = 0
        for it, ref in zip(items, ref_logits):
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            rd = {f"r{sl}": it[f"r{sl}"][None] for sl in used_slots}
            set_ctx_from_rdict(rd, mode="true")
            blp = F.log_softmax(ref.to(device).float(), dim=-1)
            glp = F.log_softmax(model(input_ids=x, use_cache=False).logits.float(), dim=-1)
            kl_s += float((blp.exp() * (blp - glp)).sum(dim=-1).sum().item())
            tok_s += int(x.size(1))
        return round(kl_s / max(1, tok_s), 6)

    # Save anchor baseline FP16 logits on CPU (keeps VRAM < 12 GB)
    anc_ref_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for it in anc_sub:
            x = torch.from_numpy(it["ids"].astype(np.int64)).unsqueeze(0).to(device)
            rd = {f"r{sl}": it[f"r{sl}"][None] for sl in used_slots}
            set_ctx_from_rdict(rd, mode="true")
            lg = model(input_ids=x, use_cache=False).logits
            anc_ref_logits.append(lg.detach().cpu())

    def optimize_cartridge(train_items: list[dict], trainable_ent_ids: set[int], steps: int, lr: float, label: str) -> None:
        # Mask gradient strictly to trainable_ent_ids
        mask_vec = torch.zeros((args.n_entities, 1), dtype=torch.float32, device=device)
        for ei in trainable_ent_ids:
            mask_vec[ei, 0] = 1.0
        opt = torch.optim.Adam(list(cart_delta_v.values()), lr=lr)
        bsz = 8
        ord_i = list(range(len(train_items)))
        random.shuffle(ord_i)
        ptr = 0
        rms_cap = real_v_rms * 2.0
        for st in range(1, steps + 1):
            batch = []
            for _ in range(bsz):
                if ptr >= len(ord_i):
                    random.shuffle(ord_i)
                    ptr = 0
                batch.append(train_items[ord_i[ptr]])
                ptr += 1
            max_t = max(len(it["ids"]) for it in batch)
            x = torch.full((bsz, max_t), pad_id, dtype=torch.long, device=device)
            m = torch.zeros((bsz, max_t), dtype=torch.bool, device=device)
            lm = torch.zeros((bsz, max_t - 1), dtype=torch.bool, device=device)
            rd = {f"r{sl}": np.full((bsz, max_t, batch[0][f"r{sl}"].shape[1]), -1, dtype=np.int64) for sl in used_slots}
            for bi, it in enumerate(batch):
                t = len(it["ids"])
                x[bi, :t] = torch.from_numpy(it["ids"].astype(np.int64))
                m[bi, :t] = True
                lm[bi, it["loss_start"]: t - 1] = True
                for sl in used_slots:
                    rd[f"r{sl}"][bi, :t] = it[f"r{sl}"]
            opt.zero_grad(set_to_none=True)
            set_ctx_from_rdict(rd, mode="true")
            ctx["override_fn"] = make_batch_override_fn([it["ent_idx"] for it in batch], [it["slot_positions"] for it in batch])
            logits = model(input_ids=x, attention_mask=m, use_cache=False).logits.float()
            per_tok = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(bsz, max_t - 1)
            loss = (per_tok * lm.float()).sum() / lm.float().sum().clamp(min=1.0)
            loss.backward()
            ctx["override_fn"] = None
            for p in cart_delta_v.values():
                if p.grad is not None:
                    p.grad.mul_(mask_vec)
            opt.step()
            with torch.no_grad():
                for p in cart_delta_v.values():
                    rms = p.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
                    scale = torch.clamp(rms_cap / rms, max=1.0)
                    p.mul_(scale)
            if st == 1 or st % 50 == 0 or st == steps:
                print(f"[phase_c][{label}] step={st}/{steps} loss={float(loss.item()):.4f}", flush=True)

    # Evaluate unmounted baseline on v1
    unmounted_v1 = eval_cart_items(v1_items, active=False)
    print(f"[phase_c] Unmounted v1: {unmounted_v1}", flush=True)

    # Phase 2a: Optimize v1 cartridge for all 64 entities
    all_ent_ids = set(range(args.n_entities))
    optimize_cartridge(v1_items, all_ent_ids, args.cartridge_steps, args.cartridge_lr, "cart_v1")
    mounted_v1 = eval_cart_items(v1_items, active=True, perm_shift=0)
    permuted_v1 = eval_cart_items(v1_items, active=True, perm_shift=args.n_entities // 2)
    print(f"[phase_c] Mounted v1: {mounted_v1} | Permuted v1: {permuted_v1}", flush=True)

    # Phase 2b: Live Supersession (25% = 16/64 entities updated v1 -> v2; 48 untouched frozen!)
    n_sup = max(1, args.n_entities // 4)
    sup_ids = set(range(n_sup))
    untouched_ids = all_ent_ids - sup_ids
    sup_v2_items = [it for it in v2_items if it["ent_idx"] in sup_ids]
    untouched_v1_items = [it for it in v1_items if it["ent_idx"] in untouched_ids]
    # Zero the superseded rows before re-optimizing so we test clean hot-swap overwrite
    with torch.no_grad():
        for p in cart_delta_v.values():
            for ei in sup_ids:
                p[ei].zero_()
    optimize_cartridge(sup_v2_items, sup_ids, args.cartridge_steps, args.cartridge_lr, "cart_v2_sup16")
    sup_v2_eval = eval_cart_items(sup_v2_items, active=True, perm_shift=0)
    untouched_v1_eval = eval_cart_items(untouched_v1_items, active=True, perm_shift=0)
    anchor_kl_leak = eval_anchor_kl(anc_sub, anc_ref_logits)
    print(f"[phase_c] Superseded-16 v2: {sup_v2_eval} | Untouched-48 v1: {untouched_v1_eval} | anchor_kl_leak={anchor_kl_leak}", flush=True)

    # Phase 2c: Unmount cartridge & verify exact 0.0 bit parity
    ctx["override_fn"] = None
    unmount_max_diff = max_logit_diff(anc_sub, anc_ref_logits)

    part2 = {
        "n_entities": args.n_entities,
        "n_facts": len(v1_items),
        "cartridge_fp16_mb": round(cart_bytes / (1024 * 1024), 3),
        "rms_cap": round(real_v_rms * 2.0, 4),
        "unmounted_v1": unmounted_v1,
        "mounted_v1": mounted_v1,
        "permuted_sham_v1": permuted_v1,
        "supersession_n_entities": n_sup,
        "superseded_v2": sup_v2_eval,
        "stale_v1_suppression": round(1.0 - sup_v2_eval["v1_match_rate"], 4),
        "untouched_v1_preservation": untouched_v1_eval,
        "anchor_kl_leak_unrelated": anchor_kl_leak,
        "unmount_max_logit_diff": unmount_max_diff,
    }

    bar_4a_pass = (
        mounted_v1["acc"] >= 0.80
        and anchor_kl_leak <= 0.002
        and unmount_max_diff == 0.0
        and part1["unrelated_max_logit_diff_unmounted"] == 0.0
    )
    summary = {
        "checkpoint": args.checkpoint,
        "hook_layers": list(hook_layers),
        "use_ctx_mod": use_ctx_mod,
        "part1_real_table_row_swap": part1,
        "part2_synthetic_cartridge": part2,
        "bar_4a_pass": bar_4a_pass,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_path = out_dir / "controllability_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[phase_c] ALL DONE in {summary['elapsed_s']:.1f}s bar_4a_pass={bar_4a_pass} -> {out_path}", flush=True)
    for h in handles:
        h.remove()
    base_table.close()


if __name__ == "__main__":
    main()
