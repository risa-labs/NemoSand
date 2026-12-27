"""Control 1: Value-Channel vs. Native-Softmax Multi-Token KV Positive Control (Qwen/Qwen3.5-4B).

Isolates the exact write/readout channel capacity with GOLD ROUTING FORCED (zero retrieval confound)
on 32 unseen synthetic facts (16 short codes + 16 multi-token entity names), each with:
  - v1 and v2 values (all strictly < 16 tokens + EOS)
  - Canonical prompt wording (used when fitting) AND Unseen Paraphrase wording (never seen during fit)

Compares 6 mechanisms on 100% frozen FP16 Qwen/Qwen3.5-4B (Volta sm_70 safe, zero BF16):
  - arm0_text_copy              : Fact sentence prepended in prompt text (native copying upper bound)
  - arm1a_b4_xattn_vslot_cap    : Forced 1-vector 5120-d slot through frozen b4_xattn (L7+L15), 2x RMS cap
  - arm1a_b4_xattn_vslot_uncap  : Same as 1a without RMS cap (tests if norm cap was the bottleneck)
  - arm1b_direct_resid_ent      : Unconstrained single 2560-d residual vector at L7+L15 (entity span)
  - arm1b_direct_resid_ans      : Unconstrained single 2560-d residual vector at L7+L15 (answer-start + decode)
  - arm2a_compiled_kv_full      : Zero-opt compiled native KV prefix (full_attn + DeltaNet state)
  - arm2a_compiled_kv_attn_only : Zero-opt compiled native KV prefix (8 full_attn layers ONLY, 0 DeltaNet state)
  - arm2b_opt_m4_kv_attn_only   : Optimized M=4 latent KV cartridge in 8 full_attn layers ONLY (128 KB FP16/fact)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import string
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from engram_graft.torch_reader import CausalEngramCrossAttnReader

QA_SYSTEM_PROMPT = "Answer with only the short entity or name, no extra words."
FULL_ATTN_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
B4_OUT_SCALES = {7: 0.148, 15: 0.2075}


def normalize_answer(s: str) -> str:
    s = s.lower().strip()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def answer_matches(pred: str, gold: str) -> bool:
    p = normalize_answer(pred)
    g = normalize_answer(gold)
    if not p or not g:
        return False
    return p == g or bool(re.search(rf"(?<!\w){re.escape(g)}(?!\w)", p))


def format_qa_prefix(tok, question: str) -> str:
    msgs = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def build_control1_facts() -> list[dict]:
    """32 unseen synthetic facts: 16 short fictional codes + 16 multi-token fictional names."""
    short_v1 = [
        "Velnor", "Tarsk", "Kovren", "Myrth", "Zephia", "Dunmar", "Sorven", "Bramor",
        "Fynlux", "Grelen", "Hovdar", "Jortik", "Lumvex", "Nyxora", "Orvsen", "Pexgon",
    ]
    short_v2 = [
        "Kaldex", "Velmar", "Torpha", "Myrlen", "Zephkor", "Dunris", "Sorbex", "Bramtal",
        "Fynvok", "Greldar", "Hovlux", "Jorsen", "Lumgon", "Nyxpha", "Orvtik", "Pexnor",
    ]
    multi_v1 = [
        "Horace Manning Haynes", "Virginia Elena Haviland", "Arthur Philip Aldridge", "Clara Beatrice Holloway",
        "Edmund Walter Prescott", "Evelyn Martha Sinclair", "Frederick Owen Whitaker", "Hannah Louise Caldwell",
        "Leonard George Mercer", "Margaret Ann Thornton", "Nathaniel Ross Sterling", "Patricia Ellen Bradshaw",
        "Raymond Charles Lindholm", "Rebecca Claire Ashworth", "Theodore Grant Halstead", "Victoria Grace Pemberton",
    ]
    multi_v2 = [
        "albert Thomas Kingsley", "Beatrice Nora Waverly", "Cornelius Hugh Penrose", "Dorothy Mae Hawthorne",
        "Franklin Dean Gallagher", "Genevieve Rose Kensington", "Harrison Cole Beaumont", "Isabelle Faye Carmichael",
        "Julian Scott Davenport", "Katherine Mae Rutherford", "Lawrence Neil Montgomery", "Miriam Ruth Castleton",
        "Nicholas Paul Worthington", "Ophelia Jane Blackwood", "Sebastian Reid Fairweather", "Winifred Jean Hollingsworth",
    ]
    # Capitalize cleanly
    multi_v2[0] = "Albert Thomas Kingsley"

    facts: list[dict] = []
    for i in range(16):
        ent = f"Zorblax-{i + 1:02d}"
        facts.append({
            "id": f"short_{i + 1:02d}",
            "group": "short",
            "entity": ent,
            "q_canon": f"Which city hosts {ent}?",
            "q_para": f"Where is {ent} located?",
            "v1": short_v1[i],
            "v2": short_v2[i],
            "fact_v1": f"Fact: {ent} is located in the city of {short_v1[i]}.\n",
            "fact_v2": f"Fact: {ent} is located in the city of {short_v2[i]}.\n",
        })
    for i in range(16):
        ent = f"Quoril-{i + 1:02d}"
        facts.append({
            "id": f"multi_{i + 1:02d}",
            "group": "multi",
            "entity": ent,
            "q_canon": f"Who directs the {ent} archive?",
            "q_para": f"Name the director of {ent}.",
            "v1": multi_v1[i],
            "v2": multi_v2[i],
            "fact_v1": f"Fact: The director of the {ent} archive is {multi_v1[i]}.\n",
            "fact_v2": f"Fact: The director of the {ent} archive is {multi_v2[i]}.\n",
        })
    return facts


def find_subseq(seq: list[int], sub: list[int]) -> list[int]:
    for i in range(len(seq) - len(sub) + 1):
        if seq[i: i + len(sub)] == sub:
            return list(range(i, i + len(sub)))
    return [max(0, len(seq) - 10)]


def clone_cache(cache: DynamicCache, config, *, zero_linear_states: bool = False) -> DynamicCache:
    """Cleanly clone a transformers 5.x hybrid DynamicCache (Qwen3.5 full_attn + GatedDeltaNet).

    When ``zero_linear_states=True``, builds a fresh DynamicCache containing ONLY the 8
    ``full_attention`` layers' K/V tensors; all 24 DeltaNet linear layers remain freshly
    uninitialized (strictly zero conv_state and zero recurrent_state).
    """
    tc = getattr(config, "text_config", config)
    new_c = DynamicCache(config=tc)
    for li, old_lyr in enumerate(cache.layers):
        if li in FULL_ATTN_LAYERS:
            if getattr(old_lyr, "is_initialized", False) and old_lyr.keys is not None:
                new_c.update(old_lyr.keys.detach().clone(), old_lyr.values.detach().clone(), li)
        elif not zero_linear_states:
            dst = new_c.layers[li]
            dst.device = old_lyr.device
            dst.dtype = old_lyr.dtype
            dst.record_past = old_lyr.record_past
            dst.cumulative_length_linear = old_lyr.cumulative_length_linear.detach().clone()
            for s_idx in range(old_lyr.number_of_states):
                dst.is_conv_states_initialized[s_idx] = old_lyr.is_conv_states_initialized[s_idx]
                dst.is_recurrent_states_initialized[s_idx] = old_lyr.is_recurrent_states_initialized[s_idx]
                dst.has_previous_state[s_idx] = old_lyr.has_previous_state[s_idx]
                dst.conv_kernel_size[s_idx] = old_lyr.conv_kernel_size[s_idx]
                if old_lyr.conv_states[s_idx] is not None:
                    dst.conv_states[s_idx] = old_lyr.conv_states[s_idx].detach().clone()
                if old_lyr.recurrent_states[s_idx] is not None:
                    dst.recurrent_states[s_idx] = old_lyr.recurrent_states[s_idx].detach().clone()
    return new_c


def make_latent_kv_cache(
    config,
    k_params: dict[int, torch.Tensor],
    v_params: dict[int, torch.Tensor],
    dtype: torch.dtype,
) -> DynamicCache:
    """Build a fresh differentiable DynamicCache holding ONLY the 8 full_attention layers' latent KV."""
    tc = getattr(config, "text_config", config)
    c = DynamicCache(config=tc)
    for li in FULL_ATTN_LAYERS:
        c.update(k_params[li].to(dtype=dtype), v_params[li].to(dtype=dtype), li)
    return c


def forward_with_cache(
    model,
    input_ids: torch.Tensor,
    cache: DynamicCache | None,
    *,
    use_cache: bool = True,
):
    """Forward pass that ALWAYS derives RoPE & causal-mask position_ids from full_attention layer 3.

    In Qwen3.5's hybrid DynamicCache, layer 0 is a LinearAttentionLayer whose cumulative_length_linear
    is 0 when DeltaNet states are omitted (Arm 2a attn-only and Arm 2b latent KV). Passing explicit
    position_ids offset by ``cache.get_seq_length(FULL_ATTN_LAYERS[0])`` ensures every query token
    causally attends to all M cached full-attention KV slots on both prefill and decode steps.
    """
    if cache is None:
        return model(input_ids=input_ids, use_cache=use_cache)
    past_seen = int(cache.get_seq_length(FULL_ATTN_LAYERS[0]))
    pos = (
        torch.arange(past_seen, past_seen + input_ids.size(1), device=input_ids.device, dtype=torch.long)
        .unsqueeze(0)
        .expand(input_ids.size(0), -1)
    )
    return model(input_ids=input_ids, position_ids=pos, cache=cache, use_cache=use_cache)


def pack_qa_batch(rec_tok, eos_id: int, eos_s: str, items: list[tuple[str, str]], device: torch.device):
    """Right-pad a batch of (q_canon, ans) pairs; causal attention keeps pre-pad logits exact."""
    seqs: list[list[int]] = []
    ls_list: list[int] = []
    end_list: list[int] = []
    p_ids_list: list[list[int]] = []
    for q, ans in items:
        pfx = format_qa_prefix(rec_tok, q)
        p_ids = rec_tok.encode(pfx, add_special_tokens=False)
        f_ids = rec_tok.encode(pfx + ans + eos_s, add_special_tokens=False)
        p_ids_list.append(p_ids)
        seqs.append(f_ids)
        ls_list.append(len(p_ids) - 1)
        end_list.append(len(f_ids))
    max_l = max(end_list)
    pad = int(eos_id if eos_id is not None else 0)
    x = torch.full((len(seqs), max_l), pad, dtype=torch.long, device=device)
    for b, s in enumerate(seqs):
        x[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    return x, ls_list, end_list, p_ids_list


def summarize_records(recs: list[dict]) -> dict:
    def _agg(sub: list[dict]) -> dict:
        n = max(1, len(sub))
        return {
            "n": len(sub),
            "v1_canon": round(sum(r["v1_canon_ok"] for r in sub) / n, 4),
            "v1_para": round(sum(r["v1_para_ok"] for r in sub) / n, 4),
            "v2_canon": round(sum(r["v2_canon_ok"] for r in sub) / n, 4),
            "v2_para": round(sum(r["v2_para_ok"] for r in sub) / n, 4),
            "flip_canon": round(sum(r["flip_canon"] for r in sub) / n, 4),
            "flip_para": round(sum(r["flip_para"] for r in sub) / n, 4),
            "stale_v1_canon": round(sum(r["stale_v1_canon"] for r in sub) / n, 4),
            "stale_v1_para": round(sum(r["stale_v1_para"] for r in sub) / n, 4),
            "mean_loss_start": round(float(np.mean([r["loss_start"] for r in sub])), 4),
            "mean_loss_end": round(float(np.mean([r["loss_end"] for r in sub])), 4),
            "mean_write_s": round(float(np.mean([r["write_s"] for r in sub])), 3),
        }

    return {
        "all": _agg(recs),
        "short": _agg([r for r in recs if r["group"] == "short"]),
        "multi": _agg([r for r in recs if r["group"] == "multi"]),
        "samples": [
            {
                "id": r["id"],
                "v1_gold": r["v1_gold"],
                "v1_canon_pred": r["v1_canon_pred"],
                "v1_para_pred": r["v1_para_pred"],
                "v2_gold": r["v2_gold"],
                "v2_canon_pred": r["v2_canon_pred"],
                "v2_para_pred": r["v2_para_pred"],
            }
            for r in ([x for x in recs if x["group"] == "short"][:2] + [x for x in recs if x["group"] == "multi"][:2])
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/ces/nemosand/models/Qwen3.5-4B")
    ap.add_argument("--cache-path", default="/home/ces/nemosand/data/df1_09/phase_b_cache.pt")
    ap.add_argument("--b4-ckpt", default="/home/ces/nemosand/NemoSand/results/phase_b/b4_xattn_v3_l7_l15/checkpoint.pt")
    ap.add_argument("--out-dir", default="/home/ces/nemosand/NemoSand/results/control1")
    ap.add_argument("--opt-steps", type=int, default=100)
    ap.add_argument("--opt-lr", type=float, default=0.05)
    ap.add_argument("--opt-batch-size", type=int, default=16)
    ap.add_argument("--m-kv", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument("--n-per-group", type=int, default=16)
    ap.add_argument("--smoke-only", action="store_true")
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

    print("[control1] Loading frozen FP16 Qwen3.5-4B ...", flush=True)
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    eos_id = rec_tok.eos_token_id
    eos_s = rec_tok.eos_token or ""
    nl_ids = set(rec_tok.encode("\n", add_special_tokens=False))
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers

    # Load frozen B4 reader (L7 + L15) for Arm 1a
    print(f"[control1] Loading frozen B4 reader {args.b4_ckpt} ...", flush=True)
    b4_ckpt = torch.load(args.b4_ckpt, map_location="cpu", weights_only=False)
    cache_data = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    b4_readers: dict[int, CausalEngramCrossAttnReader] = {}
    for li, sl in [(7, 0), (15, 1)]:
        sc = cache_data["centering"][sl]
        mod = CausalEngramCrossAttnReader(
            d_model=2560, d_donor=5120, hc_mult=4, n_heads=8, d_k=64, d_v=128,
            init_null_logit=1.0, init_self_bias=1.0,
            v_mean=sc["v_mean"], v_post_mean=sc["v_post_mean"],
            v_mean_shuf=sc["v_mean_shuf"], v_post_mean_shuf=sc["v_post_mean_shuf"],
            out_scale=B4_OUT_SCALES[li],
        ).to(device=device, dtype=torch.float32)
        b4_readers[li] = mod
    md_tmp = torch.nn.ModuleDict({str(k): v for k, v in b4_readers.items()})
    md_tmp.load_state_dict(b4_ckpt["readers"], strict=True)
    md_tmp.eval()
    for p in md_tmp.parameters():
        p.requires_grad_(False)

    # 16 held-out anchor prompts (4 per stratum, <=128 tokens)
    by_s: dict[str, list[dict]] = {}
    for r in cache_data["anchor_eval"]:
        by_s.setdefault(r.get("stratum", "other"), []).append(r)
    anc_items = [r for s in sorted(by_s) for r in by_s[s][:4]]
    anc_ref_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for it in anc_items:
            x = torch.from_numpy(it["ids"][:128].astype(np.int64)).unsqueeze(0).to(device)
            anc_ref_logits.append(model(input_ids=x, use_cache=False).logits.detach().cpu())

    # Smoke-check DynamicCache structure, exact full-cache parity, DeltaNet zeroing, causal mask, & autograd
    with torch.no_grad():
        s_ids = torch.tensor([rec_tok.encode("Fact: Zorblax-01 is in Velnor.\n", add_special_tokens=False)], device=device)
        q_s = torch.tensor([rec_tok.encode("Where is Zorblax-01?", add_special_tokens=False)], device=device)
        full_ref_lg = model(input_ids=torch.cat([s_ids, q_s], dim=1), use_cache=False).logits[:, s_ids.size(1):]
        s_out = model(input_ids=s_ids, use_cache=True)
        c_full = s_out.cache
        c_type = type(c_full).__name__
        print(
            f"[control1] Cache probe: type={c_type} len(l0)={c_full.get_seq_length(0)} "
            f"len(l3)={c_full.get_seq_length(3)} n_layers={len(c_full.layers)}",
            flush=True,
        )
        # 1. Full clone exact parity vs uncached concatenation
        c_full_cl = clone_cache(c_full, model.config, zero_linear_states=False)
        lg_full_cl = forward_with_cache(model, q_s, c_full_cl, use_cache=True).logits
        full_diff = float((lg_full_cl - full_ref_lg).abs().max().item())
        full_top1 = bool((lg_full_cl.argmax(-1) == full_ref_lg.argmax(-1)).all().item())
        assert full_diff < 0.25 and full_top1, f"Full cache clone parity failed: max_diff={full_diff} top1={full_top1}"
        print(f"[control1] Check 1 PASSED: Arm 2a full cache parity max_diff={full_diff:.6f} top1_match={full_top1}", flush=True)

        # 2. Attn-only clone: verify ALL 24 linear layers are strictly empty AND query token 0 attends to cache
        c_ao = clone_cache(c_full, model.config, zero_linear_states=True)
        for li in range(len(c_ao.layers)):
            if li not in FULL_ATTN_LAYERS:
                assert c_ao.layers[li].conv_states[0] is None and c_ao.layers[li].recurrent_states[0] is None, (
                    f"Linear layer {li} not cleanly zeroed!"
                )
        lg_ao_1 = forward_with_cache(model, q_s, clone_cache(c_ao, model.config, zero_linear_states=True), use_cache=True).logits
        c_ao_pert = clone_cache(c_ao, model.config, zero_linear_states=True)
        c_ao_pert.layers[3].values = c_ao_pert.layers[3].values + 1.0
        lg_ao_2 = forward_with_cache(model, q_s, c_ao_pert, use_cache=True).logits
        q0_delta = float((lg_ao_1[:, 0] - lg_ao_2[:, 0]).abs().max().item())
        assert q0_delta > 1e-3, f"Query token 0 failed to attend to attn-only KV cache! delta={q0_delta}"
        print(f"[control1] Check 2 PASSED: Arm 2a attn-only (24 DeltaNet layers empty) q0_delta={q0_delta:.4f}", flush=True)

        # 3. Incremental 2-step decode parity with attn-only cache
        c_inc = clone_cache(c_ao, model.config, zero_linear_states=True)
        o_p = forward_with_cache(model, q_s[:, :-1], c_inc, use_cache=True)
        o_d = forward_with_cache(model, q_s[:, -1:], o_p.cache, use_cache=True)
        inc_diff = float((o_d.logits[:, 0] - lg_ao_1[:, -1]).abs().max().item())
        inc_top1 = bool((o_d.logits[:, 0].argmax(-1) == lg_ao_1[:, -1].argmax(-1)).all().item())
        assert inc_diff < 0.25 and inc_top1, f"Incremental attn-only decode parity failed: max_diff={inc_diff} top1={inc_top1}"
        print(f"[control1] Check 3 PASSED: Incremental decode parity with attn-only cache max_diff={inc_diff:.6f} top1_match={inc_top1}", flush=True)

    # 4. Verify Arm 2b autograd reaches ALL 8 full_attn layers AND ALL m_kv latent positions
    test_k = {li: torch.nn.Parameter(torch.randn(1, 4, args.m_kv, 256, device=device) * 0.02) for li in FULL_ATTN_LAYERS}
    test_v = {li: torch.nn.Parameter(torch.randn(1, 4, args.m_kv, 256, device=device) * 0.02) for li in FULL_ATTN_LAYERS}
    tc_b = make_latent_kv_cache(model.config, test_k, test_v, torch.float16)
    out_b = forward_with_cache(model, q_s, tc_b, use_cache=True)
    out_b.logits.float().pow(2).mean().backward()
    for li in FULL_ATTN_LAYERS:
        for name, p in (("K", test_k[li]), ("V", test_v[li])):
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad at L{li} {name}"
            per_slot = p.grad.abs().amax(dim=(0, 1, 3))
            assert (per_slot > 0.0).all(), f"Masked/dead latent slot at L{li} {name}: {per_slot.tolist()}"
    print(f"[control1] Check 4 PASSED: Arm 2b autograd live across all 8 layers x {args.m_kv} slots!", flush=True)
    del test_k, test_v, tc_b, out_b
    torch.cuda.empty_cache()

    all_facts = build_control1_facts()
    facts = [f for f in all_facts if f["group"] == "short"][:args.n_per_group] + [
        f for f in all_facts if f["group"] == "multi"
    ][:args.n_per_group]
    if args.smoke_only:
        # Benchmark 20 batched steps of Arm 2b at opt_batch_size & verify exact causal batch independence
        bs = min(args.opt_batch_size, len(facts))
        b_items = [(f["q_canon"], f["v1"]) for f in facts[:bs]]
        x, ls_list, end_list, _ = pack_qa_batch(rec_tok, eos_id, eos_s, b_items, device)
        kp = {li: torch.nn.Parameter(torch.randn(bs, 4, args.m_kv, 256, dtype=torch.float32, device=device) * 0.02) for li in FULL_ATTN_LAYERS}
        vp = {li: torch.nn.Parameter(torch.randn(bs, 4, args.m_kv, 256, dtype=torch.float32, device=device) * 0.02) for li in FULL_ATTN_LAYERS}
        opt = torch.optim.Adam(list(kp.values()) + list(vp.values()), lr=args.opt_lr)
        # Verify item 0 logits in right-padded batch match unpadded single-item forward
        with torch.no_grad():
            c_bat = make_latent_kv_cache(model.config, kp, vp, torch.float16)
            lg_bat = forward_with_cache(model, x, c_bat, use_cache=True).logits[0, : end_list[0]]
            c_one = make_latent_kv_cache(model.config, {k: v[:1] for k, v in kp.items()}, {k: v[:1] for k, v in vp.items()}, torch.float16)
            lg_one = forward_with_cache(model, x[:1, : end_list[0]], c_one, use_cache=True).logits[0]
            bat_diff = float((lg_bat - lg_one).abs().max().item())
            assert bat_diff < 0.25, f"Batched causal independence check failed: max_diff={bat_diff}"
            print(f"[control1] Check 5 PASSED: Batched (bs={bs}) causal independence max_diff={bat_diff:.6f}", flush=True)

        torch.cuda.synchronize()
        tb = time.perf_counter()
        for _ in range(20):
            opt.zero_grad(set_to_none=True)
            c_in = make_latent_kv_cache(model.config, kp, vp, torch.float16)
            lg = forward_with_cache(model, x, c_in, use_cache=True).logits
            losses = [F.cross_entropy(lg[b, ls_list[b]: end_list[b] - 1].float(), x[b, ls_list[b] + 1: end_list[b]]) for b in range(bs)]
            sum(losses).backward()
            opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - tb
        ms_per_step = 1000.0 * dt / 20.0
        n_batches = (len(facts) + bs - 1) // bs
        est_opt_min = (ms_per_step / 1000.0) * args.opt_steps * 2 * n_batches * 5 / 60.0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(
            f"[control1] SMOKE BENCH: bs={bs} max_len={x.size(1)} {ms_per_step:.1f} ms/step "
            f"mean_loss@20={np.mean([float(l.item()) for l in losses]):.4f} peak_vram={peak_gb:.2f}GB "
            f"est_opt_5arms={est_opt_min:.1f} min",
            flush=True,
        )
        return
    # Assert every v1 & v2 answer strictly fits inside max_new
    for f in facts:
        for k in ("v1", "v2"):
            n_tok = len(rec_tok.encode(f[k] + eos_s, add_special_tokens=False))
            assert n_tok <= args.max_new - 4, f"Answer too long: {f[k]!r} ({n_tok} toks)"

    @torch.no_grad()
    def greedy_decode(prefix_ids: list[int], *, init_cache: DynamicCache | None = None, hook_ctx: dict | None = None) -> str:
        ids = list(prefix_ids)
        p_len = len(ids)
        past = init_cache
        for st in range(args.max_new):
            if st == 0:
                x = torch.tensor([ids], dtype=torch.long, device=device)
                if hook_ctx is not None:
                    hook_ctx["is_prefill"] = True
            else:
                x = torch.tensor([[ids[-1]]], dtype=torch.long, device=device)
                if hook_ctx is not None:
                    hook_ctx["is_prefill"] = False
            out = forward_with_cache(model, x, past, use_cache=True)
            past = out.cache
            nxt = int(out.logits[0, -1].argmax().item())
            if eos_id is not None and nxt == eos_id:
                break
            ids.append(nxt)
            if nxt in nl_ids:
                break
        return rec_tok.decode(ids[p_len:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def check_unmount_and_anchor_kl(mount_fn=None) -> tuple[float, float]:
        """Return (unmount_max_logit_diff, mounted_anchor_kl)."""
        max_d = 0.0
        for it, ref in zip(anc_items, anc_ref_logits):
            x = torch.from_numpy(it["ids"][:128].astype(np.int64)).unsqueeze(0).to(device)
            cur = model(input_ids=x, use_cache=False).logits
            max_d = max(max_d, float((cur - ref.to(device)).abs().max().item()))
        if mount_fn is None:
            return max_d, 0.0
        kl_s = 0.0
        tok_s = 0
        for it, ref in zip(anc_items, anc_ref_logits):
            x = torch.from_numpy(it["ids"][:128].astype(np.int64)).unsqueeze(0).to(device)
            blp = F.log_softmax(ref.to(device).float(), dim=-1)
            glp = F.log_softmax(mount_fn(x).float(), dim=-1)
            kl_s += float((blp.exp() * (blp - glp)).sum(dim=-1).sum().item())
            tok_s += int(x.size(1))
        return max_d, round(kl_s / max(1, tok_s), 6)

    def make_rec(f: dict, p_v1_c: str, p_v1_p: str, p_v2_c: str, p_v2_p: str, l0: float, l1: float, ws: float) -> dict:
        v1c = answer_matches(p_v1_c, f["v1"]) and not answer_matches(p_v1_c, f["v2"])
        v1p = answer_matches(p_v1_p, f["v1"]) and not answer_matches(p_v1_p, f["v2"])
        v2c = answer_matches(p_v2_c, f["v2"]) and not answer_matches(p_v2_c, f["v1"])
        v2p = answer_matches(p_v2_p, f["v2"]) and not answer_matches(p_v2_p, f["v1"])
        return {
            "id": f["id"],
            "group": f["group"],
            "v1_gold": f["v1"],
            "v2_gold": f["v2"],
            "v1_canon_pred": p_v1_c,
            "v1_para_pred": p_v1_p,
            "v2_canon_pred": p_v2_c,
            "v2_para_pred": p_v2_p,
            "v1_canon_ok": int(v1c),
            "v1_para_ok": int(v1p),
            "v2_canon_ok": int(v2c),
            "v2_para_ok": int(v2p),
            "flip_canon": int(v1c and v2c),
            "flip_para": int(v1p and v2p),
            "stale_v1_canon": int(answer_matches(p_v2_c, f["v1"])),
            "stale_v1_para": int(answer_matches(p_v2_p, f["v1"])),
            "loss_start": l0,
            "loss_end": l1,
            "write_s": ws,
        }

    results: dict = {"config": vars(args), "n_facts": len(facts), "arms": {}}

    # =========================================================================
    # ARM 0: Text-Copy Upper Bound (frozen model, fact sentence in prompt)
    # =========================================================================
    print("[control1] Running Arm 0: Text-Copy Upper Bound ...", flush=True)
    recs_0 = []
    for f in facts:
        p1c = greedy_decode(rec_tok.encode(format_qa_prefix(rec_tok, f["fact_v1"] + f["q_canon"]), add_special_tokens=False))
        p1p = greedy_decode(rec_tok.encode(format_qa_prefix(rec_tok, f["fact_v1"] + f["q_para"]), add_special_tokens=False))
        p2c = greedy_decode(rec_tok.encode(format_qa_prefix(rec_tok, f["fact_v2"] + f["q_canon"]), add_special_tokens=False))
        p2p = greedy_decode(rec_tok.encode(format_qa_prefix(rec_tok, f["fact_v2"] + f["q_para"]), add_special_tokens=False))
        recs_0.append(make_rec(f, p1c, p1p, p2c, p2p, 0.0, 0.0, 0.0))
    results["arms"]["arm0_text_copy"] = {
        "fp16_kb_per_fact": 0.0,
        "unmount_max_logit_diff": 0.0,
        **summarize_records(recs_0),
    }
    print(f"[control1] Arm 0 DONE: {json.dumps(results['arms']['arm0_text_copy']['all'])}", flush=True)

    # =========================================================================
    # ARM 1a: Forced Single-Vector 5120-d Slot via Frozen B4 Reader (L7+L15)
    # =========================================================================
    for arm_name, rms_cap in [("arm1a_b4_xattn_vslot_cap", 1.0), ("arm1a_b4_xattn_vslot_uncap", None)]:
        print(f"[control1] Running {arm_name} (rms_cap={rms_cap}) ...", flush=True)
        hook_ctx = {"active": False, "vec": {}, "start_pos": [0], "is_prefill": True}

        def mk_b4_hook(li: int):
            r = b4_readers[li]
            def hook(_m, _inp, out):
                if not hook_ctx["active"]:
                    return out
                is_t = isinstance(out, tuple)
                h = out[0] if is_t else out
                vc = hook_ctx["vec"][li].float()  # [B, 1, 5120]
                delta = r.out_scale * r.w_o(r.w_v(vc))  # [B, 1, 2560]
                h_f = h.float()
                if hook_ctx["is_prefill"]:
                    mask = torch.zeros((h.size(0), h.size(1), 1), dtype=torch.float32, device=h.device)
                    for b, sp in enumerate(hook_ctx["start_pos"]):
                        mask[b, sp:, :] = 1.0
                    h_new = (h_f + mask * delta).to(h.dtype)
                else:
                    h_new = (h_f + delta).to(h.dtype)
                return (h_new,) + out[1:] if is_t else h_new
            return hook

        hdls = [layers[li].register_forward_hook(mk_b4_hook(li)) for li in (7, 15)]

        def fit_1a_batch(batch_items: list[tuple[str, str]]):
            ts = time.perf_counter()
            bs = len(batch_items)
            x, ls_list, end_list, _ = pack_qa_batch(rec_tok, eos_id, eos_s, batch_items, device)
            vecs = {li: torch.nn.Parameter(torch.zeros((bs, 1, 5120), dtype=torch.float32, device=device)) for li in (7, 15)}
            opt = torch.optim.Adam(list(vecs.values()), lr=args.opt_lr)
            hook_ctx.update({"active": True, "vec": vecs, "start_pos": ls_list, "is_prefill": True})
            l0 = [0.0] * bs
            l1 = [0.0] * bs
            for st in range(args.opt_steps):
                opt.zero_grad(set_to_none=True)
                lg = model(input_ids=x, use_cache=False).logits
                losses = [F.cross_entropy(lg[b, ls_list[b]: end_list[b] - 1].float(), x[b, ls_list[b] + 1: end_list[b]]) for b in range(bs)]
                if st == 0:
                    l0 = [float(v.item()) for v in losses]
                l1 = [float(v.item()) for v in losses]
                sum(losses).backward()
                opt.step()
                if rms_cap is not None:
                    with torch.no_grad():
                        for p in vecs.values():
                            rms = p.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
                            scale = torch.clamp(rms_cap / rms, max=1.0)
                            p.mul_(scale)
            hook_ctx["active"] = False
            per_s = (time.perf_counter() - ts) / bs
            out_vecs = [{li: vecs[li][b: b + 1].detach().clone() for li in (7, 15)} for b in range(bs)]
            return out_vecs, l0, l1, per_s

        recs_1a = []
        last_vecs = None
        for b0 in range(0, len(facts), args.opt_batch_size):
            bf = facts[b0: b0 + args.opt_batch_size]
            v1_list, l0_list, l1_list, ws = fit_1a_batch([(f["q_canon"], f["v1"]) for f in bf])
            v2_list, _, _, _ = fit_1a_batch([(f["q_canon"], f["v2"]) for f in bf])
            last_vecs = v2_list[-1]
            for f, v1_vec, v2_vec, l0_i, l1_i in zip(bf, v1_list, v2_list, l0_list, l1_list):
                p_ids_c = rec_tok.encode(format_qa_prefix(rec_tok, f["q_canon"]), add_special_tokens=False)
                p_ids_p = rec_tok.encode(format_qa_prefix(rec_tok, f["q_para"]), add_special_tokens=False)
                hook_ctx["active"] = True
                hook_ctx["vec"] = v1_vec
                hook_ctx["start_pos"] = [len(p_ids_c) - 1]
                p1c = greedy_decode(p_ids_c, hook_ctx=hook_ctx)
                hook_ctx["start_pos"] = [len(p_ids_p) - 1]
                p1p = greedy_decode(p_ids_p, hook_ctx=hook_ctx)

                hook_ctx["vec"] = v2_vec
                hook_ctx["start_pos"] = [len(p_ids_c) - 1]
                p2c = greedy_decode(p_ids_c, hook_ctx=hook_ctx)
                hook_ctx["start_pos"] = [len(p_ids_p) - 1]
                p2p = greedy_decode(p_ids_p, hook_ctx=hook_ctx)
                recs_1a.append(make_rec(f, p1c, p1p, p2c, p2p, l0_i, l1_i, ws))

        hook_ctx["active"] = False
        def _mount_1a(x):
            hook_ctx.update({"active": True, "vec": last_vecs, "start_pos": [0], "is_prefill": True})
            lg = model(input_ids=x, use_cache=False).logits
            hook_ctx["active"] = False
            return lg
        um_d, raw_kl = check_unmount_and_anchor_kl(_mount_1a)
        for h in hdls:
            h.remove()
        results["arms"][arm_name] = {
            "fp16_kb_per_fact": round((2 * 5120 * 2) / 1024.0, 2),
            "unmount_max_logit_diff": um_d,
            "raw_mounted_anchor_kl_no_gate": raw_kl,
            **summarize_records(recs_1a),
        }
        print(f"[control1] {arm_name} DONE: {json.dumps(results['arms'][arm_name]['all'])} um={um_d} raw_kl={raw_kl}", flush=True)

    # =========================================================================
    # ARM 1b: Direct Unconstrained Single 2560-d Residual Vector at L7+L15
    # =========================================================================
    for arm_name, inj_mode in [("arm1b_direct_resid_ent", "ent"), ("arm1b_direct_resid_ans", "ans")]:
        print(f"[control1] Running {arm_name} (inj_mode={inj_mode}) ...", flush=True)
        hook_ctx = {"active": False, "vec": {}, "ent_pos": [[]], "start_pos": [0], "is_prefill": True}

        def mk_1b_hook(li: int):
            def hook(_m, _inp, out):
                if not hook_ctx["active"]:
                    return out
                is_t = isinstance(out, tuple)
                h = out[0] if is_t else out
                delta = hook_ctx["vec"][li]  # [B, 1, 2560]
                h_f = h.float()
                if inj_mode == "ent":
                    if hook_ctx["is_prefill"]:
                        mask = torch.zeros((h.size(0), h.size(1), 1), dtype=torch.float32, device=h.device)
                        for b, epos in enumerate(hook_ctx["ent_pos"]):
                            for p in epos:
                                if p < h.size(1):
                                    mask[b, p, :] = 1.0
                        h_new = (h_f + mask * delta).to(h.dtype)
                    else:
                        h_new = h
                else:
                    if hook_ctx["is_prefill"]:
                        mask = torch.zeros((h.size(0), h.size(1), 1), dtype=torch.float32, device=h.device)
                        for b, sp in enumerate(hook_ctx["start_pos"]):
                            mask[b, sp:, :] = 1.0
                        h_new = (h_f + mask * delta).to(h.dtype)
                    else:
                        h_new = (h_f + delta).to(h.dtype)
                return (h_new,) + out[1:] if is_t else h_new
            return hook

        hdls = [layers[li].register_forward_hook(mk_1b_hook(li)) for li in (7, 15)]

        def fit_1b_batch(batch_facts: list[dict], val_key: str):
            ts = time.perf_counter()
            bs = len(batch_facts)
            x, ls_list, end_list, p_ids_list = pack_qa_batch(
                rec_tok, eos_id, eos_s, [(f["q_canon"], f[val_key]) for f in batch_facts], device
            )
            ep_list = [find_subseq(p_ids, rec_tok.encode(f["entity"], add_special_tokens=False)) for f, p_ids in zip(batch_facts, p_ids_list)]
            vecs = {li: torch.nn.Parameter(torch.zeros((bs, 1, 2560), dtype=torch.float32, device=device)) for li in (7, 15)}
            opt = torch.optim.Adam(list(vecs.values()), lr=args.opt_lr)
            hook_ctx.update({"active": True, "vec": vecs, "ent_pos": ep_list, "start_pos": ls_list, "is_prefill": True})
            l0 = [0.0] * bs
            l1 = [0.0] * bs
            for st in range(args.opt_steps):
                opt.zero_grad(set_to_none=True)
                lg = model(input_ids=x, use_cache=False).logits
                losses = [F.cross_entropy(lg[b, ls_list[b]: end_list[b] - 1].float(), x[b, ls_list[b] + 1: end_list[b]]) for b in range(bs)]
                if st == 0:
                    l0 = [float(v.item()) for v in losses]
                l1 = [float(v.item()) for v in losses]
                sum(losses).backward()
                opt.step()
            hook_ctx["active"] = False
            per_s = (time.perf_counter() - ts) / bs
            out_vecs = [{li: vecs[li][b: b + 1].detach().clone() for li in (7, 15)} for b in range(bs)]
            return out_vecs, l0, l1, per_s

        recs_1b = []
        last_vecs = None
        for b0 in range(0, len(facts), args.opt_batch_size):
            bf = facts[b0: b0 + args.opt_batch_size]
            v1_list, l0_list, l1_list, ws = fit_1b_batch(bf, "v1")
            v2_list, _, _, _ = fit_1b_batch(bf, "v2")
            last_vecs = v2_list[-1]
            for f, v1_vec, v2_vec, l0_i, l1_i in zip(bf, v1_list, v2_list, l0_list, l1_list):
                ent_ids = rec_tok.encode(f["entity"], add_special_tokens=False)
                p_ids_c = rec_tok.encode(format_qa_prefix(rec_tok, f["q_canon"]), add_special_tokens=False)
                p_ids_p = rec_tok.encode(format_qa_prefix(rec_tok, f["q_para"]), add_special_tokens=False)
                ep_c = find_subseq(p_ids_c, ent_ids)
                ep_p = find_subseq(p_ids_p, ent_ids)

                hook_ctx["active"] = True
                hook_ctx["vec"] = v1_vec
                hook_ctx["ent_pos"], hook_ctx["start_pos"] = [ep_c], [len(p_ids_c) - 1]
                p1c = greedy_decode(p_ids_c, hook_ctx=hook_ctx)
                hook_ctx["ent_pos"], hook_ctx["start_pos"] = [ep_p], [len(p_ids_p) - 1]
                p1p = greedy_decode(p_ids_p, hook_ctx=hook_ctx)

                hook_ctx["vec"] = v2_vec
                hook_ctx["ent_pos"], hook_ctx["start_pos"] = [ep_c], [len(p_ids_c) - 1]
                p2c = greedy_decode(p_ids_c, hook_ctx=hook_ctx)
                hook_ctx["ent_pos"], hook_ctx["start_pos"] = [ep_p], [len(p_ids_p) - 1]
                p2p = greedy_decode(p_ids_p, hook_ctx=hook_ctx)
                recs_1b.append(make_rec(f, p1c, p1p, p2c, p2p, l0_i, l1_i, ws))

        hook_ctx["active"] = False
        def _mount_1b(x):
            hook_ctx.update({"active": True, "vec": last_vecs, "ent_pos": [[0]], "start_pos": [0], "is_prefill": True})
            lg = model(input_ids=x, use_cache=False).logits
            hook_ctx["active"] = False
            return lg
        um_d, raw_kl = check_unmount_and_anchor_kl(_mount_1b)
        for h in hdls:
            h.remove()
        results["arms"][arm_name] = {
            "fp16_kb_per_fact": round((2 * 2560 * 2) / 1024.0, 2),
            "unmount_max_logit_diff": um_d,
            "raw_mounted_anchor_kl_no_gate": raw_kl,
            **summarize_records(recs_1b),
        }
        print(f"[control1] {arm_name} DONE: {json.dumps(results['arms'][arm_name]['all'])} um={um_d} raw_kl={raw_kl}", flush=True)

    # =========================================================================
    # ARM 2a: Zero-Optimization Compiled Native KV Prefix Cartridge (0 steps!)
    # =========================================================================
    for arm_name, zero_lin in [("arm2a_compiled_kv_full", False), ("arm2a_compiled_kv_attn_only", True)]:
        print(f"[control1] Running {arm_name} (zero_linear_states={zero_lin}) ...", flush=True)
        recs_2a = []
        tok_lens = []
        last_cache = None
        for f in facts:
            p_ids_c = rec_tok.encode(format_qa_prefix(rec_tok, f["q_canon"]), add_special_tokens=False)
            p_ids_p = rec_tok.encode(format_qa_prefix(rec_tok, f["q_para"]), add_special_tokens=False)
            ts = time.perf_counter()
            with torch.no_grad():
                f1_ids = torch.tensor([rec_tok.encode(f["fact_v1"], add_special_tokens=False)], device=device)
                tok_lens.append(int(f1_ids.size(1)))
                c1 = model(input_ids=f1_ids, use_cache=True).cache
            ws = time.perf_counter() - ts
            p1c = greedy_decode(p_ids_c, init_cache=clone_cache(c1, model.config, zero_linear_states=zero_lin))
            p1p = greedy_decode(p_ids_p, init_cache=clone_cache(c1, model.config, zero_linear_states=zero_lin))

            with torch.no_grad():
                f2_ids = torch.tensor([rec_tok.encode(f["fact_v2"], add_special_tokens=False)], device=device)
                c2 = model(input_ids=f2_ids, use_cache=True).cache
            last_cache = c2
            p2c = greedy_decode(p_ids_c, init_cache=clone_cache(c2, model.config, zero_linear_states=zero_lin))
            p2p = greedy_decode(p_ids_p, init_cache=clone_cache(c2, model.config, zero_linear_states=zero_lin))
            recs_2a.append(make_rec(f, p1c, p1p, p2c, p2p, 0.0, 0.0, ws))

        avg_m = float(np.mean(tok_lens))
        kb = round((len(FULL_ATTN_LAYERS) * 4 * avg_m * 256 * 2 * 2) / 1024.0, 2)
        def _mount_2a(x):
            return forward_with_cache(model, x, clone_cache(last_cache, model.config, zero_linear_states=zero_lin), use_cache=True).logits
        um_d, raw_kl = check_unmount_and_anchor_kl(_mount_2a)
        results["arms"][arm_name] = {
            "avg_compiled_tokens": round(avg_m, 2),
            "fp16_kb_per_fact_full_attn": kb,
            "unmount_max_logit_diff": um_d,
            "raw_mounted_anchor_kl_no_gate": raw_kl,
            **summarize_records(recs_2a),
        }
        print(f"[control1] {arm_name} DONE: {json.dumps(results['arms'][arm_name]['all'])} um={um_d} raw_kl={raw_kl}", flush=True)

    # =========================================================================
    # ARM 2b: Optimized Compact M=4 Native-Softmax Latent KV (8 full_attn layers ONLY)
    # =========================================================================
    print(f"[control1] Running arm2b_opt_m{args.m_kv}_kv_attn_only ...", flush=True)

    def fit_2b_batch(batch_items: list[tuple[str, str]]):
        ts = time.perf_counter()
        bs = len(batch_items)
        x, ls_list, end_list, _ = pack_qa_batch(rec_tok, eos_id, eos_s, batch_items, device)
        kp = {li: torch.nn.Parameter(torch.randn(bs, 4, args.m_kv, 256, dtype=torch.float32, device=device) * 0.02) for li in FULL_ATTN_LAYERS}
        vp = {li: torch.nn.Parameter(torch.randn(bs, 4, args.m_kv, 256, dtype=torch.float32, device=device) * 0.02) for li in FULL_ATTN_LAYERS}
        opt = torch.optim.Adam(list(kp.values()) + list(vp.values()), lr=args.opt_lr)
        l0 = [0.0] * bs
        l1 = [0.0] * bs
        for st in range(args.opt_steps):
            opt.zero_grad(set_to_none=True)
            c_in = make_latent_kv_cache(model.config, kp, vp, torch.float16)
            lg = forward_with_cache(model, x, c_in, use_cache=True).logits
            losses = [F.cross_entropy(lg[b, ls_list[b]: end_list[b] - 1].float(), x[b, ls_list[b] + 1: end_list[b]]) for b in range(bs)]
            if st == 0:
                l0 = [float(v.item()) for v in losses]
            l1 = [float(v.item()) for v in losses]
            sum(losses).backward()
            opt.step()
        per_s = (time.perf_counter() - ts) / bs
        out_kv = [
            (
                {li: kp[li][b: b + 1].detach().clone() for li in FULL_ATTN_LAYERS},
                {li: vp[li][b: b + 1].detach().clone() for li in FULL_ATTN_LAYERS},
            )
            for b in range(bs)
        ]
        return out_kv, l0, l1, per_s

    recs_2b = []
    last_kv = None
    for b0 in range(0, len(facts), args.opt_batch_size):
        bf = facts[b0: b0 + args.opt_batch_size]
        kv1_list, l0_list, l1_list, ws = fit_2b_batch([(f["q_canon"], f["v1"]) for f in bf])
        kv2_list, _, _, _ = fit_2b_batch([(f["q_canon"], f["v2"]) for f in bf])
        last_kv = kv2_list[-1]
        for f, (k1, v1), (k2, v2), l0_i, l1_i in zip(bf, kv1_list, kv2_list, l0_list, l1_list):
            p_ids_c = rec_tok.encode(format_qa_prefix(rec_tok, f["q_canon"]), add_special_tokens=False)
            p_ids_p = rec_tok.encode(format_qa_prefix(rec_tok, f["q_para"]), add_special_tokens=False)
            p1c = greedy_decode(p_ids_c, init_cache=make_latent_kv_cache(model.config, k1, v1, torch.float16))
            p1p = greedy_decode(p_ids_p, init_cache=make_latent_kv_cache(model.config, k1, v1, torch.float16))
            p2c = greedy_decode(p_ids_c, init_cache=make_latent_kv_cache(model.config, k2, v2, torch.float16))
            p2p = greedy_decode(p_ids_p, init_cache=make_latent_kv_cache(model.config, k2, v2, torch.float16))
            recs_2b.append(make_rec(f, p1c, p1p, p2c, p2p, l0_i, l1_i, ws))

    def _mount_2b(x):
        return forward_with_cache(model, x, make_latent_kv_cache(model.config, last_kv[0], last_kv[1], torch.float16), use_cache=True).logits
    um_d, raw_kl = check_unmount_and_anchor_kl(_mount_2b)
    kb_2b = round((len(FULL_ATTN_LAYERS) * 4 * args.m_kv * 256 * 2 * 2) / 1024.0, 2)
    results["arms"][f"arm2b_opt_m{args.m_kv}_kv_attn_only"] = {
        "m_kv": args.m_kv,
        "fp16_kb_per_fact": kb_2b,
        "unmount_max_logit_diff": um_d,
        "raw_mounted_anchor_kl_no_gate": raw_kl,
        **summarize_records(recs_2b),
    }
    print(f"[control1] arm2b DONE: {json.dumps(results['arms'][f'arm2b_opt_m{args.m_kv}_kv_attn_only']['all'])} um={um_d} raw_kl={raw_kl}", flush=True)

    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_path = out_dir / "value_channel_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[control1] ALL DONE in {results['elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
