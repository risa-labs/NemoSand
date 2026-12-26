"""Phase B0-a: Build certified DF-1-09 multi-domain prose, format-symmetric CAEL anchors,
and diversified entity-disjoint Q->A training mix on liberty CPU.

Strictly reads ONLY certified DF-1-09 training shards + Priority-1 nonfactual anchors.
NEVER reads sealed eval data except for the final read-only zero-overlap assertion!
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pathlib
import random
import re
import string
import time
from collections import Counter, defaultdict

from transformers import AutoTokenizer

QA_SYSTEM_PROMPT = "Answer with only the short entity or name, no extra words."
TREX_RE = re.compile(r'^For\s+(.+?),\s+give one value of the relation\s+[\u201c"](.+?)[\u201d"]\.$')
TREX_TEMPLATES = [
    "What is the {rel} of {subj}?",
    "Name one {rel} associated with {subj}.",
    "Which entity is the {rel} for {subj}?",
    "In terms of {rel}, what corresponds to {subj}?",
    "Give a {rel} of {subj}.",
    "Identify the {rel} for {subj}.",
    "What {rel} applies to {subj}?",
    "Specify one {rel} of {subj}.",
]


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def norm_q(s: str) -> str:
    s = s.lower().strip()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def load_jsonl_gz(path: pathlib.Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def load_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open("rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def serialize_cael_chat(rec_tok, messages: list[dict], *, max_len: int, use_qa_sys: bool) -> dict | None:
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    asst_idx = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=None)
    if asst_idx is None or asst_idx == 0:
        return None
    prefix_msgs = list(messages[:asst_idx])
    if use_qa_sys and prefix_msgs[0].get("role") != "system":
        prefix_msgs = [{"role": "system", "content": QA_SYSTEM_PROMPT}] + prefix_msgs
    asst_content = str(messages[asst_idx].get("content", "")).strip()
    if not asst_content:
        return None
    prefix_str = rec_tok.apply_chat_template(
        prefix_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_str = prefix_str + asst_content
    p_ids = rec_tok.encode(prefix_str, add_special_tokens=False)
    full_ids = rec_tok.encode(full_str, add_special_tokens=False)[:max_len]
    if len(full_ids) <= len(p_ids) or len(full_ids) < 16:
        return None
    return {
        "text": rec_tok.decode(full_ids, skip_special_tokens=False),
        "ids_len": len(full_ids),
        "loss_start": max(0, len(p_ids) - 1),
        "prefix_len": len(p_ids),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--df1-dir", default="/home/ces/nemosand/data/df1_09")
    ap.add_argument("--p1-anchors-dir", default="/home/ces/nemosand/data/df_v1/anchors_v1")
    ap.add_argument("--sealed-qa-dir", default="/home/ces/nemosand/data/df_v1/sealed_qa")
    ap.add_argument("--model-dir", default="/home/ces/nemosand/models/Qwen3.5-4B")
    ap.add_argument("--out-dir", default="/home/ces/nemosand/data/df1_09/phase_b_mix")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    df1 = pathlib.Path(args.df1_dir)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

    # 1. Multi-domain certified DF-1-09 prose_train.jsonl
    prose_targets = {
        "wiki-en": 24000,
        "wiki-zh": 10000,
        "pmc": 5000,
        "tech": 5000,
        "wiki-ja": 1000,
        "wiki-de": 1000,
        "wiki-fr": 1000,
        "wiki-ar": 1000,
    }
    prose_rows: list[dict] = []
    prose_counts: dict[str, dict] = {}
    for grp, cap in prose_targets.items():
        p = df1 / "prose" / f"{grp}.jsonl.gz"
        rows = load_jsonl_gz(p)
        rng.shuffle(rows)
        picked = rows[: min(cap, len(rows))]
        for r in picked:
            prose_rows.append({
                "id": r.get("doc_id", ""),
                "domain": grp,
                "lang": r.get("lang", ""),
                "text": r["text"],
                "loss_start": 0,
            })
        prose_counts[grp] = {"available": len(rows), "selected": len(picked)}
    rng.shuffle(prose_rows)
    (out / "prose_train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in prose_rows) + "\n", encoding="utf-8"
    )
    print(f"[mix] prose_train: {len(prose_rows)} docs {prose_counts}", flush=True)

    # 2. Format-symmetric anchor_train (12,000) & anchor_eval (800): P1 code/math/prose + DF-1-09 CAEL chat
    p1_dir = pathlib.Path(args.p1_anchors_dir)
    p1_tr = [r for r in load_jsonl(p1_dir / "anchor_train.jsonl") if r["stratum"] in ("code", "math", "prose")]
    p1_ev = [r for r in load_jsonl(p1_dir / "anchor_eval.jsonl") if r["stratum"] in ("code", "math", "prose")]
    seen_hashes: set[str] = {sha256_text(r["text"]) for r in p1_tr + p1_ev}

    cael_specs = [
        ("cael-anchor-00000.jsonl.gz", "anchor", 2000, 130),
        ("cael-train-conflicting_sources.jsonl.gz", "conflicting", 500, 35),
        ("cael-train-memory.jsonl.gz", "memory", 350, 25),
        ("cael-train-unanswerable.jsonl.gz", "unanswerable", 150, 10),
    ]
    cael_tr: list[dict] = []
    cael_ev: list[dict] = []
    cael_counts: dict[str, dict] = {}
    for fn, subtag, n_tr, n_ev in cael_specs:
        raw = load_jsonl_gz(df1 / "cael" / fn)
        rng.shuffle(raw)
        need = n_tr + n_ev
        chosen: list[dict] = []
        for idx, r in enumerate(raw):
            if len(chosen) >= need:
                break
            use_sys = (idx % 2 == 0)
            ser = serialize_cael_chat(rec_tok, r.get("messages", []), max_len=args.max_len, use_qa_sys=use_sys)
            if ser is None:
                continue
            h = sha256_text(ser["text"])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            chosen.append({
                "stratum": "chat",
                "sub_stratum": subtag,
                "source_repo": "df1-09-cael",
                "source_id": str(r.get("id", "")),
                "text": ser["text"],
                "ids_len": ser["ids_len"],
                "loss_start": ser["loss_start"],
                "prefix_len": ser["prefix_len"],
                "text_sha256": h,
            })
        cael_ev.extend(chosen[:n_ev])
        cael_tr.extend(chosen[n_ev: n_ev + n_tr])
        cael_counts[subtag] = {"available": len(raw), "train": len(chosen[n_ev: n_ev + n_tr]), "eval": len(chosen[:n_ev])}

    anchor_train = p1_tr + cael_tr
    anchor_eval = p1_ev + cael_ev
    rng.shuffle(anchor_train)
    rng.shuffle(anchor_eval)
    tr_h = {sha256_text(r["text"]) for r in anchor_train}
    ev_h = {sha256_text(r["text"]) for r in anchor_eval}
    anc_overlap = len(tr_h & ev_h)
    assert anc_overlap == 0, f"CRITICAL: anchor train/eval overlap = {anc_overlap}"

    (out / "anchor_train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in anchor_train) + "\n", encoding="utf-8"
    )
    (out / "anchor_eval.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in anchor_eval) + "\n", encoding="utf-8"
    )
    print(f"[mix] anchors: train={len(anchor_train)} eval={len(anchor_eval)} overlap={anc_overlap} cael={cael_counts}", flush=True)

    # 3. Entity-disjoint diversified Q->A training mix
    non_trex_files = ["kilt_nq.jsonl.gz", "paq.jsonl.gz", "hotpot_dedup.jsonl.gz", "2wiki.jsonl.gz", "musique.jsonl.gz"]
    qa_rows: list[dict] = []
    qa_counts: Counter = Counter()
    for fn in non_trex_files:
        raw = load_jsonl_gz(df1 / "qa" / fn)
        src_name = fn.replace(".jsonl.gz", "")
        for r in raw:
            msgs = r.get("messages", [])
            if len(msgs) < 2:
                continue
            q = str(msgs[0].get("content", "")).strip()
            a = str(msgs[-1].get("content", "")).strip()
            if not q or not a:
                continue
            for rep in range(5):
                qa_rows.append({
                    "id": f"{r.get('id', '')}_rep{rep}",
                    "source": src_name,
                    "question": q,
                    "answers": [a],
                    "diversified": False,
                })
            qa_counts[src_name] += 1

    trex_raw = load_jsonl_gz(df1 / "qa" / "kilt_trex.jsonl.gz")
    rng.shuffle(trex_raw)
    rel_buckets: dict[str, list[dict]] = defaultdict(list)
    unparsed = 0
    for r in trex_raw:
        msgs = r.get("messages", [])
        if len(msgs) < 2:
            continue
        q = str(msgs[0].get("content", "")).strip()
        a = str(msgs[-1].get("content", "")).strip()
        if not q or not a:
            continue
        m = TREX_RE.match(q)
        if m:
            subj, rel = m.group(1).strip(), m.group(2).strip()
            rel_key = rel.lower()
            if len(rel_buckets[rel_key]) >= 2500:
                continue
            rel_buckets[rel_key].append({"id": r.get("id", ""), "subj": subj, "rel": rel, "q_orig": q, "a": a})
        else:
            unparsed += 1
            if len(rel_buckets["__other__"]) < 2500:
                rel_buckets["__other__"].append({"id": r.get("id", ""), "subj": "", "rel": "", "q_orig": q, "a": a})

    trex_pool = [it for b in rel_buckets.values() for it in b]
    rng.shuffle(trex_pool)
    trex_selected = trex_pool[:30000]
    diversified_n = 0
    for i, it in enumerate(trex_selected):
        if it["subj"] and it["rel"] and (i % 5 != 0):
            tmpl = TREX_TEMPLATES[i % len(TREX_TEMPLATES)]
            q_out = tmpl.format(subj=it["subj"], rel=it["rel"])
            div = True
            diversified_n += 1
        else:
            q_out = it["q_orig"]
            div = False
        qa_rows.append({
            "id": str(it["id"]),
            "source": "kilt_trex",
            "question": q_out,
            "answers": [it["a"]],
            "diversified": div,
        })
    qa_counts["kilt_trex_unique"] = len(trex_selected)
    qa_counts["kilt_trex_diversified"] = diversified_n
    qa_counts["kilt_trex_unparsed"] = unparsed
    qa_counts["kilt_trex_distinct_relations"] = len(rel_buckets)
    rng.shuffle(qa_rows)

    # Read-only zero-overlap assertion against ALL 4 sealed QA files
    sealed_dir = pathlib.Path(args.sealed_qa_dir)
    sealed_qs: set[str] = set()
    for fn in ("popqa-1000.jsonl", "triviaqa-1000.jsonl", "entityquestions-1000.jsonl", "simpleqa-full.jsonl"):
        for r in load_jsonl(sealed_dir / fn):
            sealed_qs.add(norm_q(r["question"]))
    q_overlaps = [r for r in qa_rows if norm_q(r["question"]) in sealed_qs]
    assert len(q_overlaps) == 0, f"CRITICAL: qa_train overlaps sealed QA: {len(q_overlaps)} hits (e.g. {q_overlaps[0]})"

    (out / "qa_train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in qa_rows) + "\n", encoding="utf-8"
    )
    summary = {
        "seed": args.seed,
        "max_len": args.max_len,
        "prose_total": len(prose_rows),
        "prose_by_domain": prose_counts,
        "anchor_train_total": len(anchor_train),
        "anchor_eval_total": len(anchor_eval),
        "anchor_overlap": anc_overlap,
        "cael_counts": cael_counts,
        "qa_train_total_rows": len(qa_rows),
        "qa_counts": dict(qa_counts),
        "qa_sealed_exact_norm_overlap": len(q_overlaps),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[mix] DONE in {summary['elapsed_s']:.1f}s -> {out}\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
