"""Phase A Step 4a: Build format-symmetric, balanced nonfactual anchor pack from Priority-1 parquets.

Creates:
  <out_dir>/anchor_train.jsonl  (12,000 rows: 3,000 each of code, math, prose, chat)
  <out_dir>/anchor_eval.jsonl   (   800 rows:   200 each of code, math, prose, chat)
  <out_dir>/build_summary.json  (row/token counts + exact SHA-256 zero-overlap proof)

Procedural chat rows are re-serialized through the exact same Qwen3.5 chat template
(`apply_chat_template(..., enable_thinking=False)`) used for factual QA evaluation,
eliminating the "Question:" vs chat-template gate confounder found in ko1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import time

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_parquet_rows(paths: list[pathlib.Path], *, max_scan: int | None = None) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        tbl = pq.read_table(p, columns=["category", "source_repo", "source_id", "source_license", "text", "messages_json", "token_count"])
        d = tbl.to_pydict()
        n = tbl.num_rows
        for i in range(n):
            rows.append({k: d[k][i] for k in d})
            if max_scan is not None and len(rows) >= max_scan:
                return rows
    return rows


def serialize_chat_row(rec_tok, messages_json: str, max_len: int) -> dict | None:
    try:
        msgs = json.loads(messages_json)
    except Exception:
        return None
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None
    # Keep up to the first assistant turn for clean format symmetry with QA
    asst_idx = next((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), None)
    if asst_idx is None or asst_idx == 0:
        return None
    prefix_msgs = msgs[:asst_idx]
    asst_content = str(msgs[asst_idx].get("content", "")).strip()
    if not asst_content:
        return None
    # Use the exact same tokenizer chat template (enable_thinking=False) as factual QA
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
        "ids": full_ids,
        "loss_start": max(0, len(p_ids) - 1),
        "prefix_len": len(p_ids),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors-dir", default="/home/ces/nemosand/data/df_v1/anchors_p1")
    ap.add_argument("--out-dir", default="/home/ces/nemosand/data/df_v1/anchors_v1")
    ap.add_argument("--model-dir", default="/home/ces/nemosand/models/Qwen3.5-4B")
    ap.add_argument("--train-per-stratum", type=int, default=3000)
    ap.add_argument("--eval-per-stratum", type=int, default=200)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    adir = pathlib.Path(args.anchors_dir)
    odir = pathlib.Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

    need = args.train_per_stratum + args.eval_per_stratum
    strata_files = {
        "code": [adir / "code_raw_candidate.parquet", adir / "code_raw_candidate_supplement.parquet"],
        "math": [adir / "narrative_math_raw_candidate.parquet", adir / "narrative_math_raw_candidate_supplement.parquet"],
        "prose": [adir / "low_entity_general_raw_candidate.parquet"],
        "chat": [adir / "procedural_chat_candidate.parquet"],
    }

    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    seen_hashes: set[str] = set()
    stratum_stats: dict = {}

    for stratum, paths in strata_files.items():
        print(f"[anchors] Loading stratum={stratum} from {[p.name for p in paths]} ...", flush=True)
        raw = load_parquet_rows(paths)
        rng.shuffle(raw)
        selected: list[dict] = []
        skipped = 0
        for r in raw:
            if len(selected) >= need:
                break
            if stratum == "chat":
                if not r.get("messages_json"):
                    skipped += 1
                    continue
                ser = serialize_chat_row(rec_tok, str(r["messages_json"]), args.max_len)
                if ser is None:
                    skipped += 1
                    continue
                text = ser["text"]
                h = sha256_text(text)
                if h in seen_hashes:
                    skipped += 1
                    continue
                seen_hashes.add(h)
                selected.append({
                    "stratum": "chat",
                    "source_repo": r.get("source_repo", ""),
                    "source_id": str(r.get("source_id", "")),
                    "source_license": str(r.get("source_license", "")),
                    "text": text,
                    "ids_len": len(ser["ids"]),
                    "loss_start": ser["loss_start"],
                    "prefix_len": ser["prefix_len"],
                    "text_sha256": h,
                })
            else:
                text = str(r.get("text") or "").strip()
                if len(text) < 64:
                    skipped += 1
                    continue
                ids = rec_tok.encode(text, add_special_tokens=False)[: args.max_len]
                if len(ids) < 24:
                    skipped += 1
                    continue
                h = sha256_text(text)
                if h in seen_hashes:
                    skipped += 1
                    continue
                seen_hashes.add(h)
                selected.append({
                    "stratum": stratum,
                    "source_repo": r.get("source_repo", ""),
                    "source_id": str(r.get("source_id", "")),
                    "source_license": str(r.get("source_license", "")),
                    "text": text,
                    "ids_len": len(ids),
                    "loss_start": 0,
                    "prefix_len": 0,
                    "text_sha256": h,
                })
        assert len(selected) == need, f"Stratum {stratum} yielded only {len(selected)} < {need} rows"
        ev = selected[: args.eval_per_stratum]
        tr = selected[args.eval_per_stratum:]
        eval_rows.extend(ev)
        train_rows.extend(tr)
        stratum_stats[stratum] = {
            "raw_rows": len(raw),
            "skipped": skipped,
            "train_rows": len(tr),
            "eval_rows": len(ev),
            "train_tokens_capped": sum(x["ids_len"] for x in tr),
            "eval_tokens_capped": sum(x["ids_len"] for x in ev),
        }
        print(f"[anchors]   {stratum}: {stratum_stats[stratum]}", flush=True)

    # Exact zero-overlap assertion
    tr_hashes = {x["text_sha256"] for x in train_rows}
    ev_hashes = {x["text_sha256"] for x in eval_rows}
    overlap = len(tr_hashes & ev_hashes)
    assert overlap == 0, f"CRITICAL: anchor train/eval overlap = {overlap}"

    tr_path = odir / "anchor_train.jsonl"
    ev_path = odir / "anchor_eval.jsonl"
    tr_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + "\n", encoding="utf-8")
    ev_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in eval_rows) + "\n", encoding="utf-8")

    summary = {
        "seed": args.seed,
        "max_len": args.max_len,
        "chat_serializer": "rec_tok.apply_chat_template(enable_thinking=False)",
        "train_total": len(train_rows),
        "eval_total": len(eval_rows),
        "train_eval_sha256_overlap": overlap,
        "strata": stratum_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (odir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[anchors] DONE in {summary['elapsed_s']:.1f}s -> {odir} (overlap={overlap})", flush=True)


if __name__ == "__main__":
    main()
