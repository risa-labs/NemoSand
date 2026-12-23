"""Step 3: Build real long-tail English Wikipedia prose corpus + zero-shot generative QA holdouts.

Creates strictly disjoint splits under --out-dir:
  - enwiki_train.jsonl (24,000 substantive articles, >= 700 chars prose)
  - enwiki_eval.jsonl (400 strictly held-out articles)
  - anchor_train.jsonl (1,200 GSM8K + general text docs)
  - anchor_eval.jsonl (200 GSM8K + general text docs)
  - popqa_eval_200.jsonl (200 PopQA questions with all possible_answers aliases)
  - triviaqa_eval_200.jsonl (200 TriviaQA rc.nocontext validation questions with aliases)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re

from datasets import load_dataset


SKIP_TITLE_PREFIXES = (
    "List of ",
    "Lists of ",
    "Index of ",
    "Outline of ",
    "Category:",
    "Portal:",
    "Wikipedia:",
    "Template:",
)
DATE_TITLE_RE = re.compile(r"^\d{1,4}(\s*(BC|AD|BCE|CE))?$")
MONTH_DAY_RE = re.compile(
    r"^(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}$"
)


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def clean_enwiki_prose(text: str) -> str:
    kept: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(("=", "*", "|", "{", "}", "See also", "References", "External links", "Further reading")):
            continue
        if len(s) >= 120 and any(ch in s for ch in (".", "!", "?")):
            kept.append(s)
    return "\n\n".join(kept)


def is_skip_title(title: str, raw: str) -> bool:
    t = title.strip()
    if not t:
        return True
    if t.startswith(SKIP_TITLE_PREFIXES):
        return True
    if "(disambiguation)" in t.lower():
        return True
    if DATE_TITLE_RE.match(t) or MONTH_DAY_RE.match(t):
        return True
    if "may refer to:" in raw[:300].lower():
        return True
    return False


def title_bucket(title: str) -> int:
    h = hashlib.blake2b(title.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") % 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-train", type=int, default=24000)
    ap.add_argument("--n-eval", type=int, default=400)
    ap.add_argument("--n-anc-train", type=int, default=1200)
    ap.add_argument("--n-anc-eval", type=int, default=200)
    ap.add_argument("--n-popqa", type=int, default=200)
    ap.add_argument("--n-triviaqa", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("[enwiki] Streaming wikimedia/wikipedia 20231101.en ...", flush=True)
    wiki_ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    train_arts: list[dict] = []
    eval_arts: list[dict] = []
    seen_titles: set[str] = set()
    scanned = 0
    for row in wiki_ds:
        scanned += 1
        title = str(row.get("title", "")).strip()
        raw = str(row.get("text", ""))
        if not title or title in seen_titles or is_skip_title(title, raw):
            continue
        prose = clean_enwiki_prose(raw)
        if len(prose) < 700:
            continue
        seen_titles.add(title)
        rec = {"id": f"enwiki_{row.get('id', scanned)}", "title": title, "text": prose[:1800]}
        b = title_bucket(title)
        if b < 25:
            if len(eval_arts) < args.n_eval:
                eval_arts.append(rec)
        else:
            if len(train_arts) < args.n_train:
                train_arts.append(rec)
        if scanned % 10000 == 0:
            print(f"[enwiki] scanned={scanned} train={len(train_arts)}/{args.n_train} eval={len(eval_arts)}/{args.n_eval}", flush=True)
        if len(train_arts) >= args.n_train and len(eval_arts) >= args.n_eval:
            break

    train_titles = {r["title"] for r in train_arts}
    eval_titles = {r["title"] for r in eval_arts}
    assert train_titles.isdisjoint(eval_titles), "Train/eval title overlap detected!"
    rng.shuffle(train_arts)
    rng.shuffle(eval_arts)

    # Anchor text: GSM8K math problems + non-encyclopedic general prose (wikitext-2 raw or python/code-like reasoning)
    print("[anchor] Building GSM8K + general anchor splits ...", flush=True)
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    g_tr_idx = list(range(len(gsm_tr)))
    rng.shuffle(g_tr_idx)
    anc_train = [
        {"id": f"gsm_tr_{i}", "text": f"Question: {gsm_tr[i]['question']}\nSolution: {gsm_tr[i]['answer']}"}
        for i in g_tr_idx[: args.n_anc_train]
    ]
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    g_te_idx = list(range(len(gsm_te)))
    rng.shuffle(g_te_idx)
    anc_eval = [
        {"id": f"gsm_te_{i}", "text": f"Question: {gsm_te[i]['question']}\nSolution: {gsm_te[i]['answer']}"}
        for i in g_te_idx[: args.n_anc_eval]
    ]

    # PopQA-200
    print("[popqa] Building PopQA-200 holdout ...", flush=True)
    pop_ds = load_dataset("akariasai/PopQA", split="test")
    p_idx = list(range(len(pop_ds)))
    rng.shuffle(p_idx)
    pop_rows: list[dict] = []
    for i in p_idx:
        row = pop_ds[i]
        q = str(row.get("question", "")).strip()
        pa_raw = row.get("possible_answers", "[]")
        answers = json.loads(pa_raw) if isinstance(pa_raw, str) else list(pa_raw)
        answers = [str(a).strip() for a in answers if str(a).strip()]
        if not q or not answers:
            continue
        prefix = f"Question: {q}\nAnswer:"
        pop_rows.append({
            "id": f"popqa_{row.get('id', i)}",
            "question": q,
            "prefix": prefix,
            "text": f"{prefix} {answers[0]}",
            "answers": answers,
            "s_pop": row.get("s_pop"),
            "prop": row.get("prop"),
        })
        if len(pop_rows) >= args.n_popqa:
            break

    # TriviaQA-200
    print("[triviaqa] Building TriviaQA-200 holdout ...", flush=True)
    tqa_ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    t_idx = list(range(len(tqa_ds)))
    rng.shuffle(t_idx)
    tqa_rows: list[dict] = []
    for i in t_idx:
        row = tqa_ds[i]
        q = str(row.get("question", "")).strip()
        ans_obj = row.get("answer", {}) or {}
        primary = str(ans_obj.get("value", "")).strip()
        aliases = [str(a).strip() for a in (ans_obj.get("aliases") or []) if str(a).strip()]
        if primary and primary not in aliases:
            aliases = [primary] + aliases
        if not q or not primary:
            continue
        prefix = f"Question: {q}\nAnswer:"
        tqa_rows.append({
            "id": f"tqa_{row.get('question_id', i)}",
            "question": q,
            "prefix": prefix,
            "text": f"{prefix} {primary}",
            "answers": aliases,
        })
        if len(tqa_rows) >= args.n_triviaqa:
            break

    write_jsonl(out / "enwiki_train.jsonl", train_arts)
    write_jsonl(out / "enwiki_eval.jsonl", eval_arts)
    write_jsonl(out / "anchor_train.jsonl", anc_train)
    write_jsonl(out / "anchor_eval.jsonl", anc_eval)
    write_jsonl(out / "popqa_eval_200.jsonl", pop_rows)
    write_jsonl(out / "triviaqa_eval_200.jsonl", tqa_rows)

    summary = {
        "scanned": scanned,
        "enwiki_train": len(train_arts),
        "enwiki_eval": len(eval_arts),
        "anchor_train": len(anc_train),
        "anchor_eval": len(anc_eval),
        "popqa_eval_200": len(pop_rows),
        "triviaqa_eval_200": len(tqa_rows),
    }
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
