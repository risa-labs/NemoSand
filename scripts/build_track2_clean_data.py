"""Build clean natural-English Track 2a corpora (zero Moses punctuation artifacts).

Uses strictly public Hugging Face datasets:
  - wikimedia/wikipedia (20231101.simple, train, streaming): 3,000 clean articles
    split strictly by article ID -> 2,000 factual train, 200 wiki eval, 300 anchor train, 100 anchor eval.
  - mandarjoshi/trivia_qa (rc.nocontext, streaming): 2,000 train (prefix-masked QA) + 200 validation eval.
  - openai/gsm8k (main): 300 train -> anchor_clean_train, 50 test -> anchor_clean_eval.
  - akariasai/PopQA (test): 200 OOD long-tail items -> popqa_clean_200.jsonl.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

from datasets import load_dataset


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Clean Simple Wikipedia articles (streaming, zero Moses artifacts)
    wiki_ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
    wiki_arts: list[dict] = []
    seen_ids: set[str] = set()
    for row in wiki_ds:
        txt = str(row.get("text", "")).strip()
        aid = str(row.get("id", ""))
        if not aid or aid in seen_ids or len(txt) < 350:
            continue
        if "@-@" in txt or "@.@" in txt or "@,@" in txt:
            continue
        seen_ids.add(aid)
        wiki_arts.append({"id": f"wiki_{aid}", "title": str(row.get("title", "")), "text": txt[:1400]})
        if len(wiki_arts) >= 2600:
            break
    rng.shuffle(wiki_arts)
    wiki_eval = wiki_arts[:200]
    anchor_wiki_eval = wiki_arts[200:300]
    anchor_wiki_train = wiki_arts[300:600]
    wiki_train = wiki_arts[600:2600]

    # 2. TriviaQA (rc.nocontext, streaming)
    tqa_tr_ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train", streaming=True)
    tqa_train: list[dict] = []
    for row in tqa_tr_ds:
        q = str(row.get("question", "")).strip()
        ans_obj = row.get("answer") or {}
        ans_val = str(ans_obj.get("value", "")).strip()
        if not q or not ans_val:
            continue
        pref = f"Question: {q}\nAnswer:"
        tqa_train.append({
            "id": f"tqa_tr_{row.get('question_id', len(tqa_train))}",
            "prefix": pref,
            "text": f"{pref} {ans_val}",
            "question": q,
            "answers": [ans_val] + [str(a) for a in (ans_obj.get("aliases") or [])[:5]],
        })
        if len(tqa_train) >= 2000:
            break

    tqa_va_ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation", streaming=True)
    tqa_eval: list[dict] = []
    for row in tqa_va_ds:
        q = str(row.get("question", "")).strip()
        ans_obj = row.get("answer") or {}
        ans_val = str(ans_obj.get("value", "")).strip()
        if not q or not ans_val:
            continue
        pref = f"Question: {q}\nAnswer:"
        tqa_eval.append({
            "id": f"tqa_va_{row.get('question_id', len(tqa_eval))}",
            "prefix": pref,
            "text": f"{pref} {ans_val}",
            "question": q,
            "answers": [ans_val] + [str(a) for a in (ans_obj.get("aliases") or [])[:5]],
        })
        if len(tqa_eval) >= 200:
            break

    factual_train = wiki_train + tqa_train
    rng.shuffle(factual_train)

    # 3. GSM8K STEM anchors
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    g_tr_idx = list(range(len(gsm_tr)))
    rng.shuffle(g_tr_idx)
    anchor_gsm_train = [
        {"id": f"gsm_tr_{i}", "text": f"Question: {gsm_tr[i]['question']}\nSolution: {gsm_tr[i]['answer']}"}
        for i in g_tr_idx[:300]
    ]
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    g_te_idx = list(range(len(gsm_te)))
    rng.shuffle(g_te_idx)
    anchor_gsm_eval = [
        {"id": f"gsm_te_{i}", "text": f"Question: {gsm_te[i]['question']}\nSolution: {gsm_te[i]['answer']}"}
        for i in g_te_idx[:50]
    ]

    anchor_train = anchor_wiki_train + anchor_gsm_train
    rng.shuffle(anchor_train)
    anchor_eval = anchor_wiki_eval + anchor_gsm_eval

    # 4. PopQA-200 (OOD long-tail factual QA)
    pop = load_dataset("akariasai/PopQA", split="test")
    p_idxs = list(range(len(pop)))
    rng.shuffle(p_idxs)
    popqa_rows: list[dict] = []
    for i, idx in enumerate(p_idxs[:200]):
        row = pop[idx]
        q = str(row["question"]).strip()
        ans_raw = row["possible_answers"]
        try:
            ans = json.loads(ans_raw) if isinstance(ans_raw, str) else list(ans_raw)
        except Exception:
            ans = [str(ans_raw)]
        ans_list = [str(a).strip() for a in ans if str(a).strip()]
        if not ans_list:
            continue
        pref = f"Question: {q}\nAnswer:"
        popqa_rows.append({
            "id": f"popqa_{i:03d}",
            "prefix": pref,
            "text": f"{pref} {ans_list[0]}",
            "question": q,
            "answers": ans_list,
            "s_pop": row.get("s_pop"),
        })

    write_jsonl(out / "factual_clean_train.jsonl", factual_train)
    write_jsonl(out / "wiki_clean_eval.jsonl", wiki_eval)
    write_jsonl(out / "triviaqa_eval.jsonl", tqa_eval)
    write_jsonl(out / "anchor_clean_train.jsonl", anchor_train)
    write_jsonl(out / "anchor_clean_eval.jsonl", anchor_eval)
    write_jsonl(out / "popqa_clean_200.jsonl", popqa_rows)

    print(json.dumps({
        "factual_clean_train": len(factual_train),
        "wiki_train": len(wiki_train),
        "tqa_train": len(tqa_train),
        "wiki_clean_eval": len(wiki_eval),
        "triviaqa_eval": len(tqa_eval),
        "anchor_clean_train": len(anchor_train),
        "anchor_clean_eval": len(anchor_eval),
        "popqa_clean_200": len(popqa_rows),
    }))


if __name__ == "__main__":
    main()
