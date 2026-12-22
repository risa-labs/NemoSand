"""Build public article-disjoint Track 2 factual + anchor corpora and Track 1 plain-text eval files."""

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

    # 1. Track 1 plain-text WikiText-2 test + PopQA (100) + MMLU-STEM (50)
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_test_paras = [r["text"].strip() for r in wt_test if len(r["text"].strip()) >= 300 and not r["text"].strip().startswith("=")]
    (out / "wt2_test.txt").write_text("\n\n".join(wt_test_paras[:60]) + "\n", encoding="utf-8")

    # Article-disjoint encyclopedic factual split from wikitext-103-raw-v1 validation/test + wikitext-2-raw-v1 train
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    articles: list[list[str]] = []
    cur_art: list[str] = []
    for r in wt_train:
        t = r["text"].strip()
        if t.startswith("= ") and not t.startswith("= ="):
            if cur_art:
                articles.append(cur_art)
            cur_art = [t]
        elif len(t) >= 200:
            cur_art.append(t)
    if cur_art:
        articles.append(cur_art)
    rng.shuffle(articles)

    # Disjoint split: first 15% of articles -> factual_eval, next 55% -> factual_train, last 30% -> anchor
    n_art = len(articles)
    n_eval = max(20, int(0.15 * n_art))
    n_train = max(60, int(0.55 * n_art))
    eval_arts = articles[:n_eval]
    train_arts = articles[n_eval : n_eval + n_train]
    anchor_arts = articles[n_eval + n_train :]

    def flatten_arts(arts: list[list[str]], cap: int) -> list[dict]:
        rows: list[dict] = []
        for ai, a in enumerate(arts):
            body = [p for p in a if not p.startswith("=")]
            for pi, p in enumerate(body):
                if len(p) >= 250:
                    rows.append({"id": f"a{ai}_p{pi}", "text": p[:1400]})
        rng.shuffle(rows)
        return rows[:cap]

    fact_eval = flatten_arts(eval_arts, 200)
    fact_train = flatten_arts(train_arts, 1500)
    anchor_all = flatten_arts(anchor_arts, 500)
    anchor_eval = anchor_all[:100]
    anchor_train = anchor_all[100:500]

    # Add GSM8K train questions/solutions to anchor_train for STEM preservation
    try:
        gsm = load_dataset("openai/gsm8k", "main", split="train")
        g_idxs = list(range(len(gsm)))
        rng.shuffle(g_idxs)
        for i in g_idxs[:150]:
            r = gsm[i]
            anchor_train.append({"id": f"gsm_{i}", "text": f"Question: {r['question']}\nSolution: {r['answer']}"})
        rng.shuffle(anchor_train)
    except Exception as e:
        print(f"WARN: gsm8k skipped: {e}")

    write_jsonl(out / "factual_train.jsonl", fact_train)
    write_jsonl(out / "factual_eval.jsonl", fact_eval)
    write_jsonl(out / "anchor_train.jsonl", anchor_train)
    write_jsonl(out / "anchor_eval.jsonl", anchor_eval)
    (out / "factual_eval.txt").write_text("\n\n".join(r["text"] for r in fact_eval[:60]) + "\n", encoding="utf-8")

    # PopQA (100) for Track 1 & 2 QA eval
    pop = load_dataset("akariasai/PopQA", split="test")
    p_idxs = list(range(len(pop)))
    rng.shuffle(p_idxs)
    qa_rows = []
    for i, idx in enumerate(p_idxs[:100]):
        row = pop[idx]
        q = str(row["question"]).strip()
        ans_raw = row["possible_answers"]
        try:
            ans = json.loads(ans_raw) if isinstance(ans_raw, str) else list(ans_raw)
        except Exception:
            ans = [str(ans_raw)]
        qa_rows.append({
            "id": f"popqa_{i:03d}",
            "source": "popqa",
            "question": q,
            "prompt": f"[INST] Answer concisely with only the entity or fact.\n\nQuestion: {q} [/INST]",
            "answers": [str(a) for a in ans],
            "s_pop": row.get("s_pop"),
        })
    write_jsonl(out / "popqa_100.jsonl", qa_rows)

    print(json.dumps({
        "n_articles": n_art,
        "fact_train": len(fact_train),
        "fact_eval": len(fact_eval),
        "anchor_train": len(anchor_train),
        "anchor_eval": len(anchor_eval),
        "popqa_100": len(qa_rows),
        "wt2_test_paras": min(60, len(wt_test_paras)),
    }))


if __name__ == "__main__":
    main()
