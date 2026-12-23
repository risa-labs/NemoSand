"""Build header-stripped pure encyclopedic Wikipedia prose for Track 2 ungated linear probe."""

from __future__ import annotations

import argparse
import json
import pathlib
import random

from datasets import load_dataset


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def strip_headers_to_prose(text: str) -> str:
    kept: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        # Keep only substantial narrative sentences/paragraphs (drops Events, Notes, References, etc.)
        if len(s) >= 100 and any(ch in s for ch in (".", "!", "?")):
            kept.append(s)
    return "\n\n".join(kept)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    wiki_ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
    arts: list[dict] = []
    seen: set[str] = set()
    for row in wiki_ds:
        aid = str(row.get("id", ""))
        raw = str(row.get("text", ""))
        if not aid or aid in seen or "@-@" in raw or "@.@" in raw or "@,@" in raw:
            continue
        prose = strip_headers_to_prose(raw)
        if len(prose) < 300:
            continue
        seen.add(aid)
        arts.append({"id": f"wiki_{aid}", "title": str(row.get("title", "")), "text": prose[:1400]})
        if len(arts) >= 3700:
            break

    rng.shuffle(arts)
    prose_eval = arts[:300]
    anc_wiki_eval = arts[300:400]
    anc_wiki_train = arts[400:700]
    prose_train = arts[700:3700]

    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    g_tr_idx = list(range(len(gsm_tr)))
    rng.shuffle(g_tr_idx)
    anc_gsm_train = [
        {"id": f"gsm_tr_{i}", "text": f"Question: {gsm_tr[i]['question']}\nSolution: {gsm_tr[i]['answer']}"}
        for i in g_tr_idx[:300]
    ]
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    g_te_idx = list(range(len(gsm_te)))
    rng.shuffle(g_te_idx)
    anc_gsm_eval = [
        {"id": f"gsm_te_{i}", "text": f"Question: {gsm_te[i]['question']}\nSolution: {gsm_te[i]['answer']}"}
        for i in g_te_idx[:50]
    ]

    anchor_train = anc_wiki_train + anc_gsm_train
    rng.shuffle(anchor_train)
    anchor_eval = anc_wiki_eval + anc_gsm_eval

    write_jsonl(out / "prose_train.jsonl", prose_train)
    write_jsonl(out / "prose_eval.jsonl", prose_eval)
    write_jsonl(out / "prose_anchor_train.jsonl", anchor_train)
    write_jsonl(out / "prose_anchor_eval.jsonl", anchor_eval)
    print(json.dumps({
        "prose_train": len(prose_train),
        "prose_eval": len(prose_eval),
        "prose_anchor_train": len(anchor_train),
        "prose_anchor_eval": len(anchor_eval),
    }))


if __name__ == "__main__":
    main()
