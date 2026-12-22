"""Build public teacher-forced NLL and factual/STEM QA JSONL suites for Track 1 & Track 3.

Uses strictly public Hugging Face datasets (zero private/sealed data) and writes:
  - nll_eval.jsonl   (WikiText-2 test chunks + encyclopedic passages)
  - qa_eval.jsonl    (PopQA long-tail factual + optional STEM prompts)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

from datasets import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-nll", type=int, default=40)
    ap.add_argument("--n-qa", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. WikiText-2 test chunks (~150-350 words each)
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    paras = [r["text"].strip() for r in wt if len(r["text"].strip()) >= 400 and not r["text"].strip().startswith("=")]
    rng.shuffle(paras)
    nll_rows = []
    for i, p in enumerate(paras[: args.n_nll]):
        nll_rows.append({"id": f"wt2_{i:03d}", "source": "wikitext2_test", "prompt": p[:1800]})
    (out_dir / "nll_eval.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in nll_rows) + "\n", encoding="utf-8"
    )

    # 2. PopQA long-tail factual QA (public)
    pop = load_dataset("akariasai/PopQA", split="test")
    idxs = list(range(len(pop)))
    rng.shuffle(idxs)
    qa_rows = []
    for i, idx in enumerate(idxs[: args.n_qa]):
        row = pop[idx]
        q = str(row["question"]).strip()
        ans_raw = row["possible_answers"]
        if isinstance(ans_raw, str):
            try:
                ans = json.loads(ans_raw)
            except Exception:
                ans = [ans_raw]
        else:
            ans = list(ans_raw)
        qa_rows.append(
            {
                "id": f"popqa_{i:03d}",
                "source": "popqa",
                "question": q,
                "prompt": f"[INST] Answer concisely with only the entity or fact.\n\nQuestion: {q} [/INST]",
                "answers": [str(a) for a in ans],
                "s_pop": row.get("s_pop"),
            }
        )
    (out_dir / "qa_eval.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in qa_rows) + "\n", encoding="utf-8"
    )
    print(json.dumps({"n_nll": len(nll_rows), "n_qa": len(qa_rows), "out_dir": str(out_dir)}))


if __name__ == "__main__":
    main()
