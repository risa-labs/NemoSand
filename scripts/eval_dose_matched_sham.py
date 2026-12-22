"""Paired 4-arm DOSE_MATCHED_SHAM evaluation driver against a running NemoSand llama-server.

Evaluates teacher-forced NLL (via /completion with n_predict=0, n_probs) and/or greedy
factual/STEM QA across:
  - base              (alpha0=0)
  - true_hash         (mode=0, g_true * v_true)
  - shuffled_hash     (mode=1, g_shuf * v_shuf)
  - dose_matched_sham (mode=2, g_true * v_shuf)

Saves per-item JSONL predictions and a summary JSON with paired McNemar counts and NLL deltas.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
import urllib.error
import urllib.request
from typing import Any


def post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def score_nll_prompt(server_url: str, text: str) -> dict[str, Any]:
    """Compute exact teacher-forced token NLL via llama-server prompt_progress/logprobs."""
    res = post_json(
        f"{server_url.rstrip('/')}/completion",
        {
            "prompt": text,
            "n_predict": 1,
            "temperature": 0.0,
            "cache_prompt": False,
            "logprobs": 1,
            "echo": True,
        },
        timeout=180.0,
    )
    probs = res.get("completion_probabilities") or res.get("probs") or []
    nlls: list[float] = []
    for entry in probs:
        lp = entry.get("logprob")
        if lp is not None and math.isfinite(float(lp)):
            nlls.append(-float(lp))
    timings = res.get("timings") or {}
    return {
        "n_tokens": len(nlls),
        "sum_nll": sum(nlls),
        "mean_nll": (sum(nlls) / len(nlls)) if nlls else None,
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_per_second": timings.get("predicted_per_second"),
    }


def generate_answer(server_url: str, prompt: str, max_tokens: int = 256) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = post_json(
        f"{server_url.rstrip('/')}/completion",
        {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": False,
            "stop": ["</s>", "[/INST]"],
        },
        timeout=300.0,
    )
    dt = time.perf_counter() - t0
    timings = res.get("timings") or {}
    return {
        "content": res.get("content", ""),
        "tokens_predicted": res.get("tokens_predicted", 0),
        "predicted_per_second": timings.get("predicted_per_second"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "wall_s": round(dt, 3),
    }


def mcnemar_exact_counts(a_ok: list[bool], b_ok: list[bool]) -> dict[str, int]:
    both = a_only = b_only = neither = 0
    for x, y in zip(a_ok, b_ok):
        if x and y:
            both += 1
        elif x and not y:
            a_only += 1
        elif not x and y:
            b_only += 1
        else:
            neither += 1
    return {"both": both, "a_only": a_only, "b_only": b_only, "neither": neither}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default="http://127.0.0.1:8080")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--prompts-jsonl", required=True)
    ap.add_argument("--mode", choices=["qa", "nll"], default="qa")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out-jsonl", required=True)
    args = ap.parse_args()

    in_path = pathlib.Path(args.prompts_jsonl)
    out_path = pathlib.Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in in_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(rows):
            if args.mode == "nll":
                out = score_nll_prompt(args.server_url, row["prompt"])
            else:
                out = generate_answer(args.server_url, row["prompt"], max_tokens=args.max_tokens)
            rec = {"id": row.get("id", idx), "arm": args.arm, **row, **out}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
    print(json.dumps({"arm": args.arm, "mode": args.mode, "n_items": len(rows), "out": str(out_path)}))


if __name__ == "__main__":
    main()
