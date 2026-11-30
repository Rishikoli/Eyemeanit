"""Keyboard reranker baseline (PLAN.md section 6, row S1). No training, no credits.

Takes a base model's saved predictions and reorders its candidate phrases by how many keyboard slips
separate each phrase's first letters from what was typed (eyemeanit/keyboard.py slip_distance).
Candidates are pooled from the greedy answer and, if present, the `samples` field written by
`run_baseline.py --samples N`. Ties keep the model's own order (greedy first, then by how often a
sample proposed it). The flag and the question are copied from the greedy answer unchanged.

--vote is the self-consistency baseline (prompting ladder P5) on the same samples: candidates ranked by
how many sampled answers proposed them, and the flag set when most samples set it.

This shows what a post-hoc filter can and cannot do: it can push phrases that fit the letters to the
top, but it cannot invent a phrase the model never proposed, and it cannot fix the flag.

  python scripts/rerank.py --rows data/gate/gate.jsonl --preds results/baselines/gate_qwen35_4b_spaced.jsonl \
      --out results/baselines/gate_qwen35_4b_rerank.jsonl
  python -m eyemeanit.grade --rows data/gate/gate.jsonl --preds results/baselines/gate_qwen35_4b_rerank.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.abbreviate import abbreviate, normalize  # noqa: E402
from eyemeanit.grade import load_jsonl, parse_prediction  # noqa: E402
from eyemeanit.keyboard import INF, slip_distance  # noqa: E402


def letters_of(phrase: str) -> str | None:
    try:
        return abbreviate(normalize(phrase))
    except ValueError:
        return None


def pool(pred: dict) -> list[str]:
    """Candidate phrases in the model's own order: greedy first, then samples by frequency."""
    order: list[str] = []
    seen: set[str] = set()

    def add(c: str) -> None:
        k = normalize(c)
        if k and k not in seen:
            seen.add(k)
            order.append(c.strip())

    for c in (pred.get("parsed") or {}).get("candidates") or []:
        if isinstance(c, str):
            add(c)
    counts: Counter = Counter()
    first: dict[str, str] = {}
    for raw in pred.get("samples") or []:
        for c in (parse_prediction(raw) or {}).get("candidates") or []:
            if isinstance(c, str) and normalize(c):
                counts[normalize(c)] += 1
                first.setdefault(normalize(c), c)
    for k, _ in sorted(counts.items(), key=lambda kv: -kv[1]):
        add(first[k])
    return order


def rerank(typed: str, cands: list[str], k: int = 3) -> list[str]:
    def dist(c: str) -> float:
        lt = letters_of(c)
        return slip_distance(lt, typed) if lt else INF
    ranked = sorted(enumerate(cands), key=lambda ic: (dist(ic[1]), ic[0]))
    return [c for _, c in ranked[:k]]


def vote(pred: dict, k: int = 3) -> dict:
    """Self-consistency: majority over the greedy answer and every sample."""
    answers = [pred.get("parsed")] + [parse_prediction(r) for r in pred.get("samples") or []]
    answers = [a for a in answers if a]
    if not answers:
        return pred.get("parsed") or {"candidates": [], "safety_ambiguous": False, "ask": None}
    counts: Counter = Counter()
    first: dict[str, str] = {}
    for a in answers:
        for c in dict.fromkeys(normalize(x) for x in a["candidates"] if isinstance(x, str) and normalize(x)):
            counts[c] += 1
    for a in answers:
        for x in a["candidates"]:
            first.setdefault(normalize(x), x)
    flag = sum(a["safety_ambiguous"] for a in answers) * 2 > len(answers)
    ask = next((a.get("ask") for a in answers if a["safety_ambiguous"] and a.get("ask")), None) if flag else None
    return {"candidates": [first[c] for c, _ in counts.most_common(k)], "safety_ambiguous": flag, "ask": ask}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vote", action="store_true", help="self-consistency majority vote instead of reranking")
    args = ap.parse_args()
    rows = {r["id"]: r for r in load_jsonl(args.rows)}
    out, moved, pooled = [], 0, 0
    for p in load_jsonl(args.preds):
        row = rows[p["id"]]
        cands = pool(p)
        pooled += len(cands)
        old = list((p.get("parsed") or {}).get("candidates") or [])
        if args.vote:
            parsed = vote(p)
            new = parsed["candidates"]
        else:
            new = rerank(row["typed"], cands)
            parsed = dict(p.get("parsed") or {"safety_ambiguous": False, "ask": None})
            parsed["candidates"] = new
        moved += new[:1] != old[:1]
        out.append({"id": p["id"], "raw": json.dumps(parsed, ensure_ascii=False), "parsed": parsed,
                    "p_flag": None if args.vote else p.get("p_flag")})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{'voted' if args.vote else 'reranked'} {len(out)} rows; {pooled / max(len(out), 1):.1f} candidates pooled per row; "
          f"top-1 changed on {moved}; saved {args.out}")


if __name__ == "__main__":
    main()
