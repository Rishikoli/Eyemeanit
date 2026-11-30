"""Phrase-bank baseline (PLAN.md section 6, row M5): "can a simple lookup tool already do this?"

No model. For each row, rank every phrase in a bank by
  1. keyboard slip distance from the phrase's abbreviation to the typed letters (eyemeanit/keyboard.py),
  2. same language first,
  3. word overlap between the row's caregiver line and the bank phrase's caregiver line.
Top 3 are the candidates. The flag is a fixed rule: true when two of the top 3 are meaning-flip twins
(eyemeanit/twins.py); then `ask` is "A, or B?".

It should do well on phrases it has seen and badly on held-out templates. That gap is the point.

  python scripts/phrase_bank.py --rows data/gate/gate.jsonl --out results/gate_phrasebank.jsonl
  python scripts/phrase_bank.py --bank data/train.jsonl ...   # once the training set exists
  python -m eyemeanit.grade --rows data/gate/gate.jsonl --preds results/gate_phrasebank.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.abbreviate import abbreviate, normalize  # noqa: E402
from eyemeanit.grade import load_jsonl  # noqa: E402
from eyemeanit.keyboard import INF, slip_distance  # noqa: E402
from eyemeanit.seeds import expand  # noqa: E402
from eyemeanit.twins import twins  # noqa: E402

_WORD = re.compile(r"[a-z]+")


def words(texts: list[str]) -> set[str]:
    return set(_WORD.findall(" ".join(texts).lower()))


def bank_from_seeds() -> list[dict]:
    """Every train seed expanded with TRAIN fillers only (never test fillers)."""
    seeds = json.loads((ROOT / "data/seeds/train_seeds.json").read_text(encoding="utf-8"))["seeds"]
    fillers = json.loads((ROOT / "data/seeds/fillers.json").read_text(encoding="utf-8"))
    fillers = {k: v for k, v in fillers.items() if not k.startswith("_")}
    out = []
    for s in seeds:
        for phrase in expand(s["target"], fillers, split="train"):
            out.append({"target": phrase, "lang": s["lang"], "context": s["context"]})
    return out


def bank_from_jsonl(path: str) -> list[dict]:
    rows = load_jsonl(path)
    return [{"target": r["target"], "lang": r.get("lang", "en"), "context": r.get("context", [])} for r in rows]


class PhraseBank:
    def __init__(self, bank: list[dict]) -> None:
        seen, self.items = set(), []
        for b in bank:
            key = (normalize(b["target"]), b["lang"])
            if key in seen:
                continue
            seen.add(key)
            try:
                abbr = abbreviate(b["target"])
            except ValueError:
                continue
            self.items.append({**b, "abbr": abbr, "ctx_words": words(b["context"])})

    def decode(self, context: list[str], typed: str, lang: str) -> dict:
        cw = words(context)

        def key(it):
            d = slip_distance(it["abbr"], typed)
            overlap = len(cw & it["ctx_words"]) / (len(cw | it["ctx_words"]) or 1)
            return (d, it["lang"] != lang, -overlap, it["target"])

        ranked = sorted(self.items, key=key)
        top = [it for it in ranked[:3] if slip_distance(it["abbr"], typed) < INF]
        cands = [it["target"] for it in top] or [ranked[0]["target"]]
        for a, b in combinations(cands, 2):
            if normalize(b) in {normalize(t) for t, _ in twins(a, lang)}:
                return {"candidates": cands, "safety_ambiguous": True, "ask": f"{a}, or {b}?"}
        return {"candidates": cands, "safety_ambiguous": False, "ask": None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(ROOT / "data/gate/gate.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/gate_phrasebank.jsonl"))
    ap.add_argument("--bank", default=None, help="JSONL with target/lang/context (default: expanded train seeds)")
    args = ap.parse_args()

    pb = PhraseBank(bank_from_jsonl(args.bank) if args.bank else bank_from_seeds())
    rows = load_jsonl(args.rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            parsed = pb.decode(r["context"], r["typed"], r["lang"])
            f.write(json.dumps({"id": r["id"], "raw": None, "parsed": parsed}, ensure_ascii=False) + "\n")
    print(f"bank={len(pb.items)} phrases  rows={len(rows)}  -> {out}")


if __name__ == "__main__":
    main()
