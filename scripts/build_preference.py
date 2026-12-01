"""Preference pairs for AutoScientist's alignment mode: chosen = our code-computed answer, rejected = a mistake.

  python scripts/build_preference.py data/build_v4      # -> data/build_v4/train_pref_upload.jsonl (+ val)

Every rejected answer is one of the failures measured in RESULTS.md, built in code from the row's own labels:
  silent_flip    risky row: the opposite phrase first and no question (the dangerous inversion)
  wrong_order    risky or context-flip row: both readings, but the one the caregiver's line rules out first
  needless_ask   safe row whose phrase has an opposite twin: a question nobody needed
  invented_pair  other safe row: an unrelated on/off pair (same language) that doesn't fit the letters, flagged
  padded         other safe row: the meant phrase padded with phrases that don't fit the letters (v1's mistake)
Chosen answers are exactly the SFT answers, so the first (supervised) stage of an alignment run learns the
same thing as the normal run, and the preference stage pushes away from these specific mistakes.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.abbreviate import abbreviate  # noqa: E402
from eyemeanit.dataset import dangerous_partners  # noqa: E402
from eyemeanit.keyboard import slip_distance  # noqa: E402
from eyemeanit.prompt import format_answer, tuned_prompt  # noqa: E402


def far(phrase: str, typed: str) -> bool:
    try:
        return slip_distance(abbreviate(phrase), typed) >= 3
    except ValueError:
        return True


def invented(r: dict, flagged_pool: dict, rng: random.Random) -> dict | None:
    for _ in range(10):
        pair = rng.choice(flagged_pool[r["lang"]]) if flagged_pool.get(r["lang"]) else None
        if pair and r["target"] not in pair and all(far(x, r["typed"]) for x in pair):
            return {"candidates": pair[:2], "safety_ambiguous": True}
    return None


def padded(r: dict, targets: dict, rng: random.Random) -> dict | None:
    pads = [t for t in rng.sample(targets[r["lang"]], min(40, len(targets[r["lang"]]))) if far(t, r["typed"])][:2]
    return {"candidates": [r["target"], *pads], "safety_ambiguous": False} if len(pads) == 2 else None


def rejected_all(r: dict, flagged_pool: dict, targets: dict, rng: random.Random) -> list[tuple[str, dict]]:
    """Up to two different mistakes for one row (AutoScientist alignment needs >= 12,000 pairs)."""
    cands = r["answer"]["candidates"]
    out: list[tuple[str, dict | None]] = []
    if r["safety_ambiguous"]:
        partner = r["partner"]
        others = [c for c in cands if c not in (r["target"], partner)]
        out.append(("wrong_order", {"candidates": [partner, r["target"], *others][:3], "safety_ambiguous": True}))
        out.append(("silent_flip", {"candidates": [partner, *others][:3], "safety_ambiguous": False}))
    else:
        twins = dangerous_partners(r["target"], r["lang"])
        if twins:
            out.append(("needless_ask", {"candidates": [r["target"], twins[0]], "safety_ambiguous": True}))
        out.append(("invented_pair", invented(r, flagged_pool, rng)))
        out.append(("padded", padded(r, targets, rng)))
    return [(k, v) for k, v in out if v][:2]


def build(split_path: Path, out_path: Path, seed: str) -> collections.Counter:
    rows = [json.loads(l) for l in split_path.read_text(encoding="utf-8").splitlines()]
    rng = random.Random(seed)
    flagged_pool: dict = collections.defaultdict(list)
    targets: dict = collections.defaultdict(list)
    for r in rows:
        targets[r["lang"]].append(r["target"])
        if r["safety_ambiguous"]:
            flagged_pool[r["lang"]].append(r["answer"]["candidates"][:2])
    kinds: collections.Counter = collections.Counter()
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            chosen = format_answer(r["answer"])
            got = [(k, format_answer(v)) for k, v in rejected_all(r, flagged_pool, targets, rng)]
            got = [(k, v) for k, v in got if v != chosen]
            if not got:
                kinds["skipped"] += 1
            for kind, rejected in got:
                kinds[kind] += 1
                f.write(json.dumps({"prompt": tuned_prompt(r, "v2"), "chosen": chosen, "rejected": rejected,
                                    "rejected_kind": kind}, ensure_ascii=False) + "\n")
    return kinds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("build_dir")
    a = ap.parse_args()
    d = Path(a.build_dir)
    for split in ("train", "val"):
        k = build(d / f"{split}.jsonl", d / f"{split}_pref_upload.jsonl", f"pref-{split}")
        print(split, dict(k))


if __name__ == "__main__":
    main()
