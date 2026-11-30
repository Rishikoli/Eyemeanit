"""Validate seed files before they go to Adaptive Data or into a test set.

  python scripts/check_seeds.py                       # checks data/seeds/train_seeds.json
  python scripts/check_seeds.py --file data/seeds/test_seeds.json --split test_only

Checks, for every phrase after slot filling:
  - 2-7 words, a-z initials, no digits (abbreviate() rules)
  - no duplicate ids / phrases
  - TRAIN: no test-only filler word anywhere (target or context), and no exact overlap
    with the gate set or the context-flip set
Then prints coverage stats: domains, languages, lengths, and how many phrases have a
meaning-flipping twin (material for automatic contrast rows).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.abbreviate import abbreviate, normalize  # noqa: E402
from eyemeanit.seeds import expand, test_only_words  # noqa: E402
from eyemeanit.twins import is_robust, twins  # noqa: E402


def eval_phrases() -> set[str]:
    """Every phrase in the gate and context-flip sets (they must never appear in train)."""
    out = set()
    gate = json.loads((ROOT / "data/seeds/gate_seed.json").read_text())
    for g in gate["general"]:
        out |= {normalize(g["target"])} | {normalize(a) for a in g.get("aliases", [])}
    for p in gate["contrast_pairs"]:
        out |= {normalize(p["a"]), normalize(p["b"])} | {normalize(h) for h in p["hard_negatives"]}
    flip = json.loads((ROOT / "data/seeds/context_flip_seed.json").read_text())
    for it in flip["items"]:
        out |= {normalize(it["a"]), normalize(it["b"])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "data/seeds/train_seeds.json"))
    ap.add_argument("--split", default="train", choices=["train", "test"])
    args = ap.parse_args()

    fillers = json.loads((ROOT / "data/seeds/fillers.json").read_text())
    fillers = {k: v for k, v in fillers.items() if not k.startswith("_")}
    data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    seeds = data["seeds"]
    banned = test_only_words(fillers) if args.split == "train" else set()
    evals = eval_phrases()
    if args.split == "test":
        # Test phrases must not appear in train (after train slot filling).
        train = json.loads((ROOT / "data/seeds/train_seeds.json").read_text())["seeds"]
        evals |= {normalize(p) for s in train for p in expand(s["target"], fillers, "train")}

    errors, phrases, seen_ids, seen_phr = [], [], set(), {}
    for s in seeds:
        sid = s["id"]
        if sid in seen_ids:
            errors.append(f"{sid}: duplicate id")
        seen_ids.add(sid)
        text_all = " ".join(s["context"] + [s["target"]]).lower()
        for w in banned:
            if re.search(rf"\b{re.escape(w)}\b", text_all):
                errors.append(f"{sid}: contains test-only filler {w!r}")
        if sid.startswith("EXAMPLE"):
            print(f"note: {sid} is an example entry; replace it with your own")
        try:
            filled = expand(s["target"], fillers, args.split)
        except KeyError as e:
            errors.append(f"{sid}: {e}")
            continue
        for ph in filled:
            n = len(ph.split())
            if not 2 <= n <= 7:
                errors.append(f"{sid}: {ph!r} has {n} words")
            try:
                abbreviate(ph)
            except ValueError as e:
                errors.append(f"{sid}: {e}")
            key = normalize(ph)
            if key in evals:
                where = "train seeds or the gate/flip sets" if args.split == "test" else "the gate/context-flip eval sets"
                errors.append(f"{sid}: {ph!r} already appears in {where} (leak)")
            if key in seen_phr and seen_phr[key] != sid:
                errors.append(f"{sid}: {ph!r} duplicates {seen_phr[key]}")
            seen_phr[key] = sid
            phrases.append((sid, s["domain"], s["lang"], ph))

    pairs = data.get("contrast_pairs", [])
    if pairs:
        from eyemeanit.ambiguity import validate_pair
        for pr in pairs:
            try:
                validate_pair(pr)
            except ValueError as e:
                errors.append(str(e))
            for side in ("a", "b"):
                if normalize(pr[side]) in evals:
                    errors.append(f"pair {pr['id']}: {pr[side]!r} already appears elsewhere (leak)")
        print(f"contrast pairs: {len(pairs)}  classes: {dict(Counter(p['cls'] for p in pairs))}")

    n_seeds = len(seeds)
    if args.split == "test":
        print("seeds by split:", dict(Counter(s.get("split", "?") for s in seeds)))
        tow = test_only_words(fillers)
        uses_test_filler = sum(any(re.search(rf"\b{re.escape(w)}\b", p[3].lower()) for w in tow) for p in phrases)
        print(f"phrases using a test-only filler: {uses_test_filler}/{len(phrases)} (aim ~20%)")
        print(f"phonetic rows: {sum(bool(s.get('phonetic_aliases')) for s in seeds)} (aim 20-30)")
    print(f"seeds: {n_seeds}   phrases after slot filling: {len(phrases)}")
    print("seeds by domain:", dict(Counter(s["domain"] for s in seeds)))
    langs = Counter(s["lang"] for s in seeds)
    print("seeds by language:", dict(langs), f"(hinglish {100 * langs['hinglish'] / n_seeds:.0f}%)")
    print("phrase length (words):", dict(sorted(Counter(len(p[3].split()) for p in phrases).items())))
    with_twin = sum(any(is_robust(r) for _, r in twins(p[3], p[2])) for p in phrases)
    print(f"phrases with a plausible meaning-flipping twin: {with_twin}/{len(phrases)} "
          f"({100 * with_twin / max(1, len(phrases)):.0f}%)  <- material for automatic contrast rows")
    if errors:
        print(f"\n{len(errors)} problem(s):")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("\nOK: no problems found")


if __name__ == "__main__":
    main()
