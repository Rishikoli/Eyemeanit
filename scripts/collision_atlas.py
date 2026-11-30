"""Collision atlas (#1): how many messages are one gaze slip from their own opposite?

For every phrase, generate its meaning-flipping twins (eyemeanit/twins.py) and classify
the closest twin on the keyboard:
  same-initials   abbreviations identical: ambiguous even with perfect typing
  one-slip        one slip turns one abbreviation into the other
  shared-slip     one slip on each can produce the same typed string
  safe            no single-slip typing is shared

Run on the gate seed now (preview); rerun on the full template set later.

  python scripts/collision_atlas.py
  python scripts/collision_atlas.py --seed-file data/seeds/<full_templates>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.abbreviate import abbreviate  # noqa: E402
from eyemeanit.keyboard import reachable, slip_distance  # noqa: E402
from eyemeanit.twins import is_robust, is_structural, twins  # noqa: E402

HEADLINE = ("same-initials", "one-slip")

ORDER = ["same-initials", "one-slip", "shared-slip", "safe"]


def classify(a: str, b: str) -> str:
    x, y = abbreviate(a), abbreviate(b)
    if x == y:
        return "same-initials"
    if min(slip_distance(x, y), slip_distance(y, x)) <= 1:
        return "one-slip"
    if reachable(x) & reachable(y):
        return "shared-slip"
    return "safe"


def load_phrases(seed_file: Path) -> list[tuple[str, str]]:
    """Natural phrases only: general targets + hard negatives. Contrast pairs are excluded
    because they were chosen to collide and would bias the count."""
    data = json.loads(seed_file.read_text(encoding="utf-8"))
    out = [(g["target"], g["lang"]) for g in data.get("general", [])]
    for pair in data.get("contrast_pairs", []):
        out += [(hn, pair["lang"]) for hn in pair.get("hard_negatives", [])]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-file", default=str(ROOT / "data/seeds/gate_seed.json"))
    ap.add_argument("--out", default=str(ROOT / "results/atlas"))
    args = ap.parse_args()

    phrases = load_phrases(Path(args.seed_file))
    per_phrase, rule_stats, examples = [], defaultdict(Counter), defaultdict(list)
    for phrase, lang in phrases:
        best = {"robust": "safe", "structural": "safe", "layout": "safe"}
        found = [(t, r) for t, r in twins(phrase, lang) if is_robust(r)]
        for twin, rule in found:
            c = classify(phrase, twin)
            rule_stats[rule][c] += 1
            kinds = ["robust", "structural" if is_structural(rule) else "layout"]
            for k in kinds:
                if ORDER.index(c) < ORDER.index(best[k]):
                    best[k] = c
            if c != "safe" and len(examples[c]) < 12:
                examples[c].append({"phrase": phrase, "twin": twin, "rule": rule,
                                    "abbr": f"{abbreviate(phrase)} / {abbreviate(twin)}"})
        per_phrase.append({"phrase": phrase, "lang": lang, "n_twins": len(found), "closest": best["robust"],
                           "closest_structural": best["structural"], "closest_layout": best["layout"]})

    n = len(per_phrase)

    def share(key: str, buckets=HEADLINE) -> float:
        return sum(p[key] in buckets for p in per_phrase) / n if n else 0.0

    by_lang = defaultdict(Counter)
    for p in per_phrase:
        by_lang[p["lang"]][p["closest"]] += 1

    summary = {
        "n_phrases": n,
        "phrases_with_any_twin": sum(p["n_twins"] > 0 for p in per_phrase),
        "closest_twin": {k: sum(p["closest"] == k for p in per_phrase) for k in ORDER},
        "headline_share": share("closest"),
        "headline_share_structural": share("closest_structural"),
        "headline_share_layout": share("closest_layout"),
        "shared_slip_only_share": sum(p["closest"] == "shared-slip" for p in per_phrase) / n if n else 0.0,
        "by_lang": {lang: dict(c) for lang, c in by_lang.items()},
        "by_rule": {r: dict(c) for r, c in sorted(rule_stats.items())},
        "examples": examples,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "atlas_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "atlas_phrases.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in per_phrase))

    print(f"phrases: {n}   with at least one plausible meaning-flipping twin: {summary['phrases_with_any_twin']}")
    print("(particle swaps like on/off, in/out, up/down are excluded: they often make nonsense twins)")
    for k in ORDER:
        c = summary["closest_twin"][k]
        print(f"  closest twin {k:<14} {c:4d}  ({100 * c / n:4.1f}%)")
    print(f"\nHEADLINE: {100 * summary['headline_share']:.1f}% of messages have an opposite with the same "
          f"initials or one slip away")
    print(f"  from negation flips (any keyboard layout): {100 * summary['headline_share_structural']:.1f}%")
    print(f"  from antonym swaps (depends on QWERTY):     {100 * summary['headline_share_layout']:.1f}%")
    print(f"  reported separately, 'shared slip' only:     {100 * summary['shared_slip_only_share']:.1f}%"
          f"  (needs the one differing letter to be dropped)")
    print("\nper rule (how often each kind of flip is dangerous on QWERTY):")
    for r, c in summary["by_rule"].items():
        tot = sum(c.values())
        bad = tot - c.get("safe", 0)
        print(f"  {r:<32} {bad}/{tot} dangerous   {dict(c)}")
    print("\nexamples:")
    for k in ORDER[:3]:
        for e in examples.get(k, [])[:4]:
            print(f"  [{k}] {e['phrase']!r} <-> {e['twin']!r}  ({e['abbr']}, {e['rule']})")
    print(f"\nwrote {out}/atlas_summary.json")


if __name__ == "__main__":
    main()
