"""v3: turn Adaptive Data's generated context-flip pairs into training flip items, checked in code.

  python scripts/flip_from_adapted.py adaption_runs/flip_v3/adapted.jsonl
  # -> data/seeds/train_flip_adapted.json (same item format as train_flip_seed.json)

Each generated row: prompt "reply a / reply b", completion "caregiver line for a / caregiver line for b".
A pair is kept only if, in code:
  - b is an opposite-meaning twin of a (dataset.dangerous_partners), and some typed form fits both
    within one slip (ambiguity.is_safety_ambiguous): the label is computed, never taken from the generator;
  - both replies are 2-7 plain words, the lines are 3-20 words, differ, and don't contain their reply;
  - no phrase is a test, dev, gate or real-gaze phrase, and no test-only filler word is used;
  - it doesn't repeat a pair we already have.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit import dataset as D  # noqa: E402
from eyemeanit.abbreviate import abbreviate, normalize  # noqa: E402
from eyemeanit.ambiguity import is_safety_ambiguous  # noqa: E402

OUT = ROOT / "data/seeds/train_flip_adapted.json"
_WORDS = re.compile(r"^[a-z' ]+$")
# Fallback for verbs the twin rules don't list ("geyser chalao" / "geyser mat chalao"): the two replies differ
# by exactly one of these words (inserted, or swapped for its partner).
NEGATORS = {"dont", "don't", "not", "no", "mat", "nahi"}
SWAPS = {frozenset(p) for p in (("on", "off"), ("start", "stop"), ("no", "more"), ("haan", "nahi"),
                               ("garam", "thanda"), ("do", "dont"), ("do", "don't"))}


def one_word_flip(a: str, b: str) -> bool:
    wa, wb = a.split(), b.split()
    if abs(len(wa) - len(wb)) == 1:  # one negator inserted
        long, short = (wa, wb) if len(wa) > len(wb) else (wb, wa)
        return any(long[:i] + long[i + 1:] == short and long[i] in NEGATORS for i in range(len(long)))
    if len(wa) == len(wb):
        diff = [(x, y) for x, y in zip(wa, wb) if x != y]
        return len(diff) == 1 and frozenset(diff[0]) in SWAPS
    return False


def split2(text) -> tuple[str, str] | None:
    parts = [p.strip() for p in str(text or "").split(" / ")]
    return (parts[0], parts[1]) if len(parts) == 2 and all(parts) else None


def candidates(r: dict) -> list[tuple[str, str, str, str]]:
    """All (reply a, reply b, line a, line b) found in one generated row.

    Adaptive Data returned pairs in several shapes (Nov 30): a replies line in `enhanced_prompt` with the
    lines in `enhanced_completion`; or, more often, blocks inside `enhanced_completion` alone, a replies
    line followed by a caregiver-lines line, sometimes several blocks per row. Rows with replies but no
    lines are skipped. Every candidate still goes through check() in code."""
    out = []
    pr, co = split2(r.get("enhanced_prompt")), split2(r.get("enhanced_completion"))
    if pr and co and "\n" not in str(r.get("enhanced_completion")):
        out.append((*pr, *co))
    lines = [x.strip(" -*\t") for x in str(r.get("enhanced_completion") or "").splitlines() if " / " in x]
    for first, second in zip(lines, lines[1:]):
        a, b = split2(first) or ("", "")
        ca, cb = split2(second) or ("", "")
        short = all(1 <= len(x.split()) <= 7 for x in (a, b))
        longer = all(len(x.split()) >= 3 for x in (ca, cb)) and len(ca.split()) + len(cb.split()) > len(a.split()) + len(b.split())
        if a and ca and short and longer:
            out.append((a, b, ca, cb))
    return out


def check(a: str, b: str, ca: str, cb: str, forbidden: set[str], bad_words: set[str]) -> tuple[list[str], str]:
    a, b = normalize(a), normalize(b)
    lang = D.guess_lang(a + " " + b + " " + ca + " " + cb)
    why = []
    for x in (a, b):
        if not _WORDS.match(x) or not 2 <= len(x.split()) <= 7:
            why.append(f"reply shape: {x!r}")
        if x in forbidden:
            why.append(f"held-out phrase: {x!r}")
        if set(x.split()) & bad_words:
            why.append(f"test-only word in {x!r}")
    for line, reply in ((ca, a), (cb, b)):
        if not 3 <= len(line.split()) <= 20:
            why.append(f"line length: {line!r}")
        if reply in normalize(line):
            why.append(f"line gives the answer away: {line!r}")
    if normalize(ca) == normalize(cb):
        why.append("same line twice")
    if not why:
        twins = {normalize(t) for t in D.dangerous_partners(a, lang)} | {
            normalize(t) for t in D.dangerous_partners(b, lang)}
        if b not in twins and a not in twins and not one_word_flip(a, b):
            why.append("not an opposite-meaning twin")
        elif not [t for t in dict.fromkeys((abbreviate(a), abbreviate(b))) if is_safety_ambiguous(t, a, b)]:
            why.append("not within one slip")
    return why, lang


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("adapted")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    forbidden = D.forbidden_phrases(ROOT / "data/seeds/test_seeds.json")
    bad_words = D.bad_filler_words()
    seen = {frozenset((normalize(it["a"]), normalize(it["b"])))
            for it in json.loads((ROOT / "data/seeds/train_flip_seed.json").read_text(encoding="utf-8"))["items"]}
    items, reasons, n = [], {}, 0
    for line in Path(args.adapted).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("original_prompt") or (r.get("completion") and not r.get("expand_row_source")):
            continue  # one of our 45 seed rows, not a new one
        n += 1
        found = candidates(r)
        if not found:
            reasons["no usable pair (format)"] = reasons.get("no usable pair (format)", 0) + 1
            continue
        for a, b, ca, cb in found:
          why, lang = check(a, b, ca, cb, forbidden, bad_words)
          key = frozenset((normalize(a), normalize(b)))
          if not why and key in seen:
              why = ["duplicate pair"]
          if why:
              k = why[0].split(":")[0]
              reasons[k] = reasons.get(k, 0) + 1
              continue
          seen.add(key)
          a, b = normalize(a), normalize(b)
          typed = [t for t in dict.fromkeys((abbreviate(a), abbreviate(b))) if is_safety_ambiguous(t, a, b)]
          items.append({"id": f"AF{len(items) + 1:03d}", "lang": lang, "domain": "adapted", "a": a, "b": b,
                        "typed_options": typed, "ctx_a": [ca.strip()], "ctx_b": [cb.strip()]})
    Path(args.out).write_text(json.dumps({
        "_doc": "v3 TRAINING context-flip pairs generated by Adaption Adaptive Data from our 45 training flip "
                "pairs (FLIP_BLUEPRINT), then checked in code (scripts/flip_from_adapted.py). Never dev or test.",
        "items": items}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{n} generated pairs -> kept {len(items)} "
          f"({sum(i['lang'] == 'hinglish' for i in items)} Hinglish). Dropped: {reasons}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
