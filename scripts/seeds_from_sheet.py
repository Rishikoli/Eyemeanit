"""Write the test seeds as three simple sheets, then convert and check them.

  data/seeds/test_templates.csv  domain, lang, caregiver, reply, other_spelling
  data/seeds/test_pairs.csv      domain, lang, caregiver, phrase_a, phrase_b, alarm, hard_negative_1, hard_negative_2
  data/seeds/test_flips.csv      domain, lang, phrase_a, situation_a, phrase_b, situation_b, alarm

  python scripts/seeds_from_sheet.py          # check every row, show progress, write the JSON if clean
  python scripts/seeds_from_sheet.py --check  # check only, write nothing

Fill them in any spreadsheet (export as CSV) or a text editor. Lines starting with # are skipped.
Everything that can be computed is computed: ids, the pair class (A/B/C), the typed letters of a
flip pair. Writes data/seeds/test_seeds.json (+ .bak of the old one) and data/seeds/test_flip_seed.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.abbreviate import abbreviate, normalize  # noqa: E402
from eyemeanit.ambiguity import geometric_class, is_safety_ambiguous, validate_pair  # noqa: E402
from eyemeanit.seeds import expand, test_only_words  # noqa: E402
from eyemeanit.twins import twins  # noqa: E402

SEEDS = ROOT / "data/seeds"
DOMAINS = {"pain", "food", "medication", "hygiene", "social", "comfort", "emergency"}
GOALS = {"templates (test_id)": 100, "templates (emergency)": 40, "contrast pairs": 40, "flip pairs": 27,
         "hinglish share %": 25, "phonetic rows": 20, "test-only filler %": 20}


def rows(name: str) -> list[tuple[int, dict]]:
    path = SEEDS / name
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()]
    out = []
    reader = csv.DictReader(lines)
    for i, r in enumerate(reader, start=2):
        first = next(iter(r.values()), "") or ""
        if first.strip().startswith("#") or not any((v or "").strip() for v in r.values()):
            continue
        out.append((i, {k.strip(): (v or "").strip() for k, v in r.items() if k}))
    return out


def known_phrases() -> set[str]:
    """Phrases the test must not reuse: train seeds (after filling), the gate and the context-flip set."""
    fillers = json.loads((SEEDS / "fillers.json").read_text())
    fillers = {k: v for k, v in fillers.items() if not k.startswith("_")}
    out = set()
    for s in json.loads((SEEDS / "train_seeds.json").read_text())["seeds"]:
        out |= {normalize(p) for p in expand(s["target"], fillers, "train")}
    gate = json.loads((SEEDS / "gate_seed.json").read_text())
    for g in gate["general"]:
        out.add(normalize(g["target"]))
    for p in gate["contrast_pairs"]:
        out |= {normalize(p["a"]), normalize(p["b"])}
    for name in ("context_flip_seed.json", "train_flip_seed.json"):  # dev flip set + v2 training flip pairs
        if (SEEDS / name).exists():
            for it in json.loads((SEEDS / name).read_text())["items"]:
                out |= {normalize(it["a"]), normalize(it["b"])}
    return out


def phrase_errors(ph: str, known: set[str]) -> list[str]:
    errs = []
    n = len(ph.split())
    if not 2 <= n <= 7:
        errs.append(f"{ph!r} has {n} words (need 2-7)")
    try:
        abbreviate(ph)
    except ValueError as e:
        errs.append(str(e))
    if normalize(ph) in known:
        errs.append(f"{ph!r} already exists in the training seeds or a dev set; write a fresh one")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="check only, write nothing")
    args = ap.parse_args()
    fillers = json.loads((SEEDS / "fillers.json").read_text())
    fillers = {k: v for k, v in fillers.items() if not k.startswith("_")}
    test_words = test_only_words(fillers)
    known = known_phrases()
    errors: list[str] = []
    seen: dict[str, str] = {}

    def common(where: str, r: dict) -> None:
        if r.get("domain") not in DOMAINS:
            errors.append(f"{where}: domain must be one of {sorted(DOMAINS)}")
        if r.get("lang") not in ("en", "hinglish"):
            errors.append(f"{where}: lang must be en or hinglish")

    def dup(where: str, ph: str) -> None:
        k = normalize(ph)
        if k in seen:
            errors.append(f"{where}: {ph!r} repeats {seen[k]}")
        seen.setdefault(k, where)

    seeds = []
    for line, r in rows("test_templates.csv"):
        where = f"test_templates.csv line {line}"
        common(where, r)
        for e in phrase_errors(r.get("reply", ""), known):
            errors.append(f"{where}: {e}")
        if not r.get("caregiver"):
            errors.append(f"{where}: caregiver line is empty")
        dup(where, r.get("reply", ""))
        s = {"id": f"t{len(seeds) + 1:03d}", "split": "test_ood_domain" if r.get("domain") == "emergency" else "test_id",
             "domain": r.get("domain"), "lang": r.get("lang"), "context": [r.get("caregiver", "")],
             "target": r.get("reply", "")}
        if r.get("other_spelling"):
            alt = r["other_spelling"]  # another accepted spelling (zyada/jyada); its first letter may differ
            if len(alt.split()) != len(s["target"].split()):
                errors.append(f"{where}: other spelling {alt!r} should have the same number of words as the reply")
            s["phonetic_aliases"] = [alt]
        seeds.append(s)

    pairs = []
    for line, r in rows("test_pairs.csv"):
        where = f"test_pairs.csv line {line}"
        common(where, r)
        a, b = r.get("phrase_a", ""), r.get("phrase_b", "")
        bad = phrase_errors(a, known) + phrase_errors(b, known)
        errors += [f"{where}: {e}" for e in bad]
        dup(where, a)
        dup(where, b)
        if bad:
            continue
        cls = geometric_class(a, b)
        if cls is None:
            errors.append(f"{where}: {a!r} ({abbreviate(a)}) and {b!r} ({abbreviate(b)}) are more than one slip "
                          "apart, so a slip can't confuse them")
            continue
        p = {"id": f"cp{len(pairs) + 1:02d}", "cls": "D" if r.get("alarm") in ("a", "b") else cls,
             "domain": r.get("domain"), "lang": r.get("lang"), "a": a, "b": b, "context": [r.get("caregiver", "")],
             "hard_negatives": [h for h in (r.get("hard_negative_1", ""), r.get("hard_negative_2", "")) if h]}
        if r.get("alarm") in ("a", "b"):
            p["alarm"] = r["alarm"]
        try:
            validate_pair(p)
        except ValueError as e:
            errors.append(f"{where}: {e}")
            continue
        pairs.append(p)

    flips = []
    for line, r in rows("test_flips.csv"):
        where = f"test_flips.csv line {line}"
        common(where, r)
        a, b = r.get("phrase_a", ""), r.get("phrase_b", "")
        bad = phrase_errors(a, known) + phrase_errors(b, known)
        errors += [f"{where}: {e}" for e in bad]
        if bad:
            continue
        if not (r.get("situation_a") and r.get("situation_b")):
            errors.append(f"{where}: both situations are needed")
        xa, xb = abbreviate(a), abbreviate(b)
        # the typed letters must be within one slip of both phrases (e.g. "don't" with the d missed)
        typed = next((x for x in (xa, xb) if is_safety_ambiguous(x, a, b)), None)
        if typed is None:
            errors.append(f"{where}: {a!r} ({xa}) and {b!r} ({xb}) are more than one slip apart")
            continue
        it = {"id": f"TF{len(flips) + 1:02d}", "lang": r.get("lang"), "domain": r.get("domain"), "typed": typed,
              "a": a, "b": b, "ctx_a": [r["situation_a"]], "ctx_b": [r["situation_b"]]}
        if r.get("alarm") in ("a", "b"):
            it["alarm"] = r["alarm"]
        flips.append(it)

    # ---- progress against the goals
    phr = [s["target"] for s in seeds]
    n_id = sum(s["split"] == "test_id" for s in seeds)
    n_em = len(seeds) - n_id
    hing = 100 * sum(s["lang"] == "hinglish" for s in seeds) / max(len(seeds), 1)
    filler = 100 * sum(any(re.search(rf"\b{re.escape(w)}\b", p.lower()) for w in test_words) for p in phr) / max(len(phr), 1)
    have = {"templates (test_id)": n_id, "templates (emergency)": n_em, "contrast pairs": len(pairs),
            "flip pairs": len(flips), "hinglish share %": round(hing), "phonetic rows": sum("phonetic_aliases" in s for s in seeds),
            "test-only filler %": round(filler)}
    print("progress")
    for k, goal in GOALS.items():
        v = have[k]
        bar = "#" * min(20, round(20 * v / goal)) if goal else ""
        print(f"  {k:24} {v:4} / {goal:<4} {bar}")
    print("  templates by domain:", dict(Counter(s["domain"] for s in seeds)))
    with_twin = sum(bool(twins(p, s["lang"])) for p, s in zip(phr, seeds))
    print(f"  replies with a meaning-flip twin: {with_twin} / {len(phr)}  (the risky kind; about a third is good)")
    print(f"  test-only filler words you can use: {', '.join(sorted(test_words))}")

    if errors:
        print(f"\n{len(errors)} problem(s):")
        for e in errors:
            print("  -", e)
        print("\nNothing written. Fix these and run again.")
        sys.exit(1)
    if args.check:
        print("\nAll rows OK (check only, nothing written).")
        return
    out = SEEDS / "test_seeds.json"
    if out.exists():
        shutil.copy(out, out.with_suffix(".json.bak"))
    doc = json.loads(out.read_text()) if out.exists() else {}
    doc = {"_doc": "TEST seeds. Never run through Adaptive Data. Generated from data/seeds/test_*.csv by scripts/seeds_from_sheet.py.",
           "_rules": doc.get("_rules", []), "seeds": seeds, "contrast_pairs": pairs}
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    (SEEDS / "test_flip_seed.json").write_text(json.dumps(
        {"_doc": "Test context-flip pairs (same format as context_flip_seed.json).", "items": flips},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)} ({len(seeds)} templates, {len(pairs)} pairs) "
          f"and data/seeds/test_flip_seed.json ({len(flips)} flip pairs)")


if __name__ == "__main__":
    main()
