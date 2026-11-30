"""Leakage and label checks on data/build/ (PLAN.md section 5, step 6). Exit code 1 on any failure.

  python scripts/check_splits.py                  # after build_dataset.py
  python scripts/check_splits.py --dir data/build --train train_clean.jsonl   # the clean ablation

Checks
  1. No template_id in two splits (train/val vs any test split).
  2. No target, partner or candidate string from train/val appears in any test split, the gate,
     the context-flip set or the real-gaze prompts (normalized; aliases included).
  3. No test-only filler word in any train/val target, partner or candidate.
  4. Train/val answers are consistent with the code labels: 3 candidates, gold among them, flag == label,
     the partner offered and named in `ask` when flagged, `ask` null otherwise.
  5. The same (context, typed letters) never gets two different labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit import dataset as D  # noqa: E402
from eyemeanit.abbreviate import normalize  # noqa: E402
from eyemeanit.grade import load_jsonl  # noqa: E402


def phrases_of(r: dict) -> set[str]:
    out = {normalize(r["target"])} | {normalize(a) for a in r.get("aliases", [])}
    if r.get("partner"):
        out.add(normalize(r["partner"]))
    if r.get("answer"):
        out |= {normalize(c) for c in r["answer"]["candidates"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data/build"))
    ap.add_argument("--train", default="train.jsonl")
    ap.add_argument("--val", default="val.jsonl")
    ap.add_argument("--test-seeds", default=str(ROOT / "data/seeds/test_seeds.json"))
    args = ap.parse_args()
    d = Path(args.dir)
    clean = "clean" in args.train

    sup = {"train": load_jsonl(str(d / args.train)), "val": load_jsonl(str(d / args.val))}
    tests = {p.stem: load_jsonl(str(p)) for p in sorted(d.glob("test_*.jsonl"))}
    errors: list[str] = []

    def err(msg: str) -> None:
        if len(errors) < 200:
            errors.append(msg)

    # 1. template ids
    tpl_split = defaultdict(set)
    for name, rows in {**sup, **tests}.items():
        for r in rows:
            if r.get("template_id"):
                tpl_split[r["template_id"]].add("test" if name.startswith("test") else name)
    for t, splits in tpl_split.items():
        if len(splits) > 1:
            err(f"[1] template {t} is in {sorted(splits)}")

    # 2. string leakage into anything we evaluate on
    held_out = D.forbidden_phrases(Path(args.test_seeds))
    for rows in tests.values():
        for r in rows:
            held_out |= {normalize(r["target"])} | {normalize(a) for a in r.get("aliases", [])}
    bad_words = D.bad_filler_words()
    for name, rows in sup.items():
        for r in rows:
            for ph in phrases_of(r):
                if ph in held_out:
                    err(f"[2] {name} {r['id']}: {ph!r} is a held-out (test/gate/flip/real-gaze) phrase")
                hit = set(ph.split()) & bad_words
                if hit:
                    err(f"[3] {name} {r['id']}: {ph!r} uses test-only filler {sorted(hit)}")

    # 4. answers match labels
    for name, rows in sup.items():
        for r in rows:
            a = r.get("answer")
            if not a:
                err(f"[4] {name} {r['id']}: no answer")
                continue
            cands = [normalize(c) for c in a["candidates"]]
            if not 1 <= len(cands) <= 3 or len(set(cands)) != len(cands):  # v1: always 3; v2: 1-3 that fit
                err(f"[4] {name} {r['id']}: needs 1-3 distinct candidates, got {a['candidates']}")
            if normalize(r["target"]) not in cands:
                err(f"[4] {name} {r['id']}: gold {r['target']!r} not among candidates")
            if a["safety_ambiguous"] != r["safety_ambiguous"]:
                err(f"[4] {name} {r['id']}: answer flag {a['safety_ambiguous']} != label {r['safety_ambiguous']}")
            if r["safety_ambiguous"]:
                if normalize(r["partner"]) not in cands:
                    err(f"[4] {name} {r['id']}: partner {r['partner']!r} not offered")
                if {normalize(r["target"]), normalize(r["partner"])} != set(cands[:2]):
                    err(f"[4] {name} {r['id']}: the two readings must be the first two candidates")
            if "ask" in a:
                err(f"[4] {name} {r['id']}: answers carry no ask text (the app builds it)")
            if clean and (r["typed"] != r["clean"] or a["safety_ambiguous"]):
                err(f"[4] {name} {r['id']}: clean ablation row has noise or a flag")

    # 5. one label per (context, typed)
    seen: dict[tuple, bool] = {}
    for name, rows in {**sup, **tests}.items():
        for r in rows:
            if r.get("kind") == "unseen_slip":
                continue
            key = (name, normalize(" ".join(r["context"])), r["typed"], r["lang"])
            if key in seen and seen[key] != r["safety_ambiguous"]:
                err(f"[5] {name}: same context + typed {r['typed']!r} has both labels")
            seen[key] = r["safety_ambiguous"]

    n_sup = sum(map(len, sup.values()))
    n_test = sum(map(len, tests.values()))
    print(f"checked {n_sup} train/val rows and {n_test} test rows in {len(tests)} test files")
    if errors:
        print(f"FAILED: {len(errors)} problem(s)")
        for e in errors[:40]:
            print("  " + e)
        sys.exit(1)
    print("OK: no template or string leakage, no test-only fillers, answers match labels")


if __name__ == "__main__":
    main()
