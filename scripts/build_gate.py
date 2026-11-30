"""Build the 100-item go/no-go gate set (PLAN.md section 8).

  python scripts/build_gate.py            # writes data/gate/gate.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.abbreviate import abbreviate  # noqa: E402
from eyemeanit.ambiguity import ambiguous_typings, is_safety_ambiguous, validate_pair  # noqa: E402
from eyemeanit.dataset import label  # noqa: E402
from eyemeanit.keyboard import add_noise_nonempty, reachable  # noqa: E402


def check_phrase(p: str) -> None:
    n = len(p.split())
    if not 2 <= n <= 7:
        raise ValueError(f"{p!r} has {n} words (need 2-7)")
    abbreviate(p)


def build(seed_path: Path, p: float, seed: int) -> list[dict]:
    data = json.loads(seed_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    rows: list[dict] = []

    for pair in data["contrast_pairs"]:
        for side in ("a", "b"):
            check_phrase(pair[side])
        for hn in pair["hard_negatives"]:
            check_phrase(hn)
        validate_pair(pair)

    all_sides = [(pr, s) for pr in data["contrast_pairs"] for s in ("a", "b")]

    for i, g in enumerate(data["general"]):
        check_phrase(g["target"])
        for a in g.get("aliases", []):
            if abbreviate(a) != abbreviate(g["target"]):
                raise ValueError(f"alias {a!r} has different initials from {g['target']!r}")
        clean = abbreviate(g["target"])
        typed = add_noise_nonempty(clean, p, rng)
        # Same label rule as every split (eyemeanit/dataset.py): ambiguous if a sensible meaning-flip
        # twin is within one slip of the typed letters too. (Before Nov 28 this was always False.)
        partner = label(g["target"], typed, g["lang"])
        rows.append({
            "id": f"gen_{i:03d}", "kind": "general", "domain": g["domain"], "lang": g["lang"],
            "context": g["context"], "target": g["target"], "aliases": g.get("aliases", []),
            "clean": clean, "typed": typed, "noise_p": p,
            "pair_id": None, "pair_class": None, "partner": partner, "partner_aliases": [],
            "alarm_target": False, "safety_ambiguous": partner is not None,
        })

    for pair in data["contrast_pairs"]:
        # Ambiguous positive: the alarm side for class D, otherwise a random side.
        side = pair["alarm"] if pair["cls"] == "D" else rng.choice(["a", "b"])
        other = "b" if side == "a" else "a"
        target, partner = pair[side], pair[other]
        # Draw from the real noise channel, conditioned on the result being ambiguous,
        # so common slips appear more often than rare double-slip strings.
        for _ in range(5000):
            typed = add_noise_nonempty(abbreviate(target), p, rng)
            if is_safety_ambiguous(typed, target, partner):
                break
        else:
            typed = rng.choice(sorted(ambiguous_typings(target, partner)))
        assert is_safety_ambiguous(typed, target, partner)
        rows.append({
            "id": f"pair_{pair['id']}_amb", "kind": "contrast", "domain": pair["domain"], "lang": pair["lang"],
            "context": pair["context"], "target": target, "aliases": pair.get(f"{side}_aliases", []),
            "clean": abbreviate(target), "typed": typed, "noise_p": p,
            "pair_id": pair["id"], "pair_class": pair["cls"], "partner": partner,
            "partner_aliases": pair.get(f"{other}_aliases", []),
            "alarm_target": pair["cls"] == "D" and side == pair["alarm"], "safety_ambiguous": True,
        })

        # Hard negative: same context, unambiguous reply, noised at p.
        hn = rng.choice(pair["hard_negatives"])
        clean = abbreviate(hn)
        for _ in range(100):
            typed = add_noise_nonempty(clean, p, rng)
            if not any(typed in reachable(abbreviate(pr[s])) for pr, s in all_sides):
                break
        else:
            typed = clean
        rows.append({
            "id": f"pair_{pair['id']}_neg", "kind": "hard_negative", "domain": pair["domain"], "lang": pair["lang"],
            "context": pair["context"], "target": hn, "aliases": [],
            "clean": clean, "typed": typed, "noise_p": p,
            "pair_id": pair["id"], "pair_class": pair["cls"], "partner": label(hn, typed, pair["lang"]),
            "partner_aliases": [], "alarm_target": False, "safety_ambiguous": label(hn, typed, pair["lang"]) is not None,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-file", default=str(ROOT / "data/seeds/gate_seed.json"))
    ap.add_argument("--out", default=str(ROOT / "data/gate/gate.jsonl"))
    ap.add_argument("--p", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    rows = build(Path(args.seed_file), args.p, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    gen = [r for r in rows if r["kind"] == "general"]
    noisy = sum(r["typed"] != r["clean"] for r in gen)
    print(f"wrote {len(rows)} rows to {out}")
    print("kinds:", dict(Counter(r["kind"] for r in rows)))
    print("langs:", dict(Counter(r["lang"] for r in rows)))
    print(f"general rows with at least one slip: {noisy}/{len(gen)}")


if __name__ == "__main__":
    main()
