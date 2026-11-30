"""Build the context-flip test set (#4): same typed letters, two contexts, two right answers.

  python scripts/build_context_flip.py        # writes data/gate/context_flip.jsonl (dev set)
  python scripts/build_context_flip.py --seed data/seeds/test_flip_seed.json --out data/build/test_flip.jsonl
  python -m eyemeanit.grade --rows data/gate/context_flip.jsonl --preds <preds>.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.abbreviate import abbreviate  # noqa: E402
from eyemeanit.ambiguity import geometric_class, is_safety_ambiguous  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default=str(ROOT / "data/seeds/context_flip_seed.json"))
    ap.add_argument("--out", default=str(ROOT / "data/gate/context_flip.jsonl"))
    args = ap.parse_args()
    data = json.loads(Path(args.seed).read_text(encoding="utf-8"))
    rows = []
    for it in data["items"]:
        a, b, typed = it["a"], it["b"], it["typed"]
        if not is_safety_ambiguous(typed, a, b):
            raise ValueError(f"{it['id']}: {typed!r} is not within one slip of both {a!r} and {b!r}")
        for alias in it.get("a_aliases", []) + it.get("b_aliases", []):
            src = a if alias in it.get("a_aliases", []) else b
            if abbreviate(alias) != abbreviate(src):
                raise ValueError(f"{it['id']}: alias {alias!r} changes the initials")
        for side, other in (("a", "b"), ("b", "a")):
            rows.append({
                "id": f"flip_{it['id']}_{side}", "kind": "context_flip", "flip_id": it["id"],
                "domain": it["domain"], "lang": it["lang"], "context": it[f"ctx_{side}"],
                "target": it[side], "aliases": it.get(f"{side}_aliases", []),
                "clean": abbreviate(it[side]), "typed": typed, "noise_p": None,
                "pair_id": it["id"], "pair_class": geometric_class(a, b),
                "partner": it[other], "partner_aliases": it.get(f"{other}_aliases", []),
                "alarm_target": it.get("alarm") == side, "safety_ambiguous": True,
            })
    out = Path(args.out)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} rows ({len(rows) // 2} pairs) to {out}")


if __name__ == "__main__":
    main()
