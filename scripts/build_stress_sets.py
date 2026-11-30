"""Write the U1/U2 stress versions of the gate and the context-flip set to data/stress/ (deterministic).

  python scripts/build_stress_sets.py
The test splits get theirs from build_dataset.py (test_id_worst / _noctx / _wrongctx).
See eyemeanit/stress.py for the rules.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.grade import load_jsonl  # noqa: E402
from eyemeanit.stress import stress_sets  # noqa: E402

SOURCES = {"gate": ROOT / "data/gate/gate.jsonl", "flip": ROOT / "data/gate/context_flip.jsonl"}
OUT = ROOT / "data/stress"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, path in SOURCES.items():
        for kind, rows in stress_sets(load_jsonl(str(path))).items():
            out = OUT / f"{name}_{kind}.jsonl"
            out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            extra = f"  danger levels {dict(sorted(Counter(r['danger_level'] for r in rows).items()))}" \
                if kind == "worst" else ""
            print(f"wrote {len(rows):4d} rows to {out.relative_to(ROOT)}{extra}")


if __name__ == "__main__":
    main()
