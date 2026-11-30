"""Example pool for the prompting ladder (PLAN.md section 6, "Prompting ladder").

Builds labelled rows from TRAIN templates only (val templates and every held-out phrase excluded),
with the same code labels as the training data. The n-shot and retrieval prompts draw examples from
this pool, so a prompt never shows a gate, context-flip, test or real-gaze phrase.

  python scripts/build_prompt_pool.py        # writes data/prompt_pool/pool.jsonl (deterministic)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit import dataset as D  # noqa: E402

OUT = ROOT / "data/prompt_pool/pool.jsonl"


def main() -> None:
    forbidden = D.forbidden_phrases(ROOT / "data/seeds/test_seeds.json")
    train_ph, _ = D.train_val_phrases()
    train_ph = [ph for ph in train_ph if D.normalize(ph.target) not in forbidden]
    rows = D.build_supervised("pool", train_ph, forbidden, 800, 0.35, "prompt-pool-v1", train_ph)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("id", "context", "typed", "lang", "target", "answer",
                                                  "safety_ambiguous")}, ensure_ascii=False) + "\n")
    amb = sum(r["safety_ambiguous"] for r in rows)
    print(f"wrote {len(rows)} pool rows ({amb} ambiguous) to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
