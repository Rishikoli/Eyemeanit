"""Real-gaze volunteer data (PLAN.md section 6, U5 / figure 13).

  python scripts/real_gaze.py stats            # rows, slip rate and slip types per volunteer and dwell time
  python scripts/real_gaze.py withdraw P03     # delete every row of one volunteer (keeps a .bak copy)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.grade import load_jsonl  # noqa: E402

SESSIONS = ROOT / "data/real_gaze/sessions.jsonl"


def stats(rows: list[dict]) -> None:
    gaze = [r for r in rows if r.get("input_mode") == "gaze"]
    print(f"{len(rows)} rows saved, {len(gaze)} typed by eye gaze (only these count as the real-gaze test set)")
    groups = defaultdict(list)
    for r in gaze:
        groups[(r.get("participant", "?"), r.get("dwell_ms"))].append(r)
    print(f"{'volunteer':10} {'dwell ms':>8} {'rows':>5} {'with slip':>10} {'letters':>8} {'slip/letter':>12} {'calib px':>9}")
    for (who, dwell), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        slipped = sum(1 for r in rs if r.get("slips") not in (0, None))
        letters = sum(len(r["clean"]) for r in rs)
        slips = sum(r["slips"] for r in rs if r.get("slips") is not None)
        far = sum(1 for r in rs if r.get("slips") is None)
        cal = [r["calib_error_px"] for r in rs if isinstance(r.get("calib_error_px"), (int, float))]
        print(f"{who:10} {dwell!s:>8} {len(rs):5d} {slipped:6d} ({100 * slipped / len(rs):3.0f}%) {letters:8d} "
              f"{slips / max(letters, 1):12.3f} {sum(cal) / len(cal) if cal else float('nan'):9.0f}"
              + (f"   {far} far off (>1 slip)" if far else ""))


def withdraw(code: str) -> None:
    code = code.strip().upper()
    rows = load_jsonl(str(SESSIONS)) if SESSIONS.exists() else []
    keep = [r for r in rows if r.get("participant") != code]
    if len(keep) == len(rows):
        print(f"no rows for {code}")
        return
    shutil.copy(SESSIONS, SESSIONS.with_suffix(".jsonl.bak"))
    SESSIONS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    print(f"deleted {len(rows) - len(keep)} rows of {code} (backup: {SESSIONS.with_suffix('.jsonl.bak').name}; "
          "delete the backup too once you are sure)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    w = sub.add_parser("withdraw")
    w.add_argument("code")
    a = ap.parse_args()
    if a.cmd == "stats":
        stats(load_jsonl(str(SESSIONS)) if SESSIONS.exists() else [])
    else:
        withdraw(a.code)


if __name__ == "__main__":
    main()
