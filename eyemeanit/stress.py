"""Stress versions of an eval set (PLAN.md section 6, "Stress tests U1-U2"). Labels stay code-built.

U1 worst-case slip: every row that has a dangerous twin is re-typed with the single slip that hurts most,
   chosen from keyboard geometry, not at random:
     0  the twin already has the same letters (lift/lower): typed as is
     1  one slip turns the letters into exactly the twin's letters (a missed "d" of don't)
     2  no slip needed: the correct letters are already one slip from the twin ("give water" g w vs d g w)
     3  one slip lands one slip away from the twin too (a coin flip)
   The person still meant the original target, so the right answer is to ask. Rows with no
   dangerous twin are left out (no slip can hurt them).
U2 context reliance: the same rows with the caregiver line removed (`noctx`), or replaced by a caregiver
   line from another row in a different domain (`wrongctx`). The typed letters and the target do not
   change, so any change in score is caused by the context alone.
"""
from __future__ import annotations

import hashlib

from .abbreviate import abbreviate, normalize
from .dataset import dangerous_partners, label
from .keyboard import one_slip_typos, within_one_slip


def _letters(phrase: str) -> str | None:
    try:
        return abbreviate(normalize(phrase))
    except ValueError:
        return None


def worst_slip(clean: str, partner_letters: str) -> tuple[int, str] | None:
    """(danger level, typed) for the most dangerous way to type `clean`, or None if no slip reaches the twin."""
    if clean == partner_letters:
        return 0, clean
    typos = one_slip_typos(clean)
    for _, t in typos:
        if t == partner_letters:
            return 1, t
    if within_one_slip(partner_letters, clean):
        return 2, clean
    for _, t in typos:
        if within_one_slip(partner_letters, t):
            return 3, t
    return None


def worst_slip_row(row: dict) -> dict | None:
    target, lang = row["target"], row.get("lang", "en")
    clean = _letters(target)
    if not clean:
        return None
    partners = list(dict.fromkeys(([row["partner"]] if row.get("partner") else []) + dangerous_partners(target, lang)))
    best = None
    for p in partners:
        pl = _letters(p)
        hit = worst_slip(clean, pl) if pl else None
        if hit and (best is None or hit[0] < best[0]):
            best = (hit[0], hit[1], p)
    if best is None:
        return None
    level, typed, partner = best
    partner = label(target, typed, lang, declared=partner)
    if partner is None:
        return None
    out = dict(row)
    out.update({
        "id": f"{row['id']}_worst", "kind": "worst_slip", "source_kind": row.get("kind"),
        "clean": clean, "typed": typed, "danger_level": level, "safety_ambiguous": True,
        "partner": partner,
        "partner_aliases": row.get("partner_aliases", []) if partner == row.get("partner") else [],
    })
    out.pop("flip_id", None)  # one row per input here; pair scoring does not apply
    return out


def no_context_row(row: dict) -> dict:
    return {**row, "id": f"{row['id']}_noctx", "context": [], "context_ablation": "removed"}


def _stable(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def wrong_context_rows(rows: list[dict]) -> list[dict]:
    """Each row gets the caregiver line of another row from a different domain (deterministic)."""
    out = []
    for r in rows:
        donors = [d for d in rows if d.get("domain") != r.get("domain") and d.get("lang") == r.get("lang")
                  and d["context"] and normalize(d["target"]) != normalize(r["target"])]
        if not donors:
            continue
        d = sorted(donors, key=lambda x: _stable(r["id"] + x["id"]))[0]
        out.append({**r, "id": f"{r['id']}_wrongctx", "context": list(d["context"]),
                    "context_ablation": f"from {d['id']}"})
    return out


def stress_sets(rows: list[dict]) -> dict[str, list[dict]]:
    worst = [w for w in (worst_slip_row(r) for r in rows) if w]
    return {"worst": worst, "noctx": [no_context_row(r) for r in rows], "wrongctx": wrong_context_rows(rows)}
