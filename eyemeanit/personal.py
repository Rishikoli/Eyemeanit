"""Personal phrases: the user's own frequent messages (names, pets, foods), ranked first when they fit.

AAC users repeat themselves a lot, so a short personal list can beat any model on everyday messages.
Two rules keep it safe:
  - a personal phrase is offered only if its initials are within one slip of the typed letters;
  - if that phrase has an opposite-meaning twin that also fits the letters ("no sugar" / "more sugar"),
    the answer is flagged and the app asks, exactly as for a model answer.
The model's own flagged question is never overridden: personal phrases then come after the two options.
"""
from __future__ import annotations

import re

from .abbreviate import abbreviate, normalize
from .ambiguity import is_safety_ambiguous
from .dataset import dangerous_partners
from .keyboard import slip_distance
from .prompt import ask_from

MAX_PHRASES = 300
MAX_SHOWN = 4
_OK = re.compile(r"^[a-z0-9' ]+$")


def clean_phrases(items) -> list[dict]:
    """Validate a user-supplied list: 1-7 words, plain letters, no duplicates, at most MAX_PHRASES."""
    out, seen = [], set()
    for it in items if isinstance(items, list) else []:
        text = it.get("text") if isinstance(it, dict) else it
        lang = it.get("lang", "en") if isinstance(it, dict) else "en"
        n = normalize(str(text or ""))
        if not n or not _OK.match(n) or not 1 <= len(n.split()) <= 7 or n in seen:
            continue
        seen.add(n)
        out.append({"text": n, "lang": "hinglish" if lang == "hinglish" else "en"})
        if len(out) >= MAX_PHRASES:
            break
    return out


def matches(typed: str, phrases: list[dict], max_slips: int = 1) -> list[dict]:
    """Personal phrases whose initials fit the typed letters, closest first."""
    hits = []
    for p in phrases:
        try:
            d = slip_distance(abbreviate(p["text"]), typed)
        except ValueError:
            continue
        if d <= max_slips:
            hits.append((d, p))
    hits.sort(key=lambda x: x[0])
    return [p for _, p in hits]


def merge(pred: dict | None, typed: str, phrases: list[dict]) -> dict | None:
    """Combine a model answer with the user's personal phrases. Adds "personal": [phrases from the list]."""
    hits = matches(typed, phrases)
    if not hits:
        return pred
    mine = [h["text"] for h in hits]
    base = list(pred["candidates"]) if pred else []
    if pred and pred.get("safety_ambiguous") and len(base) >= 2:
        cands = list(dict.fromkeys(base[:2] + mine + base[2:]))[:MAX_SHOWN]
        return {**pred, "candidates": cands, "personal": [c for c in cands if c in mine]}
    top = hits[0]
    for twin in dangerous_partners(top["text"], top["lang"]):
        if is_safety_ambiguous(typed, top["text"], twin):
            cands = list(dict.fromkeys([top["text"], twin] + mine[1:] + base))[:MAX_SHOWN]
            return {"candidates": cands, "safety_ambiguous": True, "ask": ask_from(cands, top["lang"]),
                    "personal": [c for c in cands if c in mine]}
    cands = list(dict.fromkeys(mine + base))[:MAX_SHOWN]
    return {"candidates": cands, "safety_ambiguous": False, "ask": None,
            "personal": [c for c in cands if c in mine]}
