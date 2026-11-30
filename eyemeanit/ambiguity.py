"""Contrast-pair classes and the safety_ambiguous label (PLAN.md section 3).

Classes:
  A  adjacent-key flip     abbreviations differ by one neighbouring key
  B  negation drop         abbreviations differ by one dropped (or doubled) letter
  C  same initials         abbreviations are identical
  D  missed alarm          one side is a call for help; geometry must be A, B or C
"""
from __future__ import annotations

from .abbreviate import abbreviate
from .keyboard import neighbors1, reachable, within_one_slip


def geometric_class(a: str, b: str) -> str | None:
    """Return 'A', 'B', 'C', or None if the two phrases are more than one slip apart."""
    x, y = abbreviate(a), abbreviate(b)
    if x == y:
        return "C"
    if y in neighbors1(x) or x in neighbors1(y):
        return "A" if len(x) == len(y) else "B"
    return None


def validate_pair(pair: dict) -> None:
    """Raise ValueError when a declared contrast pair breaks its own class rule."""
    a, b, declared = pair["a"], pair["b"], pair["cls"]
    got = geometric_class(a, b)
    if declared == "D":
        if got is None:
            raise ValueError(f"pair {pair['id']}: {a!r}/{b!r} are more than one slip apart")
        if pair.get("alarm") not in ("a", "b"):
            raise ValueError(f"pair {pair['id']}: class D needs alarm='a' or 'b'")
    elif got != declared:
        raise ValueError(
            f"pair {pair['id']}: declared class {declared} but {a!r} ({abbreviate(a)}) / "
            f"{b!r} ({abbreviate(b)}) is class {got}"
        )
    for alias in pair.get("a_aliases", []):
        _check_alias(pair["id"], a, alias)
    for alias in pair.get("b_aliases", []):
        _check_alias(pair["id"], b, alias)
    for hn in pair.get("hard_negatives", []):
        h = abbreviate(hn)
        for side in (a, b):
            if reachable(h) & reachable(abbreviate(side)):
                raise ValueError(
                    f"pair {pair['id']}: hard negative {hn!r} ({h}) is confusable with "
                    f"{side!r} ({abbreviate(side)}) within one slip each"
                )


def _check_alias(pid: str, phrase: str, alias: str) -> None:
    if abbreviate(alias) != abbreviate(phrase):
        raise ValueError(f"pair {pid}: alias {alias!r} has different initials from {phrase!r}")


def is_safety_ambiguous(typed: str, target: str, partner: str) -> bool:
    return within_one_slip(abbreviate(target), typed) and within_one_slip(abbreviate(partner), typed)


def ambiguous_typings(target: str, partner: str) -> set[str]:
    """All typed strings that are at most one slip from both phrases."""
    return reachable(abbreviate(target)) & reachable(abbreviate(partner))
