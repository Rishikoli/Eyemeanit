"""Seed templates: slot filling and filler splits.

A seed target may contain slots like "my {body_part} hurts". Fillers for each slot are
split into "train" and "test_only". Train seeds may only use train fillers; test sets
use test_only fillers, so the model can't memorise a fixed set of nouns.
"""
from __future__ import annotations

import itertools
import re

SLOT = re.compile(r"\{(\w+)\}")


def slots_in(text: str) -> list[str]:
    return SLOT.findall(text)


def expand(target: str, fillers: dict, split: str = "train") -> list[str]:
    """All phrases from one template, using the fillers allowed in `split`.

    split="train": train fillers only. split="test": train + test_only fillers.
    """
    names = slots_in(target)
    if not names:
        return [target]
    choices = []
    for n in names:
        if n not in fillers:
            raise KeyError(f"unknown slot {{{n}}} in {target!r}")
        f = fillers[n]
        choices.append(f["train"] if split == "train" else f["train"] + f.get("test_only", []))
    out = []
    for combo in itertools.product(*choices):
        s = target
        for n, v in zip(names, combo):
            s = s.replace("{" + n + "}", v, 1)
        out.append(s)
    return out


def test_only_words(fillers: dict) -> set[str]:
    return {w.lower() for f in fillers.values() for w in f.get("test_only", [])}
