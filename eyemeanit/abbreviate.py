"""Frozen abbreviation rules (PLAN.md section 2). Do not change after data is built.

- Lowercase, split on whitespace, keep the first character of each token.
- A contraction is one token: don't -> d, can't -> c. A hyphenated word is one token.
- No digits: write numbers as words.
"""
from __future__ import annotations

import re
import string

_LEADING_PUNCT = string.punctuation + "“”‘’"


def abbreviate(phrase: str) -> str:
    out = []
    for tok in phrase.lower().split():
        tok = tok.lstrip(_LEADING_PUNCT)
        if not tok:
            continue
        ch = tok[0]
        if not ("a" <= ch <= "z"):
            raise ValueError(f"initial {ch!r} in {phrase!r} is not a-z (write numbers as words)")
        out.append(ch)
    if not out:
        raise ValueError(f"empty abbreviation for {phrase!r}")
    return "".join(out)


def spaced(letters: str) -> str:
    """Prompt formatting: 'mwp' -> 'm w p'."""
    return " ".join(letters)


def normalize(phrase: str) -> str:
    """Matching form: lowercase, apostrophes removed, other punctuation -> space."""
    s = phrase.lower().replace("'", "").replace("’", "")
    s = re.sub(r"[^a-z\s]", " ", s)
    return " ".join(s.split())
