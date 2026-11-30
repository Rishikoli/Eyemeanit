"""QWERTY geometry, the gaze-slip noise channel, and one-slip neighbourhoods.

A "slip" is exactly one of:
  (a) a character replaced by a physically adjacent QWERTY key,
  (b) a character dropped,
  (c) a character typed twice.

Adjacency uses the standard staggered layout: row 2 is offset 0.25 key from
row 1, and row 3 is offset 0.75 key. Two keys are adjacent when they sit next
to each other in the same row, or when they share an edge across neighbouring
rows (horizontal offset under 1 key).
"""
from __future__ import annotations

import random

ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
ROW_OFFSETS = (0.0, 0.25, 0.75)

# How a corrupted character is corrupted (must sum to 1).
P_SUBSTITUTE, P_DROP, P_DOUBLE = 0.7, 0.2, 0.1

COORDS: dict[str, tuple[float, int]] = {
    key: (col + ROW_OFFSETS[row], row)
    for row, keys in enumerate(ROWS)
    for col, key in enumerate(keys)
}


def _build_neighbours() -> dict[str, dict[str, float]]:
    """Map each key to its adjacent keys and a substitution weight.

    Same-row neighbours get weight 1.0. Diagonal neighbours get weight equal to
    the length of the shared edge (1 - horizontal offset).
    """
    out: dict[str, dict[str, float]] = {}
    for k, (x, r) in COORDS.items():
        near: dict[str, float] = {}
        for k2, (x2, r2) in COORDS.items():
            if k2 == k:
                continue
            dx = abs(x - x2)
            if r == r2 and abs(dx - 1.0) < 1e-9:
                near[k2] = 1.0
            elif abs(r - r2) == 1 and dx < 1.0:
                near[k2] = 1.0 - dx
        out[k] = near
    return out


NEIGHBOURS = _build_neighbours()


def is_adjacent(a: str, b: str) -> bool:
    return b in NEIGHBOURS.get(a, {})


def neighbors1(s: str) -> set[str]:
    """Every non-empty string exactly one slip away from the intended string s."""
    out: set[str] = set()
    for i, ch in enumerate(s):
        for n in NEIGHBOURS.get(ch, {}):
            out.add(s[:i] + n + s[i + 1:])
        out.add(s[:i] + s[i + 1:])          # drop
        out.add(s[:i] + ch + s[i:])         # double
    out.discard(s)
    out.discard("")
    return out


def reachable(intended: str) -> set[str]:
    """Strings a user could produce with at most one slip."""
    return {intended} | neighbors1(intended)


def within_one_slip(intended: str, typed: str) -> bool:
    return typed == intended or typed in neighbors1(intended)


INF = float("inf")


def slip_distance(intended: str, typed: str) -> float:
    """Minimum number of slips turning `intended` into `typed` (INF if impossible).

    Allowed edits, each costing 1: adjacent-key substitution, drop, doubling the
    character just typed. Non-adjacent substitutions are impossible under the channel.
    """
    n, m = len(intended), len(typed)
    d = [[INF] * (m + 1) for _ in range(n + 1)]
    d[0][0] = 0
    for i in range(1, n + 1):
        d[i][0] = i
    for i in range(1, n + 1):
        a = intended[i - 1]
        for j in range(1, m + 1):
            b = typed[j - 1]
            sub = 0 if a == b else (1 if is_adjacent(a, b) else INF)
            best = min(d[i - 1][j - 1] + sub, d[i - 1][j] + 1)
            if b == a:                       # extra copy of the char just consumed
                best = min(best, d[i][j - 1] + 1)
            d[i][j] = best
    return d[n][m]


def add_noise(s: str, p: float, rng: random.Random) -> str:
    """Corrupt each character independently with probability p."""
    out: list[str] = []
    for ch in s:
        if rng.random() >= p:
            out.append(ch)
            continue
        r = rng.random()
        if r < P_SUBSTITUTE and NEIGHBOURS.get(ch):
            keys, weights = zip(*sorted(NEIGHBOURS[ch].items()))
            out.append(rng.choices(keys, weights)[0])
        elif r < P_SUBSTITUTE + P_DROP:
            continue
        else:
            out.append(ch + ch)
    return "".join(out)


def add_noise_nonempty(s: str, p: float, rng: random.Random, tries: int = 50) -> str:
    for _ in range(tries):
        out = add_noise(s, p, rng)
        if out:
            return out
    return s


# ---------- slips the training noise never makes (test-unseen-slips, PLAN.md section 6, "Unseen slip types") ----------

def two_away(ch: str) -> list[str]:
    """Keys near `ch` but not adjacent to it: same row 2 keys over, or a neighbouring row 1-2 keys over."""
    if ch not in COORDS:
        return []
    x, r = COORDS[ch]
    out = []
    for k, (x2, r2) in COORDS.items():
        if k == ch or is_adjacent(ch, k):
            continue
        dx, dr = abs(x - x2), abs(r - r2)
        if (dr == 0 and abs(dx - 2.0) < 1e-9) or (dr == 1 and 1.0 <= dx <= 1.75):
            out.append(k)
    return sorted(out)


def add_unseen_slip(s: str, rng: random.Random, tries: int = 50) -> str | None:
    """Exactly one slip of a type the noise channel never produces, or None if impossible.

    Types: swap two neighbouring letters (mwp -> wmp), or hit a key two away (not adjacent).
    The result is always MORE than one ordinary slip from `s`.
    """
    for _ in range(tries):
        if len(s) >= 2 and rng.random() < 0.5:
            i = rng.randrange(len(s) - 1)
            if s[i] == s[i + 1]:
                continue
            out = s[:i] + s[i + 1] + s[i] + s[i + 2:]
        else:
            i = rng.randrange(len(s))
            far = two_away(s[i])
            if not far:
                continue
            out = s[:i] + rng.choice(far) + s[i + 1:]
        if out != s and not within_one_slip(s, out):
            return out
    return None


def scan_slip(ch: str, rng: random.Random) -> str:
    """One switch-scanning slip on a letter, for row-column scanning over ROWS (one switch).

    50% one step late: the next key in the same row (the scan wraps at the row end);
    20% wrong row: the key at the same position one row up or down;
    15% switch bounce: the key twice; 15% missed press: the key dropped.
    """
    r = next(i for i, row in enumerate(ROWS) if ch in row)
    i = ROWS[r].index(ch)
    u = rng.random()
    if u < 0.5:
        return ROWS[r][(i + 1) % len(ROWS[r])]
    if u < 0.7:
        r2 = rng.choice([x for x in (r - 1, r + 1) if 0 <= x < len(ROWS)])
        return ROWS[r2][min(i, len(ROWS[r2]) - 1)]
    if u < 0.85:
        return ch + ch
    return ""


def add_scan_noise(s: str, p: float, rng: random.Random) -> str:
    """Each letter gets a scanning slip with probability p (at least one slip; never empty)."""
    for _ in range(100):
        out = "".join(scan_slip(c, rng) if c in "".join(ROWS) and rng.random() < p else c for c in s)
        if out and out != s:
            return out
    return s


def one_slip_typos(letters: str) -> list[tuple[str, str]]:
    """Every way one slip can go, with its kind, in a stable order (substitutions, drops, doubles)."""
    out, seen = [], set()
    for i, ch in enumerate(letters):
        for nb in sorted(NEIGHBOURS.get(ch, {})):
            out.append(("swap", letters[:i] + nb + letters[i + 1:]))
    for i in range(len(letters)):
        out.append(("drop", letters[:i] + letters[i + 1:]))
    for i, ch in enumerate(letters):
        out.append(("double", letters[:i + 1] + ch + letters[i + 1:]))
    res = []
    for kind, t in out:
        if t and t not in seen and t != letters:
            seen.add(t)
            res.append((kind, t))
    return res
