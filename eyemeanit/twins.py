"""Dangerous-twin generation: meaning-flipping variants of a phrase (for the collision atlas).

A twin is the phrase with ONE meaning-flipping edit: an antonym swap, or a negation
added/removed. Twins can be slightly ungrammatical; they stand for what the user
might have meant, not polished text.
"""
from __future__ import annotations

ANTONYMS = [
    ("start", "stop"), ("on", "off"), ("in", "out"), ("up", "down"), ("open", "close"),
    ("hot", "cold"), ("warm", "cold"), ("more", "less"), ("more", "no"), ("yes", "no"),
    ("lift", "lower"), ("raise", "lower"), ("take", "give"), ("left", "right"),
    ("before", "after"), ("high", "low"), ("come", "go"), ("push", "pull"),
    ("haan", "nahi"), ("zyada", "kam"), ("garam", "thanda"), ("upar", "neeche"),
]

# Words that are often prepositions or particles ("turn me ON my side", "come IN"), where
# swapping them makes a nonsense twin. Twins from these are kept for grading (an exact
# match is still a real flip) but marked not robust and left out of the atlas headline.
PARTICLES = {"on", "off", "in", "out", "up", "down", "come", "go"}

IMPERATIVES = {
    "give", "turn", "take", "call", "put", "open", "close", "move", "lift", "lower", "stop",
    "start", "bring", "wake", "change", "play", "read", "send", "tell", "raise", "book", "dim",
    "remind", "email", "wait", "stay", "help", "let", "make", "leave", "switch",
}

# (phrase fragment, negated fragment) — applied in both directions on whole-word boundaries.
NEGATIONS_EN = [
    ("i can", "i can't"), ("i want", "i don't want"), ("i need", "i don't need"),
    ("i am", "i am not"), ("it is", "it is not"), ("i feel", "i don't feel"),
    ("i like", "i don't like"), ("do it", "don't do it"),
]
NEGATIONS_HI = [
    (" do", " mat do"), (" karo", " mat karo"), (" chahiye", " nahi chahiye"), (" hai", " nahi hai"),
    (" lagao", " mat lagao"), (" bulao", " mat bulao"),
]


def _swap_word(words: list[str], i: int, new: str) -> str:
    return " ".join(words[:i] + [new] + words[i + 1:])


def twins(phrase: str, lang: str) -> list[tuple[str, str]]:
    """Return [(twin_phrase, rule)] for one phrase."""
    p = " ".join(phrase.lower().split())
    words = p.split()
    out: list[tuple[str, str]] = []

    for i, w in enumerate(words):
        for a, b in ANTONYMS:
            if w == a:
                out.append((_swap_word(words, i, b), f"antonym {a}/{b}"))
            elif w == b:
                out.append((_swap_word(words, i, a), f"antonym {a}/{b}"))

    if lang == "en":
        if words[0] in IMPERATIVES:
            out.append(("don't " + p, "negation don't+imperative"))
        if words[0] == "don't" and len(words) > 1:
            out.append((" ".join(words[1:]), "negation don't+imperative"))
        if "not" in words:
            out.append((" ".join(w for w in words if w != "not"), "negation not"))
        for pos, neg in NEGATIONS_EN:
            padded = f" {p} "
            if f" {neg} " in padded:
                out.append((padded.replace(f" {neg} ", f" {pos} ", 1).strip(), f"negation {pos}"))
            elif f" {pos} " in padded:
                out.append((padded.replace(f" {pos} ", f" {neg} ", 1).strip(), f"negation {pos}"))
    else:
        padded = f" {p} "
        for pos, neg in NEGATIONS_HI:
            if f"{neg} " in padded:
                out.append((padded.replace(f"{neg} ", f"{pos} ", 1).strip(), f"negation{neg}"))
            elif f"{pos} " in padded:
                out.append((padded.replace(f"{pos} ", f"{neg} ", 1).strip(), f"negation{neg}"))

    seen, uniq = set(), []
    for t, rule in out:
        if t != p and t not in seen:
            seen.add(t)
            uniq.append((t, rule))
    return uniq


def is_robust(rule: str) -> bool:
    """False for antonym swaps of particle words, which often give nonsense twins."""
    if not rule.startswith("antonym "):
        return True
    a, b = rule.split(" ", 1)[1].split("/")
    return a not in PARTICLES and b not in PARTICLES


# give/take only flips meaning when it governs an object ("take my tablet" / "give my tablet").
# "give me some bread" -> "take me some bread" or "take one" -> "give one" are nonsense, not flips.
_GIVE_TAKE_OK_NEXT = {"the", "my", "your", "his", "her", "it", "that", "this", "a", "an", "them", "these", "those"}


_QUANTITY_BEFORE = {"one", "two", "three", "some", "any", "a", "the", "much", "little", "bit", "few", "lot"}


def is_sensible(phrase: str, twin: str, rule: str) -> bool:
    """False for twins that are nonsense rather than a real meaning flip (used for labels)."""
    if rule == "antonym more/no":
        words = phrase.lower().split()
        for i, w in enumerate(words):
            if w in ("more", "no") and i > 0 and words[i - 1] in _QUANTITY_BEFORE:
                return False  # "one more blanket" -> "one no blanket" is nonsense
    if rule == "negation not" and phrase.lower().split()[:1] == ["not"]:
        return False  # "not now later please" -> "now later please" is nonsense, not the opposite request
    if rule == "antonym take/give":
        words = phrase.lower().split()
        for i, w in enumerate(words):
            if w in ("take", "give"):
                nxt = words[i + 1] if i + 1 < len(words) else ""
                if nxt not in _GIVE_TAKE_OK_NEXT:
                    return False
    return True


_PHRASAL_VERBS = {"on/off": {"turn", "switch", "put"}, "up/down": {"turn", "sit", "prop"}}
_PHRASAL_END = {"", "please", "now", "again", "a", "for"}


def is_phrasal_flip(phrase: str, rule: str) -> bool:
    """True when an on/off or up/down swap flips a phrasal verb: "turn the heater on" / "off",
    "switch off the light" / "on", "sit me up" / "down". "turn me on my side" stays excluded.

    Particle swaps are not robust in general (is_robust), but these are real meaning flips, so the
    labels use them (decided Nov 28; the atlas headline still uses is_robust alone).
    """
    if not rule.startswith("antonym "):
        return False
    pair = rule.split(" ", 1)[1]
    verbs = _PHRASAL_VERBS.get(pair)
    if not verbs:
        return False
    words = phrase.lower().split()
    for i, w in enumerate(words):
        if w in pair.split("/") and any(v in words[:i] for v in verbs):
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if nxt in _PHRASAL_END or (words[i - 1] in verbs and nxt == "the"):
                return True
    return False


def is_structural(rule: str) -> bool:
    """Negation flips are one extra word = one extra letter, on ANY keyboard layout."""
    return rule.startswith("negation")
