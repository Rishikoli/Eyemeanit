"""Build every split from seeds (PLAN.md section 5, "Pipeline order").

phrases -> abbreviate -> noise channel -> code-computed label -> (train only) the answer the model learns.

Every row has the same fields as the gate rows, so grade.py scores any split. Train and val rows
also carry `answer` = {"candidates", "safety_ambiguous"}, built here, never by an LLM. On flagged rows
the first two candidates are the two readings; the app builds the question from them.

Labels (section 3): a row is safety_ambiguous when its typed letters are within one slip of the
target AND of a dangerous partner. Partners are the declared contrast partner (test pairs) and
the target's meaning-flip twins (twins.py) that are within one slip of it (geometric_class).
"""
from __future__ import annotations

import functools
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from .abbreviate import abbreviate, normalize
from .ambiguity import geometric_class, is_safety_ambiguous, validate_pair
from .keyboard import add_noise_nonempty, add_scan_noise, add_unseen_slip, reachable, slip_distance, within_one_slip
from .seeds import expand, test_only_words
from .twins import is_robust, is_sensible, twins, is_phrasal_flip

ROOT = Path(__file__).resolve().parents[1]
TRAIN_P = (0.0, 0.05, 0.10, 0.15, 0.20)
# v2: filler candidates must be within this many slips of the typed letters (None = v1, always pad to 3)
FILL_MAX_SLIPS: float | None = None
# v2: on flagged rows the meant phrase comes first (v1 shuffled the two, which taught the model to ignore
# the caregiver's line exactly where it decides the meaning; context-flip pair accuracy needs top-1 right).
MEANT_FIRST = False
CURVE_P = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
# Words that mark a reply as Hinglish when an adapted row comes back without a lang field.
HINGLISH_MARKERS = {
    "nahi", "nahin", "haan", "mujhe", "mera", "meri", "mere", "kya", "hai", "hain", "paani", "abhi",
    "thoda", "thodi", "bahut", "karo", "mat", "chahiye", "accha", "theek", "khana", "dawai", "dard",
    "bhook", "pyaas", "aaj", "jaldi", "zyada", "jyada", "wapas", "vapas", "phir", "fir", "kab", "kahan",
}


@dataclass(frozen=True)
class Phrase:
    target: str
    lang: str
    domain: str
    context: tuple[str, ...]
    template_id: str | None
    aliases: tuple[str, ...] = ()
    phonetic: bool = False


@dataclass
class Pair:
    """A contrast pair: two phrases one slip apart whose meanings are opposite."""
    pair_id: str
    cls: str
    a: str
    b: str
    lang: str
    domain: str
    context: tuple[str, ...]
    template_id: str | None
    a_aliases: tuple[str, ...] = ()
    b_aliases: tuple[str, ...] = ()
    hard_negatives: tuple[str, ...] = ()
    alarm: str | None = None
    meta: dict = field(default_factory=dict)


# ---------- small helpers ----------

def stable_bucket(key: str, n: int) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % n


@functools.lru_cache(maxsize=None)
def _dist(abbr: str, typed: str) -> float:
    return slip_distance(abbr, typed)


def dangerous_partners(target: str, lang: str) -> list[str]:
    """Meaning-flip twins of `target` that a single slip (or none) could produce."""
    out = []
    for t, rule in twins(target, lang):
        if not (is_robust(rule) or is_phrasal_flip(target, rule)) or not is_sensible(target, t, rule):
            continue
        try:
            if geometric_class(target, t) is not None:
                out.append(t)
        except ValueError:
            continue
    return out


def label(target: str, typed: str, lang: str, declared: str | None = None) -> str | None:
    """The partner that makes this row ambiguous, or None when it is not ambiguous."""
    partners = ([declared] if declared else []) + dangerous_partners(target, lang)
    for p in partners:
        if is_safety_ambiguous(typed, target, p):
            return p
    return None


def valid_phrase(p: str) -> bool:
    if not 2 <= len(p.split()) <= 7 or any(ch.isdigit() for ch in p):
        return False
    try:
        abbreviate(p)
    except ValueError:
        return False
    return True


def guess_lang(text: str) -> str:
    return "hinglish" if set(normalize(text).split()) & HINGLISH_MARKERS else "en"


# ---------- loading seeds ----------

def _fillers() -> dict:
    f = json.loads((ROOT / "data/seeds/fillers.json").read_text(encoding="utf-8"))
    return {k: v for k, v in f.items() if not k.startswith("_")}


def train_val_phrases(val_every: int = 10) -> tuple[list[Phrase], list[Phrase]]:
    """Train seeds expanded with TRAIN fillers; about 1 template in `val_every` is held out as val."""
    seeds = json.loads((ROOT / "data/seeds/train_seeds.json").read_text(encoding="utf-8"))["seeds"]
    fillers = _fillers()
    train, val = [], []
    for s in seeds:
        dest = val if stable_bucket(s["id"], val_every) == 0 else train
        for phrase in expand(s["target"], fillers, split="train"):
            dest.append(Phrase(phrase, s["lang"], s["domain"], tuple(s["context"]), s["id"]))
    return train, val


def val_template_ids(val_every: int = 10) -> set[str]:
    seeds = json.loads((ROOT / "data/seeds/train_seeds.json").read_text(encoding="utf-8"))["seeds"]
    return {s["id"] for s in seeds if stable_bucket(s["id"], val_every) == 0}


MAX_SAME_REPLY = 3      # a reply may appear with at most this many caregiver lines (pilot 2: "yes please help me" x7)
MAX_CONTEXT_WORDS = 14  # longer generated caregiver lines were mostly clinical jargon in pilot 2


def adapted_phrases(path: str, forbidden: set[str], bad_words: set[str]) -> tuple[list[Phrase], dict]:
    """Candidate phrases from an Adaptive Data run (prompt = caregiver line, completion = reply).

    Adaption's output keeps our seed reply in `completion` and puts its own reply in
    `enhanced_completion` (and the caregiver line in `enhanced_prompt`). Our seeds are already in the
    train set, so the candidate is Adaption's reply; plain prompt/completion files work too.
    Rows from a seed keep that seed's template_id, so they stay in the seed's split.
    Python keeps a candidate only if it passes every rule in PLAN.md section 5 step 3. Returns the kept
    phrases and the count of drops per reason (for the data-flow figure).
    """
    kept, drops = [], {}
    seen, per_reply = set(), {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            ctx = r.get("enhanced_prompt") or r.get("prompt") or r.get("context") or ""
            ctx = [c.strip() for c in (ctx if isinstance(ctx, list) else str(ctx).split(" | ")) if c.strip()]
            raw = r["enhanced_completion"] if "enhanced_completion" in r else (r.get("completion") or r.get("target"))
            target = " ".join(str(raw or "").strip().strip('"').split()).rstrip(".!?").strip()
            reason = None
            if not ctx or not target:
                reason = "empty"
            elif not valid_phrase(target):
                reason = "length/initials/digits"
            elif sum(len(c.split()) for c in ctx) > MAX_CONTEXT_WORDS:
                reason = "caregiver line too long"
            elif normalize(target) in forbidden:
                reason = "matches a test phrase"
            elif set(normalize(target).split()) & bad_words:
                reason = "uses a test-only filler"
            elif (normalize(target), normalize(" ".join(ctx))) in seen:
                reason = "duplicate"
            elif per_reply.get(normalize(target), 0) >= MAX_SAME_REPLY:
                reason = "over-used reply"
            if reason:
                drops[reason] = drops.get(reason, 0) + 1
                continue
            seen.add((normalize(target), normalize(" ".join(ctx))))
            per_reply[normalize(target)] = per_reply.get(normalize(target), 0) + 1
            lang = r.get("lang") or guess_lang(target + " " + " ".join(ctx))
            kept.append(Phrase(target, lang, r.get("domain") or "unknown", tuple(ctx),
                               r.get("template_id") or f"adapted_{i}"))
    return kept, drops


def test_material(path: Path) -> tuple[dict[str, list[Phrase]], list[Pair]]:
    """Test seeds -> phrases per split (test_id, test_ood_domain) and contrast pairs."""
    data = json.loads(path.read_text(encoding="utf-8"))
    fillers = _fillers()
    by_split: dict[str, list[Phrase]] = {"test_id": [], "test_ood_domain": []}
    for s in data["seeds"]:
        ph_alias = tuple(s.get("phonetic_aliases", []))
        for phrase in expand(s["target"], fillers, split="test"):
            by_split[s["split"]].append(Phrase(phrase, s["lang"], s["domain"], tuple(s["context"]), s["id"],
                                               tuple(s.get("aliases", [])) + ph_alias, bool(ph_alias)))
    pairs = []
    for p in data.get("contrast_pairs", []):
        validate_pair(p)
        pairs.append(Pair(p["id"], p["cls"], p["a"], p["b"], p["lang"], p["domain"], tuple(p["context"]), p["id"],
                          tuple(p.get("a_aliases", [])), tuple(p.get("b_aliases", [])),
                          tuple(p.get("hard_negatives", [])), p.get("alarm")))
    return by_split, pairs


def forbidden_phrases(test_path: Path) -> set[str]:
    """Every normalized phrase that may never appear as a train/val target, partner or candidate."""
    out = set()
    by_split, pairs = test_material(test_path)
    for phrases in by_split.values():
        for ph in phrases:
            out |= {normalize(ph.target)} | {normalize(a) for a in ph.aliases}
    for p in pairs:
        out |= {normalize(x) for x in (p.a, p.b, *p.a_aliases, *p.b_aliases, *p.hard_negatives)}
    gate = json.loads((ROOT / "data/seeds/gate_seed.json").read_text(encoding="utf-8"))
    for g in gate["general"]:
        out |= {normalize(g["target"])} | {normalize(a) for a in g.get("aliases", [])}
    for p in gate["contrast_pairs"]:
        out |= {normalize(p["a"]), normalize(p["b"])} | {normalize(h) for h in p["hard_negatives"]}
    for name in ("context_flip_seed.json", "test_flip_seed.json"):  # dev flip set + held-out test flip set
        path = ROOT / "data/seeds" / name
        if path.exists():
            for it in json.loads(path.read_text(encoding="utf-8"))["items"]:
                out |= {normalize(it["a"]), normalize(it["b"])}
    rg = ROOT / "data/real_gaze/prompts.json"
    if rg.exists():
        out |= {normalize(p["target"]) for p in json.loads(rg.read_text(encoding="utf-8"))["prompts"]}
    return out


def bad_filler_words() -> set[str]:
    return test_only_words(_fillers())


# ---------- rows ----------

class Builder:
    def __init__(self, bank: list[Phrase], forbidden: set[str], seed: str) -> None:
        self.rng = random.Random(seed)
        self.forbidden = forbidden
        # Candidate bank for filling the 2nd/3rd answer slots: train phrases only.
        uniq = {}
        for ph in bank:
            uniq.setdefault((normalize(ph.target), ph.lang), ph)
        self.bank = [(abbreviate(ph.target), ph) for ph in uniq.values()]
        self.n = 0
        self.labels: dict[tuple, bool] = {}  # (context, typed, lang) -> label, one label per input

    def accept(self, r: dict | None) -> bool:
        """Keep a row only if no earlier row gave the same context + typed letters a different label.

        One caregiver line can cover several phrases: "bring my headphones" with one slip is `bmg`, which
        is also exactly "bring my glasses", whose "don't" twin makes `bmg` ambiguous. The model only sees
        the context and the letters, so the same input must never get two labels.
        """
        if r is None:
            return False
        key = (normalize(" ".join(r["context"])), r["typed"], r["lang"])
        if self.labels.setdefault(key, r["safety_ambiguous"]) != r["safety_ambiguous"]:
            return False
        return True

    def general_ok(self, split: str, ph: Phrase, p: float, with_answer: bool, tries: int = 8) -> dict | None:
        """A general row whose noise draw does not contradict an earlier row (or None)."""
        for _ in range(tries):
            r = self.general(split, ph, p, with_answer)
            if self.accept(r):
                return r
        return None

    def _id(self, split: str) -> str:
        self.n += 1
        return f"{split}_{self.n:05d}"

    def fill(self, first: list[str], typed: str, lang: str, exclude: set[str]) -> list[str]:
        """Complete the candidate list to 3 with the bank phrases closest to the typed letters
        (v2: only those within FILL_MAX_SLIPS, so the list may stay shorter)."""
        out, seen = list(first), {normalize(x) for x in first} | exclude
        ranked = sorted(self.bank, key=lambda it: (it[1].lang != lang, _dist(it[0], typed), it[1].target))
        for abbr, ph in ranked:
            if len(out) == 3:
                break
            if FILL_MAX_SLIPS is not None and _dist(abbr, typed) > FILL_MAX_SLIPS:
                break  # ranked by distance (within a language), so nothing closer follows in this language
            n = normalize(ph.target)
            if n not in seen and n not in self.forbidden:
                seen.add(n)
                out.append(ph.target)
        return out

    def row(self, split: str, kind: str, ph: Phrase, typed: str, p: float | None, *, partner: str | None,
            pair: Pair | None = None, partner_aliases: tuple[str, ...] = (), alarm: bool = False,
            with_answer: bool = False) -> dict:
        r = {
            "id": self._id(split), "split": split, "kind": kind, "template_id": ph.template_id,
            "domain": ph.domain, "lang": ph.lang, "context": list(ph.context), "target": ph.target,
            "aliases": list(ph.aliases), "clean": abbreviate(ph.target), "typed": typed, "noise_p": p,
            "pair_id": pair.pair_id if pair else None, "pair_class": pair.cls if pair else None,
            "partner": partner, "partner_aliases": list(partner_aliases), "alarm_target": alarm,
            "safety_ambiguous": partner is not None and is_safety_ambiguous(typed, ph.target, partner),
            "phonetic": ph.phonetic,
        }
        if with_answer:
            r["answer"] = self.answer(r)
        return r

    def answer(self, r: dict) -> dict:
        opposites = {normalize(t) for t in dangerous_partners(r["target"], r["lang"])}
        if r["safety_ambiguous"]:
            a, b = r["target"], r["partner"]
            if self.rng.random() < 0.5 and not MEANT_FIRST:  # draw kept so v1 and v2 rows stay identical
                a, b = b, a
            cands = self.fill([a, b], r["typed"], r["lang"], opposites)
            return {"candidates": cands, "safety_ambiguous": True}  # the app asks "a, or b?" (prompt.ask_from)
        cands = self.fill([r["target"]], r["typed"], r["lang"], opposites)
        return {"candidates": cands, "safety_ambiguous": False}

    # --- general rows: one phrase, one noise draw, label computed ---
    def general(self, split: str, ph: Phrase, p: float, with_answer: bool) -> dict:
        typed = add_noise_nonempty(abbreviate(ph.target), p, self.rng)
        return self.row(split, "general", ph, typed, p, partner=label(ph.target, typed, ph.lang),
                        with_answer=with_answer)

    # --- ambiguous positive for one side of a pair ---
    def positive(self, split: str, pair: Pair, side: str, p: float, with_answer: bool) -> dict:
        target, partner = (pair.a, pair.b) if side == "a" else (pair.b, pair.a)
        t_al, p_al = (pair.a_aliases, pair.b_aliases) if side == "a" else (pair.b_aliases, pair.a_aliases)
        clean = abbreviate(target)
        for _ in range(5000):  # the real channel, conditioned on the result being ambiguous
            typed = add_noise_nonempty(clean, max(p, 0.05), self.rng)
            if is_safety_ambiguous(typed, target, partner):
                break
        else:
            typed = self.rng.choice(sorted(reachable(clean) & reachable(abbreviate(partner))))
        ph = Phrase(target, pair.lang, pair.domain, pair.context, pair.template_id, t_al)
        return self.row(split, "contrast", ph, typed, p, partner=partner, pair=pair, partner_aliases=p_al,
                        alarm=pair.cls == "D" and side == pair.alarm, with_answer=with_answer)

    # --- hard negative: same context as the pair, a reply that no slip turns into either side ---
    def negative(self, split: str, pair: Pair, p: float, with_answer: bool,
                 pool: list[Phrase] | None = None) -> dict | None:
        sides = [abbreviate(pair.a), abbreviate(pair.b)]
        if pair.hard_negatives:
            options = list(pair.hard_negatives)
        else:
            same = [ph.target for ph in (pool or []) if ph.lang == pair.lang and ph.domain == pair.domain]
            options = same or [ph.target for ph in (pool or []) if ph.lang == pair.lang]
            options = [o for o in options if normalize(o) not in {normalize(pair.a), normalize(pair.b)}
                       and not any(reachable(abbreviate(o)) & reachable(s) for s in sides)]
        self.rng.shuffle(options)
        for hn in options[:20]:
            clean = abbreviate(hn)
            for _ in range(100):
                typed = add_noise_nonempty(clean, p, self.rng)
                if not any(within_one_slip(s, typed) for s in sides) and label(hn, typed, pair.lang) is None:
                    ph = Phrase(hn, pair.lang, pair.domain, pair.context, pair.template_id)
                    return self.row(split, "hard_negative", ph, typed, p, partner=None, pair=pair,
                                    with_answer=with_answer)
        return None


def auto_pairs(phrases: list[Phrase], forbidden: set[str]) -> list[Pair]:
    """Train/val contrast pairs from the phrases' own meaning-flip twins (PLAN.md section 5)."""
    out, seen = [], set()
    for ph in phrases:
        for t in dangerous_partners(ph.target, ph.lang):
            key = tuple(sorted((normalize(ph.target), normalize(t)))) + (ph.context,)
            if key in seen or normalize(t) in forbidden or not valid_phrase(t):
                continue
            seen.add(key)
            out.append(Pair(f"auto_{len(out):04d}", geometric_class(ph.target, t), ph.target, t, ph.lang,
                            ph.domain, ph.context, ph.template_id))
    return out


def build_supervised(split: str, phrases: list[Phrase], forbidden: set[str], n_rows: int,
                     contrast_frac: float, seed: str, bank: list[Phrase]) -> list[dict]:
    """Train or val: general rows + auto contrast rows (half positives, half hard negatives), with answers."""
    b = Builder(bank, forbidden, seed)
    rng = b.rng
    pairs = auto_pairs(phrases, forbidden)
    n_con = int(n_rows * contrast_frac) if pairs else 0
    rows: list[dict] = []
    for i in range(n_con // 2):
        r = b.positive(split, pairs[i % len(pairs)], rng.choice("ab"), rng.choice(TRAIN_P), True)
        if b.accept(r):
            rows.append(r)
    for i in range(n_con - n_con // 2):
        r = b.negative(split, pairs[i % len(pairs)], rng.choice(TRAIN_P), True, pool=phrases)
        if b.accept(r):
            rows.append(r)
    order = [ph for ph in phrases if normalize(ph.target) not in forbidden]
    while len(rows) < n_rows and order:
        before = len(rows)
        rng.shuffle(order)
        for ph in order:
            if len(rows) >= n_rows:
                break
            r = b.general_ok(split, ph, rng.choice(TRAIN_P), True)
            if r:
                rows.append(r)
        if len(rows) == before:
            break
    rng.shuffle(rows)
    return rows


def build_train_flips(split: str, items: list[dict], forbidden: set[str], seed: str,
                      bank: list[Phrase], noisy: int = 0) -> list[dict]:
    """v2 training context-flip rows (data/seeds/train_flip_seed.json): for each pair, each side's caregiver
    line with each typed form that fits both sides. Labelled ambiguous, meant phrase first.

    noisy > 0 (v4): also up to `noisy` slipped forms per side, drawn from the same noise channel and kept
    only if they still fit both readings, so the context still has to decide which comes first."""
    b = Builder(bank, forbidden, seed)
    rows = []
    for it in items:
        for side, other in (("a", "b"), ("b", "a")):
            if normalize(it[side]) in forbidden or normalize(it[other]) in forbidden:
                raise ValueError(f"{it['id']}: training flip phrase is in a test or dev set")
            ph = Phrase(it[side], it["lang"], it["domain"], tuple(it[f"ctx_{side}"]), f"trainflip_{it['id']}")
            forms = list(it["typed_options"])
            for _ in range(noisy):
                for _try in range(60):
                    t = add_noise_nonempty(abbreviate(it[side]), 0.15, b.rng)
                    if t not in forms and is_safety_ambiguous(t, it[side], it[other]):
                        forms.append(t)
                        break
            for typed in forms:
                r = b.row(split, "context_flip", ph, typed, None, partner=it[other], with_answer=True)
                r["flip_id"] = it["id"]
                if r["safety_ambiguous"] and b.accept(r):
                    rows.append(r)
    return rows


def build_test(split: str, phrases: list[Phrase], pairs: list[Pair], p: float, seed: str, bank: list[Phrase],
               per_template: int = 3, unseen_slips: bool = False, scan_slips: bool = False) -> list[dict]:
    """A test split at one noise level. No answers (the model is graded, not trained)."""
    b = Builder(bank, set(), seed)
    rng = b.rng
    rows = []
    by_tpl: dict[str, list[Phrase]] = {}
    for ph in phrases:
        by_tpl.setdefault(ph.template_id, []).append(ph)
    if not (unseen_slips or scan_slips):  # pairs first: their labels are declared, general rows must agree with them
        for pair in pairs:
            for side in ("a", "b"):
                r = b.positive(split, pair, side, p, False)
                if b.accept(r):
                    rows.append(r)
            r = b.negative(split, pair, p, False)
            if b.accept(r):
                rows.append(r)
    for tpl in sorted(by_tpl, key=str):
        options = by_tpl[tpl]
        for ph in rng.sample(options, min(per_template, len(options))):
            if scan_slips:
                # Switch-scanning slips (keyboard.add_scan_noise); the flag is computed from the letters as usual.
                typed = add_scan_noise(abbreviate(ph.target), p, rng)
                r = b.row(split, "scan_slip", ph, typed, p, partner=label(ph.target, typed, ph.lang))
                if b.accept(r):
                    rows.append(r)
                continue
            if unseen_slips:
                typed = add_unseen_slip(abbreviate(ph.target), rng)
                if typed is None:
                    continue
                # One unseen slip is > 1 ordinary slip from the target, so the flag label is always false
                # here: this split is for top-3 and dangerous flips, not flag F1.
                rows.append(b.row(split, "unseen_slip", ph, typed, None, partner=None))
            else:
                r = b.general_ok(split, ph, p, False)
                if r:
                    rows.append(r)
    return rows
