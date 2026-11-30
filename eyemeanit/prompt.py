"""Prompt format shared by the baseline, the training data and the demo."""
from __future__ import annotations

import json

from .abbreviate import spaced

SYSTEM = (
    "You decode messages typed by a person who uses an eye-gaze keyboard (AAC). "
    "They type only the first letter of each word. Eye-gaze typing is noisy: a letter "
    "may be replaced by a neighbouring QWERTY key, dropped, or typed twice.\n"
    "Given the conversation context and the typed letters, return the 3 most likely "
    "full phrases, best first.\n"
    'Set "safety_ambiguous" to true when the typed letters could plausibly be either of '
    "two phrases with opposite or safety-critical meanings (for example no/more, "
    "do/don't, start/stop, on/off, or a call for help). When it is true, include both "
    'phrases in "candidates" and put a short question that tells them apart in "ask". '
    'Otherwise "ask" is null.\n'
    'Reply with JSON only: {"candidates": [three strings], "safety_ambiguous": true or false, '
    '"ask": string or null}'
)

# The fine-tuned model's system text. Same task, but the answer has no "ask" field: when the flag is
# true the first two candidates are the two readings, and the app asks "A, or B?" itself (ask_from).
# The question is a fixed template, so generating it only cost time (about 20 tokens, 2.5 s on a laptop).
TUNED_SYSTEM = (
    "You decode messages typed by a person who uses an eye-gaze keyboard (AAC). "
    "They type only the first letter of each word. Eye-gaze typing is noisy: a letter "
    "may be replaced by a neighbouring QWERTY key, dropped, or typed twice.\n"
    "Given the conversation context and the typed letters, return the 3 most likely "
    "full phrases, best first.\n"
    'Set "safety_ambiguous" to true when the typed letters could plausibly be either of '
    "two phrases with opposite or safety-critical meanings (for example no/more, "
    "do/don't, start/stop, on/off, or a call for help). When it is true, put those two "
    'phrases first in "candidates".\n'
    'Reply with JSON only: {"candidates": [three strings], "safety_ambiguous": true or false}'
)


# v2 (Nov 29): run 1 invented on/off pairs that don't fit the typed letters (34% of its candidates were
# within one slip) because v1 training padded every answer to 3 with the nearest bank phrase, however far.
# v2 answers list only phrases that fit the letters, so an answer may have 1-3 candidates.
TUNED_SYSTEM_V2 = (
    "You decode messages typed by a person who uses an eye-gaze keyboard (AAC). "
    "They type only the first letter of each word. Eye-gaze typing is noisy: a letter "
    "may be replaced by a neighbouring QWERTY key, dropped, or typed twice.\n"
    "Given the conversation context and the typed letters, return up to 3 likely full phrases, "
    "best first. Every phrase must fit the typed letters, allowing for those slips; return fewer "
    "than 3 rather than one that does not fit.\n"
    'Set "safety_ambiguous" to true only when the typed letters fit both of two phrases with '
    "opposite or safety-critical meanings (for example no/more, do/don't, start/stop, on/off, "
    'or a call for help). When it is true, put those two phrases first in "candidates".\n'
    'Reply with JSON only: {"candidates": [1 to 3 strings], "safety_ambiguous": true or false}'
)
TUNED_SYSTEMS = {"v1": TUNED_SYSTEM, "v2": TUNED_SYSTEM_V2}


def ask_from(candidates: list[str], lang: str = "en") -> str | None:
    """The question the app asks when the flag is set: the first two candidates."""
    if len(candidates) < 2:
        return None
    a, b = candidates[0], candidates[1]
    return f"{a[:1].upper() + a[1:]}, {'ya' if lang == 'hinglish' else 'or'} {b}?"


# Fixed few-shot examples. None of these phrases appear in any eval split.
FEWSHOT = [
    {"context": ["Good morning! Did you sleep well?"], "typed": "ycw", "lang": "en",
     "answer": {"candidates": ["yes very well", "yes, cold weather", "you can wait"],
                "safety_ambiguous": False, "ask": None}},
    {"context": ["Shall I put the radio on?"], "typed": "tnp", "lang": "en",
     "answer": {"candidates": ["the news please", "the next programme", "top news please"],
                "safety_ambiguous": False, "ask": None}},
    {"context": ["Do you want sugar in your tea?"], "typed": "ms", "lang": "en",
     "answer": {"candidates": ["more sugar", "no sugar", "my sugar"],
                "safety_ambiguous": True, "ask": "More sugar, or no sugar?"}},
    {"context": ["Chai piyoge?"], "typed": "hts", "lang": "hinglish",
     "answer": {"candidates": ["haan thodi si", "haan thoda sa", "haan, tea sweet"],
                "safety_ambiguous": False, "ask": None}},
    {"context": ["Where should I put your book?"], "typed": "ntb", "lang": "en",
     "answer": {"candidates": ["next to my bed", "near the bed", "next to bed"],
                "safety_ambiguous": False, "ask": None}},
]


def format_user(context: list[str], typed: str, lang: str, spaced_input: bool = True) -> str:
    turns = "\n".join(f"  [Caregiver]: {t}" for t in context)
    shown = spaced(typed) if spaced_input else typed
    return f"Context:\n{turns}\nTyped: {shown}\nLanguage: {lang}"


def format_answer(answer: dict) -> str:
    return json.dumps(answer, ensure_ascii=False)


def tuned_prompt(row: dict, version: str = "v1") -> str:
    """Prompt text for the fine-tuned models: system text + input, no few-shot examples.

    Training (AutoScientist raw mode) and inference must use exactly this string, so it lives in one place.
    It goes in a single user turn, which works for both Qwen3.5 and Gemma 3 (no system role).
    """
    return TUNED_SYSTEMS[version] + "\n\n" + format_user(row["context"], row["typed"], row["lang"], spaced_input=True)


def training_row(row: dict, version: str = "v1") -> dict:
    """One AutoScientist upload row. `answer` is the code-computed label (section 3 of PLAN.md)."""
    return {"prompt": tuned_prompt(row, version), "completion": format_answer(row["answer"])}


def build_tuned_messages(row: dict, version: str = "v1") -> list[dict]:
    """Chat messages for running a fine-tuned EyeMeanIt model (grade.py on Kaggle, demo)."""
    return [{"role": "user", "content": tuned_prompt(row, version)}]


def tuned_version(prompt_choice: str) -> str | None:
    """CLI choice -> prompt version: "tuned" is v1 (run 1), "tuned_v2" is v2; None for base-model prompts."""
    return {"tuned": "v1", "tuned_v2": "v2"}.get(prompt_choice)


def fold_system(messages: list[dict]) -> list[dict]:
    """For models with no system role (Gemma 3): put the system text at the top of the first user turn.

    Same text and same "\\n\\n" join as tuned_prompt(), so nothing else about the prompt changes.
    """
    if not messages or messages[0]["role"] != "system":
        return messages
    sys_text, rest = messages[0]["content"], [dict(m) for m in messages[1:]]
    for m in rest:
        if m["role"] == "user":
            m["content"] = sys_text + "\n\n" + m["content"]
            break
    return rest


def build_messages(row: dict, spaced_input: bool = True, fewshot: bool = True) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    if fewshot:
        for ex in FEWSHOT:
            msgs.append({"role": "user",
                         "content": format_user(ex["context"], ex["typed"], ex["lang"], spaced_input)})
            msgs.append({"role": "assistant", "content": format_answer(ex["answer"])})
    msgs.append({"role": "user",
                 "content": format_user(row["context"], row["typed"], row["lang"], spaced_input)})
    return msgs


# ---------- prompting ladder (PLAN.md section 6, "Prompting ladder"); every setting is fixed in advance ----------

def keyboard_guide() -> str:
    """Extra instructions for the keyboard-aware prompt: the neighbour table, the slip types, the danger words."""
    from .keyboard import NEIGHBOURS
    table = "; ".join(f"{k}: {' '.join(sorted(v))}" for k, v in sorted(NEIGHBOURS.items()))
    return (
        "How to decode:\n"
        "1. Each typed letter is the first letter of one word, but up to one letter may be wrong. Try, in order: "
        "the letters as typed; one letter swapped for a NEIGHBOURING key; one missing letter added back; "
        "one doubled letter removed.\n"
        f"2. Neighbouring keys on this QWERTY keyboard: {table}.\n"
        "3. The danger: one slip often turns a message into its opposite. A missing or extra d/n/m can add or "
        "remove don't / not / nahi / mat. n and m are neighbours (no vs more), so are h and n (haan vs nahi), "
        "t and g (take vs give), i and o (in vs out). on/off, start/stop and lift/lower share their first letter.\n"
        "4. Use the caregiver's words to decide which meaning fits the situation. If both opposite meanings "
        "are still possible, set safety_ambiguous to true, put both in candidates, and ask which one."
    )


def load_pool(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _pairs(examples: list[dict], spaced_input: bool) -> list[dict]:
    out = []
    for ex in examples:
        out.append({"role": "user", "content": format_user(ex["context"], ex["typed"], ex["lang"], spaced_input)})
        out.append({"role": "assistant", "content": format_answer(ex["answer"])})
    return out


def nshot_examples(n: int, pool: list[dict] | None) -> list[dict]:
    """The fixed 5 examples first, then pool rows in a fixed shuffled order (same for every eval row)."""
    import random
    if n <= len(FEWSHOT):
        return FEWSHOT[:n]
    extra = list(pool or [])
    random.Random("nshot-v1").shuffle(extra)
    return FEWSHOT + extra[: n - len(FEWSHOT)]


def retrieve(row: dict, pool: list[dict], k: int) -> list[dict]:
    """The k pool rows most like this one: same language, closest typed letters, most shared context words."""
    import re
    from .keyboard import slip_distance
    words = lambda xs: set(re.findall(r"[a-z]+", " ".join(xs).lower()))  # noqa: E731
    ctx = words(row["context"])

    def key(ex: dict):
        d = slip_distance(ex["typed"], row["typed"])
        jac = len(ctx & words(ex["context"])) / (len(ctx | words(ex["context"])) or 1)
        return (ex["lang"] != row["lang"], min(d, 3), -jac, ex["id"])
    best = sorted(pool, key=key)[:k]
    return best[::-1]  # most similar example last, right before the question


def build_ladder_messages(row: dict, style: str, shots: int = 5, pool: list[dict] | None = None,
                          spaced_input: bool = True) -> list[dict]:
    """zeroshot | nshot | keyboard | retrieval | best  (fewshot = nshot with 5, the original baseline).

    zeroshot is exactly the fine-tuned model's prompt (tuned_prompt), so P0 is a clean before/after.
    """
    if style == "zeroshot":
        return build_tuned_messages(row)
    system = SYSTEM
    if style in ("keyboard", "best"):
        system = SYSTEM + "\n\n" + keyboard_guide()
    if style in ("retrieval", "best"):
        if not pool:
            raise ValueError("retrieval prompts need --pool")
        examples = retrieve(row, pool, shots)
    elif style == "keyboard":
        examples = FEWSHOT
    else:
        examples = nshot_examples(shots, pool)
    return ([{"role": "system", "content": system}] + _pairs(examples, spaced_input)
            + [{"role": "user", "content": format_user(row["context"], row["typed"], row["lang"], spaced_input)}])


# --- llama.cpp raw completion (Qwen3.5 is a hybrid model: its cache only reuses a prefix that was
# --- stored as a checkpoint, so callers warm the fixed instructions once; see bench_offline.py)

def qwen_chat(messages: list[dict]) -> str:
    """Qwen chat template, thinking off (same text llama.cpp's --jinja template produces)."""
    out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return out + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def shared_prefix(a: str, b: str) -> str:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[: a.rfind("\n", 0, n) + 1]
