"""README highlight cards and tech-stack badges (static SVG, GitHub-safe: no scripts, no remote fonts).

  python scripts/make_readme_cards.py
  # -> assets/readme/highlights-{light,dark}.svg, assets/readme/stack-{light,dark}.svg, assets/readme/adaption-{light,dark}.svg

Colours follow the figures (make_figures.py, Okabe-Ito): red = danger / meaning flip, blue = EyeMeanIt.
The README picks the light or dark file with <picture> + prefers-color-scheme.
Every number here must come from RESULTS.md / PLAN.md. Update CARDS when the final results land.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "assets/readme"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"

# (keycaps, title, line 1, line 2, number, unit, meaning). keycaps "n>m" draws n -> m with an arrow.
# number may be a list of (number, label) for side-by-side stats.
CARDS = [
    (("n>m",), "One slip flips it",
     "15 messages typed with the exact slip that",
     "flips them. EyeMeanIt flipped none of them.",
     [("0 / 45", "base models protected"), ("5 / 15", "EyeMeanIt protected", "ours")], "", "danger"),
    (("A", "B"), "Reads the situation",
     "Same letters, two caregiver lines, opposite",
     "meanings. 27 held-out pairs. Top-3 right:",
     "11% → 35%", " (p = 0.007)", "ours"),
    (("m", "s"), "Decodes noisy initials",
     "222 held-out everyday messages, typed with",
     "simulated gaze slips. First suggestion right:",
     "7% → 18%", " (p < 0.0001)", "ours"),
    (("!",), "Noisy labels make it safe",
     "Same phrases trained without slips or flags:",
     "it never asks. Wrong meaning first, 460 rows:",
     "27 → 2", " (p < 0.000001)", "ours"),
    (("+",), "Adaptive Data helped",
     "Our hand seeds alone vs seeds grown with",
     "Adaptive Data. Meant phrase in the top 3:",
     "71 → 122", " of 460 rows", "ours"),
    (("CPU",), "Offline on a laptop",
     "Qwen3.5-4B at 4 bits on a 15 W Intel i5.",
     "No GPU, no internet, 5 GB of RAM.",
     "5–6 s", " per message", "ours"),
]
FOOTNOTE = ("EyeMeanIt v4 (Qwen3.5-4B + LoRA, 4-bit, laptop CPU) vs base Qwen3.5-4B. Held-out tests, never seen in training;",
            "exact McNemar tests. Worst slip: base models Qwen3.5-4B, Qwen3.5-9B, Gemma 3 4B. Protected = asked and offered the meant phrase.")

THEMES = {
    "light": {
        "panel": "#f6f8fa", "panel_edge": "#d0d7de", "ink": "#1f2328", "muted": "#59636e",
        "card": "#ffffff", "card_edge": "#d0d7de",
        "danger": "#b3261e", "danger_card": "#fdf1f0", "danger_edge": "#e8b4af",
        "ours": "#0072B2", "key": "#ffffff", "key_edge": "#c4ccd5", "key_ink": "#1f2328",
        "badge_label": "#e6e9ed", "badge_label_ink": "#3d444d", "badge_value": "#0072B2",
    },
    "dark": {
        "panel": "#0d1117", "panel_edge": "#30363d", "ink": "#e6edf3", "muted": "#9198a1",
        "card": "#161b22", "card_edge": "#30363d",
        "danger": "#ff7b72", "danger_card": "#25171a", "danger_edge": "#6e2b2b",
        "ours": "#58a6ff", "key": "#21262d", "key_edge": "#3d444d", "key_ink": "#e6edf3",
        "badge_label": "#30363d", "badge_label_ink": "#c9d1d9", "badge_value": "#1f6feb",
    },
}

# Brutalist variant for PLAYBOOK.md: same colour meanings, thick black outlines, hard offset shadows.
BRUTAL = {**THEMES["light"], "brutal": True, "panel": "#ffffff", "panel_edge": "#111111", "card_edge": "#111111",
          "danger_edge": "#111111", "key_edge": "#111111", "ink": "#111111", "muted": "#3d444d"}

# RESULTS.md panel: the base-model problem in numbers (section 0, key findings). Blue stays for EyeMeanIt.
RESULTS_CARDS = [
    (("n>m",), "Danger is common",
     "Everyday AAC messages one gaze slip or",
     "less from their opposite meaning:",
     "51%", " of messages", "danger"),
    (("A", "B"), "The situation is ignored",
     "Context-flip pairs right, for 3 base models",
     "and all 8 prompting methods we tried:",
     "0 / 13", " pairs", "danger"),
    (("m", "s"), "One slip breaks decoding",
     "Base-model top-3 is 15–22% when typed",
     "cleanly. After a single slip it drops to:",
     "0–3%", " top-3", "danger"),
    (("#1",), "Better ranking, more danger",
     "Sorting by letter fit gives the best top-3",
     "(19%), but the most silent meaning flips:",
     "31%", " flipped", "danger"),
    (("1%",), "Confidence isn't honest",
     "Qwen3.5-9B says “1%, don't ask” on 90 rows.",
     "The share of those that needed a question:",
     "36%", "", "danger"),
    (("Aa",), "People struggle too",
     "Two people decoded 83 of the same rows by",
     "hand (base Qwen3.5-4B: 10%). Top-3 right:",
     "6%", "", "neutral"),
]
RESULTS_FOOTNOTE = ("Base models: Qwen3.5-4B, Qwen3.5-9B, Gemma 3 4B, 5-shot, on the 100-row gate and 13 context-flip pairs.",
                    "EyeMeanIt's own results are in the panel at the top of the README and in section 7.")
RESULTS_DESC = ("Six cards. 51% of everyday messages are one slip or less from their opposite. 0 of 13 context-flip "
                "pairs right for every base model and prompting method. Top-3 falls from 15-22% to 0-3% after one "
                "slip. The best-ranking method flips 31% of meanings. Qwen3.5-9B's '1%, don't ask' rows needed a "
                "question 36% of the time. People decoding by hand got 6% top-3.")

# PLAYBOOK.md panels. Recipe numbers from the v4 build (the final model, Dec 1); lessons 1-3 from v1/v2, 5-6 from the v4/v5/preference comparison.
PLAYBOOK_RECIPE = [
    (("1",), "Write seeds by hand",
     "201 short replies, each with a caregiver",
     "line, in English and Hinglish.",
     "201", " templates", "ours"),
    (("2",), "Grow with Adaptive Data",
     "Adaption expands them about 19× in the",
     "same style; code filters every row.",
     "~19×", " more templates", "ours"),
    (("3",), "Compute every label",
     "initials → keyboard slips → opposite",
     "twins → flag. Nothing is guessed.",
     "0", " labels from a model", "ours"),
    (("4",), "Lock the test side",
     "Test phrases are written separately,",
     "never sent to Adaption, leak-checked.",
     "640", " held-out rows", "ours"),
    (("5",), "Train with AutoScientist",
     "Raw upload, LoRA on Qwen3.5-4B; keep",
     "the settings AutoScientist derives.",
     "~1 h", " per run", "ours"),
    (("6",), "Grade everything the same",
     "Held-out sets, stress tests, McNemar",
     "tests and a human reference.",
     "1", " grader for all", "ours"),
]
PLAYBOOK_LESSONS = [
    (("1",), "Padding taught guessing",
     "v1 filled every answer to 3 phrases,",
     "even ones that didn't fit the letters.",
     "82% → 100%", " fit", "ours"),
    (("2",), "Random order hid context",
     "v1 put the meant phrase first on only",
     "half the risky rows. v2: every time.",
     "50% → 100%", " first", "ours"),
    (("3",), "Check the flag in code",
     "Unchecked, v2 asks on 73% of safe rows;",
     "a letter check fixes it, same protection.",
     "73% → 13%", " needless asks", "ours"),
    (("4",), "Read your upload back",
     "Raw uploads rename the columns; the",
     "first training call failed until we did.",
     "0", " credits lost", "ours"),
    (("5",), "Twice the rows, worse",
     "v5 doubled v4 with repetitive expansions.",
     "Wrong meaning first, 460 test rows:",
     "2 → 11", " (p = 0.02)", "danger"),
    (("6",), "Preference tuning backfired",
     "12,000 chosen / rejected pairs: it asked",
     "less and protected less. Top-3 right:",
     "122 → 92", " of 460 rows", "danger"),
]

STACK = [
    ("LANGUAGE", "PYTHON 3.12"),
    ("BASE MODEL", "QWEN3.5-4B"),
    ("FINE-TUNING", "ADAPTION AUTOSCIENTIST · LORA"),
    ("DATA", "ADAPTION ADAPTIVE DATA"),
    ("RUNTIME", "LLAMA.CPP · GGUF Q4"),
    ("GAZE", "WEBGAZER.JS"),
    ("FRONTEND", "VANILLA JS"),
    ("EVALUATION", "OWN GRADER · KAGGLE GPU"),
]


def t(x, y, s, size, fill, weight=400, family=FONT, anchor="start", spacing=0):
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}"{ls}>{s}</text>')


def key(x: float, top: int, w: float, k: str, c: dict, edge: str) -> str:
    return (f'<rect x="{x}" y="{top}" width="{w}" height="44" rx="9" fill="{c["key"]}" stroke="{edge}" stroke-width="1.5"/>'
            f'<rect x="{x + 1.5}" y="{top + 38}" width="{w - 3}" height="4" rx="2" fill="{edge}" fill-opacity="0.6"/>'
            + t(x + w / 2, top + 29, escape(k), 21, c["key_ink"], 700, MONO, "middle"))


def slip_keys(right: int, top: int, a: str, b: str, c: dict, edge: str, accent: str) -> str:
    """The meant key, an arrow, the key actually hit: the card's own example of a slip."""
    xb = right - 44
    xa = xb - 40 - 44
    y = top + 22
    return (key(xa, top, 44, a, c, edge)
            + f'<path d="M{xa + 52},{y} H{xb - 12}" stroke="{accent}" stroke-width="3" stroke-linecap="round"/>'
            + f'<path d="M{xb - 18},{y - 7} L{xb - 9},{y} L{xb - 18},{y + 7}" fill="none" stroke="{accent}" '
              f'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
            + key(xb, top, 44, b, c, accent))


def keycaps(right: int, top: int, keys: tuple[str, ...], c: dict, edge: str) -> str:
    out, x = [], right
    for k in reversed(keys):
        w = 44 if len(k) == 1 else 22 + 14 * len(k)
        x -= w
        out.append(f'<rect x="{x}" y="{top}" width="{w}" height="44" rx="9" fill="{c["key"]}" '
                   f'stroke="{edge}" stroke-width="1.5"/>'
                   f'<rect x="{x + 1.5}" y="{top + 38}" width="{w - 3}" height="4" rx="2" fill="{edge}" fill-opacity="0.6"/>')
        out.append(t(x + w / 2, top + 29, escape(k), 21, c["key_ink"], 700, MONO, "middle"))
        x -= 8
    return "".join(out)


HIGHLIGHTS_DESC = ("Six cards, EyeMeanIt v4 against base Qwen3.5-4B on held-out tests. One slip flips it: on 15 "
                   "messages typed with the slip that flips them, base models protected the user in 0 of 45 tries; "
                   "EyeMeanIt protected 5 of 15 and flipped none. Context-flip top-3 11% to 35%. Everyday top-1 7% to "
                   "18%. Trained without noisy labels, the model put the wrong meaning first 27 times vs 2. Adaptive "
                   "Data: meant phrase in the top 3 on 122 of 460 rows vs 71 for seeds alone. About 5–6 s per message "
                   "offline on a 15 W laptop CPU.")


def highlights(c: dict, cards=None, heading="MEASURED · HELD-OUT TESTS", title="EyeMeanIt: what we measured",
               desc=HIGHLIGHTS_DESC, footnote=None) -> str:
    cards = cards or CARDS
    foot = footnote or FOOTNOTE
    cw, ch, gx, gy, x0, y0 = 530, 245, 20, 22, 60, 102
    n_rows = (len(cards) + 1) // 2
    W, H = 1200, y0 + n_rows * ch + (n_rows - 1) * gy + 30 + 26 * len(foot) + 14
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
             f'aria-labelledby="title desc">',
             f'<title id="title">{escape(title)}</title>',
             f'<desc id="desc">{escape(desc)}</desc>',
             (f'<rect x="10" y="10" width="{W - 20}" height="{H - 20}" fill="#111111"/>'
              f'<rect x="2" y="2" width="{W - 20}" height="{H - 20}" fill="{c["panel"]}" stroke="#111111" stroke-width="4"/>'
              if c.get("brutal") else
              f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="28" fill="{c["panel"]}" stroke="{c["panel_edge"]}" stroke-width="2"/>'),
             t(60, 72, escape(heading), 20, c["muted"], 700, spacing=3)]
    for i, (keys, title, l1, l2, num, unit, meaning) in enumerate(cards):
        x, y = x0 + (i % 2) * (cw + gx), y0 + (i // 2) * (ch + gy)
        danger = meaning == "danger"
        fill = c["danger_card"] if danger else c["card"]
        edge = c["danger_edge"] if danger else c["card_edge"]
        accent = c["danger"] if danger else c["ink"] if meaning == "neutral" else c["ours"]
        if c.get("brutal"):  # hard shadow, black outline, a solid meaning block on the left edge
            parts.append(f'<rect x="{x + 9}" y="{y + 9}" width="{cw - 9}" height="{ch - 9}" rx="6" fill="#111111"/>')
            parts.append(f'<rect x="{x}" y="{y}" width="{cw - 9}" height="{ch - 9}" rx="6" fill="{fill}" stroke="#111111" stroke-width="4"/>')
            parts.append(f'<rect x="{x + 2}" y="{y + 2}" width="12" height="{ch - 13}" fill="{accent}"/>')
        else:
            parts.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" rx="18" fill="{fill}" stroke="{edge}" stroke-width="2"/>')
            parts.append(f'<rect x="{x}" y="{y + 24}" width="6" height="{ch - 48}" rx="3" fill="{accent}"/>')  # meaning stripe
        if len(keys) == 1 and ">" in keys[0]:
            a, b = keys[0].split(">")
            parts.append(slip_keys(x + cw - 28, y + 26, a, b, c, edge, accent))
        else:
            parts.append(keycaps(x + cw - 28, y + 26, keys, c, edge if danger else c["key_edge"]))
        parts.append(t(x + 32, y + 58, escape(title), 27, c["ink"], 700))
        parts.append(t(x + 32, y + 100, escape(l1), 20, c["muted"]))
        parts.append(t(x + 32, y + 128, escape(l2), 20, c["muted"]))
        if isinstance(num, list):  # side-by-side stats, label underneath
            for j, stat in enumerate(num):
                n, label = stat[0], stat[1]
                col = c["ours"] if len(stat) > 2 and stat[2] == "ours" else accent
                sx = x + 32 + j * 236
                parts.append(t(sx, y + 196, escape(n), 50, col, 800))
                parts.append(t(sx, y + 226, escape(label), 20, c["muted"], 600))
        else:
            parts.append(f'<text x="{x + 32}" y="{y + 212}" font-family="{FONT}" fill="{accent}">'
                         f'<tspan font-size="58" font-weight="800">{escape(num)}</tspan>'
                         f'<tspan font-size="22" font-weight="600" fill="{c["muted"]}">{escape(unit)}</tspan></text>')
    for k, line in enumerate(foot):
        parts.append(t(60, H - 32 - 26 * (len(foot) - 1 - k), escape(line), 18, c["muted"]))
    parts.append("</svg>")
    return "\n".join(parts)


# Adaption scorecard: each Adaption tool, what it did here, the gain we measured, and what it cost.
# Credits from adaption_runs/ledger.jsonl (v4 data: 39 + 9 + 38). Numbers from RESULTS.md 7.1, 7.3 and 8;
# Hinglish from grading the saved v4 and seeds-only answers on the held-out everyday set by language.
# (tool, cost, what line 1, what line 2, gain, gain line 1, gain line 2)
SCORECARD = [
    ("Adaptive Data", "86 credits · 3 runs",
     "Grew 201 hand-written seeds into 3,805", "short reply templates, English + Hinglish",
     "71 → 122", "meant phrase in top 3, of 460 rows", "vs seeds alone (p < 0.0000001)"),
    ("Adaptive Data", "same runs",
     "Our seeds had too little Hinglish for", "the model to learn it at all",
     "0% → 12%", "Hinglish top-3, held-out everyday", "set (context-flip set: 0% → 25%)"),
    ("Grade + Custom Eval", "4 evaluations",
     "Graded the grown data, and judged each", "reply: a plausible 2–7 word AAC answer?",
     "D → B", "Hinglish grade (English D → C);", "plausibility 9.7 → 9.8 at 10× the data"),
    ("AutoScientist", "8 training runs",
     "LoRA on Qwen3.5-4B with the settings", "it chose: rank 32, 5 epochs, 6,000 rows",
     "11% → 35%", "context-flip top-3 vs base (p = 0.007);", "worst slip: 5 of 15 protected, 0 flipped"),
    ("Ledger", "81 entries",
     "Every upload, expansion and training", "run logged with its id and credits",
     "81 logged", "every run id and credit, from the seed", "file to the published adapter"),
]
SCORECARD_NOTES = [
    ("Our part: labels computed in code", "Same phrases without slips or flags:",
     "wrong meaning first, 460 rows", "27 → 2", "ours"),
    ("Honest: what didn't help", "v5, 74 more credits for 2× the rows:",
     "wrong meaning first went back up", "2 → 11", "danger"),
]
SCORECARD_DESC = ("Adaption scorecard. Adaptive Data, 86 credits over 3 runs, grew 201 hand-written seeds into 3,805 "
                  "templates: meant phrase in the top 3 on 122 of 460 rows vs 71 for seeds alone, and Hinglish top-3 "
                  "from 0% to 12% on the held-out everyday set. Data grade English D to C, Hinglish D to B; plausibility "
                  "9.7 to 9.8 at 10 times the data. AutoScientist, 8 training runs: context-flip top-3 11% to 35% vs "
                  "the base model, and 5 of 15 worst-slip messages protected with none flipped. The ledger logs all "
                  "81 Adaption calls. Our code-computed labels cut wrong-meaning-first from 27 to 2. v5, with 74 more "
                  "credits for twice the rows, raised it from 2 to 11.")


def scorecard(c: dict) -> str:
    W, x0, y0, rw, rh, gap = 1200, 60, 140, 1080, 112, 14
    notes_y = y0 + len(SCORECARD) * (rh + gap) + 8
    nh = 150
    H = notes_y + nh + 90
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
             f'aria-labelledby="title desc">',
             '<title id="title">EyeMeanIt: the Adaption scorecard</title>',
             f'<desc id="desc">{escape(SCORECARD_DESC)}</desc>',
             f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="28" fill="{c["panel"]}" stroke="{c["panel_edge"]}" stroke-width="2"/>',
             t(60, 72, "ADAPTION SCORECARD · WHAT EACH TOOL BOUGHT US", 20, c["muted"], 700, spacing=3)]
    for x, label in ((x0 + 32, "TOOL · COST"), (x0 + 330, "WHAT IT DID"), (x0 + 720, "MEASURED GAIN")):
        parts.append(t(x, 118, label, 15, c["muted"], 700, spacing=2))
    for i, (tool, cost, w1, w2, gain, g1, g2) in enumerate(SCORECARD):
        y = y0 + i * (rh + gap)
        parts.append(f'<rect x="{x0}" y="{y}" width="{rw}" height="{rh}" rx="16" fill="{c["card"]}" stroke="{c["card_edge"]}" stroke-width="2"/>')
        parts.append(f'<rect x="{x0}" y="{y + 20}" width="6" height="{rh - 40}" rx="3" fill="{c["ours"]}"/>')
        parts.append(t(x0 + 32, y + 50, escape(tool), 24 if len(tool) < 20 else 21, c["ink"], 700))
        parts.append(t(x0 + 32, y + 82, escape(cost), 18, c["ours"], 700))
        parts.append(t(x0 + 330, y + 50, escape(w1), 18, c["muted"]))
        parts.append(t(x0 + 330, y + 76, escape(w2), 18, c["muted"]))
        parts.append(t(x0 + 720, y + 52, escape(gain), 38, c["ours"], 800))
        parts.append(t(x0 + 720, y + 78, escape(g1), 16, c["muted"], 600))
        parts.append(t(x0 + 720, y + 99, escape(g2), 16, c["muted"], 600))
    for j, (title, l1, l2, num, meaning) in enumerate(SCORECARD_NOTES):
        x = x0 + j * (530 + 20)
        danger = meaning == "danger"
        accent = c["danger"] if danger else c["ours"]
        parts.append(f'<rect x="{x}" y="{notes_y}" width="530" height="{nh}" rx="16" '
                     f'fill="{c["danger_card"] if danger else c["card"]}" stroke="{c["danger_edge"] if danger else c["card_edge"]}" stroke-width="2"/>')
        parts.append(f'<rect x="{x}" y="{notes_y + 20}" width="6" height="{nh - 40}" rx="3" fill="{accent}"/>')
        parts.append(t(x + 32, notes_y + 44, escape(title), 21, c["ink"], 700))
        parts.append(t(x + 32, notes_y + 76, escape(l1), 17, c["muted"]))
        parts.append(t(x + 32, notes_y + 100, escape(l2), 17, c["muted"]))
        parts.append(t(x + 32, notes_y + 135, escape(num), 30, accent, 800))
    parts.append(t(60, H - 52, escape("EyeMeanIt v4. 460 rows = all five test sets pooled; worst slip = development set; the rest held out. "
                                      "Exact McNemar tests."), 16, c["muted"]))
    parts.append(t(60, H - 26, escape("Credits from our Adaption ledger (adaption_runs/ledger.jsonl). "
                                      "Full tables: RESULTS.md sections 7–8."), 16, c["muted"]))
    parts.append("</svg>")
    return "\n".join(parts)


def stack(c: dict) -> str:
    W, h, gap, row_gap, x0, y0 = 1200, 44, 12, 14, 30, 24
    rows, x, y = [], x0, y0
    char_l, char_v = 12.2, 11.4  # approx widths of 17px caps (label spaced, bold value)
    for label, value in STACK:
        wl, wv = 26 + len(label) * char_l, 28 + len(value) * char_v
        if x + wl + wv > W - x0:
            x, y = x0, y + h + row_gap
        rows.append(f'<rect x="{x}" y="{y}" width="{wl + wv}" height="{h}" rx="8" fill="{c["badge_value"]}"/>'
                    f'<path d="M{x + 8},{y} H{x + wl} V{y + h} H{x + 8} A8,8 0 0 1 {x},{y + h - 8} V{y + 8} '
                    f'A8,8 0 0 1 {x + 8},{y} Z" fill="{c["badge_label"]}"/>'
                    + t(x + wl / 2, y + 28, escape(label), 17, c["badge_label_ink"], 600, anchor="middle", spacing=1)
                    + t(x + wl + wv / 2, y + 28, escape(value), 17, "#ffffff", 800, anchor="middle", spacing=0.5))
        x += wl + wv + gap
    H = y + h + y0
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
                      f'aria-labelledby="stitle">',
                      '<title id="stitle">Tech stack: ' + escape(", ".join(f"{l} {v}" for l, v in STACK)) + "</title>",
                      *rows, "</svg>"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, c in THEMES.items():
        (OUT / f"highlights-{name}.svg").write_text(highlights(c), encoding="utf-8")
        (OUT / f"stack-{name}.svg").write_text(stack(c), encoding="utf-8")
        (OUT / f"adaption-{name}.svg").write_text(scorecard(c), encoding="utf-8")
        pb = OUT.parent / "playbook"
        pb.mkdir(exist_ok=True)
        if name == "light":  # brutalist set for PLAYBOOK.md (one theme: it is a poster-like panel)
            for kind, cards, head, ttl, foot in (
                    ("recipe", PLAYBOOK_RECIPE, "THE RECIPE IN SIX STEPS", "EyeMeanIt playbook: the recipe in six steps",
                     ("Numbers from the v4 build (Dec 1), the final model. Each step is one script; the commands are in the playbook.",)),
                    ("lessons", PLAYBOOK_LESSONS, "WHAT WENT WRONG, AND THE FIX", "EyeMeanIt playbook: what went wrong, and the fix",
                     ("Fit = training candidates within 2 slips of the typed letters. Needless asks: v2 on the 100-row",
                      "development set, without and with the letter check. 5, 6: v5 and v4 + preference vs v4, all five test sets."))):
                (pb / f"{kind}-brutal.svg").write_text(highlights(BRUTAL, cards, head, ttl, ttl, foot), encoding="utf-8")
        (pb / f"recipe-{name}.svg").write_text(highlights(
            c, PLAYBOOK_RECIPE, "THE RECIPE IN SIX STEPS", "EyeMeanIt playbook: the recipe in six steps",
            "Six steps: write 201 seed templates by hand; grow them about 19x with Adaptive Data and filter in code; "
            "compute every label in code; lock 640 held-out test rows that never go to Adaption; train with "
            "AutoScientist, about an hour per run; grade every system with one grader.",
            ("Numbers from the v4 build (Dec 1), the final model. Each step is one script; the commands are in the playbook.",)),
            encoding="utf-8")
        (pb / f"lessons-{name}.svg").write_text(highlights(
            c, PLAYBOOK_LESSONS, "WHAT WENT WRONG, AND THE FIX", "EyeMeanIt playbook: what went wrong, and the fix",
            "Six lessons: padded answers taught guessing (candidates fitting the letters 82% to 100%); random "
            "order hid the context (meant phrase first 50% to 100%); check the flag in code (needless asks 73% to "
            "13%); read your upload back (0 credits lost); twice the rows made it worse (wrong meaning first 2 to "
            "11); preference tuning backfired (top-3 right 122 to 92 of 460 rows).",
            ("Fit = training candidates within 2 slips of the typed letters. Needless asks: v2 on the 100-row",
             "development set, without and with the letter check. 5, 6: v5 and v4 + preference vs v4, all five test sets.")),
            encoding="utf-8")
        (OUT / f"results-{name}.svg").write_text(
            highlights(c, RESULTS_CARDS, "THE PROBLEM IN NUMBERS · BASE MODELS",
                       "EyeMeanIt results: the base-model problem in numbers", RESULTS_DESC, RESULTS_FOOTNOTE),
            encoding="utf-8")
    for old in ("highlights.svg", "stack.svg"):  # single-theme files from the first draft
        (OUT / old).unlink(missing_ok=True)
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))


if __name__ == "__main__":
    main()
