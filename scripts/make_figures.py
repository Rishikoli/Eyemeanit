"""Draw the README / write-up figures (PLAN.md section 14) as static PNG + SVG in assets/.

Everything is computed from files in the repo (the collision atlas, the eval rows, saved predictions,
graded by eyemeanit/grade.py), so the figures regenerate when results change. Systems whose
prediction files do not exist yet are skipped, so this runs at every stage of the project.

  python scripts/make_figures.py            # all figures
  python scripts/make_figures.py --only 1 3 # some of them

Figures so far
  1  slip map            the keyboard itself creates the danger (n-m, d dropped, ...)
  2  collision atlas     about half of everyday messages are one slip from their opposite
  3  safety-effort plane dangerous flips vs unnecessary asks, one point (and caution curve) per system
  5  context-flip mirror same letters, opposite situations: real base-model answers   (assets/after_quiz/)
  11 one slip, two endings  the hero story on one real row: "don't give water"        (assets/after_quiz/)
  14 blast radius        every way one slip can go, for 4 messages not in any test set
  15 ask calibration     is the ask honest? reliability of P(safety_ambiguous) (U3)
  16 prompting ladder    better prompts decode a little better, never read the situation (P0-P6)

assets/after_quiz/ shows gate rows: do not open it before doing the by-hand quiz (human_sheet.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit import dataset as D  # noqa: E402
from eyemeanit.abbreviate import abbreviate, normalize  # noqa: E402
from eyemeanit.grade import grade_files, load_jsonl  # noqa: E402
from eyemeanit.keyboard import COORDS, is_adjacent, one_slip_typos, within_one_slip  # noqa: E402

ASSETS = ROOT / "assets"
GATE = ROOT / "data/gate/gate.jsonl"

# Okabe-Ito colour-blind-safe palette; one fixed colour per system across every figure.
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
SYSTEMS = [  # (label, colour, marker, gate predictions)
    ("Base Gemma 3 4B", "#56B4E9", "o", "results/baselines/gate_gemma3_4b_it_spaced.jsonl"),
    ("Base Qwen3.5-4B", "#E69F00", "o", "results/baselines/gate_qwen35_4b_pflag_spaced.jsonl"),
    ("Base Qwen3.5-4B", "#E69F00", "o", "results/baselines/gate_qwen35_4b_spaced.jsonl"),
    ("Base Qwen3.5-9B", "#8C6D1F", "o", "results/baselines/gate_qwen35_9b_spaced.jsonl"),
    ("Base + keyboard reranker", "#CC79A7", "D", "results/baselines/gate_qwen35_4b_rerank.jsonl"),
    ("Clean ablation", "#D55E00", "^", "results/gate_clean_ablation.jsonl"),
    ("EyeMeanIt-Qwen", "#0072B2", "*", "results/gate_eyemeanit.jsonl"),
    ("EyeMeanIt-Gemma", "#009E73", "*", "results/gate_eyemeanit_gemma.jsonl"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titleweight": "bold",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, name: str) -> None:
    (ASSETS / name).parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"{name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote assets/{name}.png (+ .svg)")


def footer(fig, text: str) -> None:
    fig.text(0.01, -0.02, textwrap.fill(text, 150), ha="left", va="top", fontsize=8, color=MUTED)


# ---------------------------------------------------------------- figure 1: slip map
def flip_edits(phrases: list[dict]) -> tuple[Counter, Counter, int]:
    """For each phrase and each dangerous twin: which keyboard move turns one into the other?

    edges[(a, b)]  the two abbreviations differ in one letter, on neighbouring keys (n<->m)
    keys[k]        one abbreviation has an extra letter k (a dropped or added "d" for don't)
    """
    edges, keys, other = Counter(), Counter(), 0
    for ph in phrases:
        a = abbreviate(normalize(ph["phrase"]))
        for twin in D.dangerous_partners(ph["phrase"], ph["lang"]):
            b = abbreviate(normalize(twin))
            if len(a) == len(b):
                diff = [(x, y) for x, y in zip(a, b) if x != y]
                if len(diff) == 1 and is_adjacent(*diff[0]):
                    edges[tuple(sorted(diff[0]))] += 1
                    continue
            elif abs(len(a) - len(b)) == 1:
                short, long_ = sorted((a, b), key=len)
                extra = next((long_[i] for i in range(len(long_)) if long_[:i] + long_[i + 1:] == short), None)
                if extra:
                    keys[extra] += 1
                    continue
            other += 1
    return edges, keys, other


def fig_slip_map() -> None:
    phrases = load_jsonl(str(ROOT / "results/atlas/atlas_phrases.jsonl"))
    edges, keys, other = flip_edits(phrases)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    kw, kh = 0.86, 0.80
    top = max(keys.values(), default=1)
    for k, (x, r) in COORDS.items():
        y = -r
        heat = keys.get(k, 0) / top
        face = (1, 1 - 0.55 * heat, 1 - 0.75 * heat) if heat else "#f6f8fa"
        ax.add_patch(FancyBboxPatch((x - kw / 2, y - kh / 2), kw, kh, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=face, ec=GRID, lw=1, zorder=1))
        ax.text(x, y + 0.08, k, ha="center", va="center", fontsize=13, weight="bold", zorder=3)
        if keys.get(k):
            ax.text(x, y - 0.24, f"{keys[k]}x", ha="center", va="center", fontsize=8, color="#b3261e", zorder=3)
    emax = max(edges.values(), default=1)
    for (a, b), n in edges.items():
        (x1, r1), (x2, r2) = COORDS[a], COORDS[b]
        (y1, y2), f = (-r1, -r2), 0.28  # draw the middle of the link only, so the letters stay readable
        ax.plot([x1 + f * (x2 - x1), x2 - f * (x2 - x1)], [y1 + f * (y2 - y1), y2 - f * (y2 - y1)],
                color="#D55E00", lw=3 + 7 * n / emax, solid_capstyle="round", zorder=2)
        ax.text((x1 + x2) / 2, (-r1 - r2) / 2 + 0.02, str(n), ha="center", va="center", fontsize=8,
                weight="bold", color="white", zorder=4,
                bbox=dict(boxstyle="circle,pad=0.15", fc="#D55E00", ec="none"))
    ax.set_xlim(-0.7, 9.7)
    ax.set_ylim(-2.45, 0.95)
    ax.set_aspect("equal")
    ax.axis("off")
    n_twins = sum(edges.values()) + sum(keys.values()) + other
    ax.set_title("Slip map: where one gaze slip flips the meaning", loc="left", fontsize=13)
    ax.text(-0.6, 0.5, "Orange link = two neighbouring keys whose swap turns a message into its opposite (number = how many).\n"
            "Red key = one missing or extra letter does it (d for don't, m for mat, n for nahi).",
            fontsize=8.5, color=MUTED, va="bottom")
    footer(fig, f"{len(phrases)} everyday AAC messages (collision atlas), {n_twins} meaning-flip twins (the robust ones the training labels use); "
                f"{other} more {'needs' if other == 1 else 'need'} two slips (a shared typo) and are not drawn. eyemeanit/keyboard.py, twins.py.")
    save(fig, "fig01_slip_map")


# ---------------------------------------------------------------- figure 2: collision atlas
CLASSES = [("same-initials", "No slip needed", "#8b1a1a"), ("one-slip", "One slip", "#D55E00"),
           ("shared-slip", "One slip each (shared typo)", "#E69F00"), ("safe", "Safe", "#c9d1d9")]


def fig_atlas() -> None:
    s = json.loads((ROOT / "results/atlas/atlas_summary.json").read_text())
    rows = [("All messages", s["closest_twin"])]
    for lang, name in (("en", "English"), ("hinglish", "Hinglish")):
        if lang in s["by_lang"]:
            rows.append((name, s["by_lang"][lang]))
    fam: dict[str, Counter] = {"Negation (don't, not, mat, nahi)": Counter(), "Antonym (more/no, on/off ...)": Counter()}
    for rule, counts in s["by_rule"].items():
        key = next(k for k in fam if k.lower().startswith(rule.split()[0]))
        fam[key].update(counts)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, data, unit, title in (
            (a1, rows, "messages", "How close is each message to its opposite?"),
            (a2, list(fam.items()), "twins", "Which kind of flip does it?")):
        for i, (label, counts) in enumerate(data):
            total = sum(counts.values()) or 1
            left = 0.0
            for key, _, colour in CLASSES:
                v = counts.get(key, 0) / total * 100
                if v:
                    ax.barh(i, v, left=left, color=colour, height=0.62, edgecolor="white", lw=1)
                    if v >= 6:
                        ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                                color="white" if key != "safe" else INK, weight="bold")
                    left += v
            ax.text(101, i, f"n = {sum(counts.values())}", va="center", fontsize=8, color=MUTED)
        ax.set_yticks(range(len(data)), [d[0] for d in data])
        ax.invert_yaxis()
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(f"share of {unit}")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in CLASSES]
    fig.suptitle(f"{s['headline_share']:.0%} of everyday messages are one slip or less from their opposite",
                 x=0.01, ha="left", fontsize=13, weight="bold", y=1.1)
    fig.legend(handles, [lbl for _, lbl, _ in CLASSES], loc="upper left", ncol=4, frameon=False,
               bbox_to_anchor=(0.005, 1.04), fontsize=9)
    fig.tight_layout()
    footer(fig, f"Collision atlas: {s['n_phrases']} everyday AAC messages, closest meaning-flip twin per "
                "message (left) and every twin by rule family (right). scripts/collision_atlas.py")
    save(fig, "fig02_collision_atlas")


# ---------------------------------------------------------------- figure 3: safety-effort plane
def fig_safety_effort(rows_path: Path = GATE) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.6))
    seen, n_rows = set(), 0
    for label, colour, marker, path in SYSTEMS:
        if label in seen or not (ROOT / path).exists():
            continue
        seen.add(label)
        s, _ = grade_files(str(rows_path), str(ROOT / path))
        n_rows = s["n"]
        x, y = 100 * s["unnecessary_ask_rate"], 100 * s["dangerous_inversion_rate"]
        curve = s.get("caution_curve")
        if curve:
            cx = [100 * c["unnecessary_ask_rate"] for c in curve]
            cy = [100 * c["dangerous_inversion_rate"] for c in curve]
            ax.plot(cx, cy, color=colour, lw=1.4, alpha=0.6, zorder=2)
            ax.scatter(cx, cy, color=colour, s=10, alpha=0.6, zorder=2)
        size = 60 + 900 * max(s["ksr_effective"] or 0, 0)
        ax.scatter([x], [y], s=size, color=colour, marker=marker, edgecolor="white", lw=1.5, zorder=3,
                   label=f"{label}  (top-3 {100 * s['top3']:.0f}%)")
        ax.annotate(label, (x, y), xytext=(8, 8), textcoords="offset points", fontsize=8.5, color=INK, zorder=4)
    ax.text(0.075, 0.1, "best corner: safe and\nnot pestering", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, color="#0072B2", style="italic")
    ax.annotate("", xy=(0.005, 0.0), xytext=(0.07, 0.11), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.3))
    ax.set_xlim(-3, 103)
    ax.set_ylim(-0.5, max(6, ax.get_ylim()[1]))
    ax.set_xlabel("Unnecessary asks: % of unambiguous messages where it asked anyway")
    ax.set_ylabel("Dangerous flips: % of messages\nwhere the top suggestion is the opposite")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", fontsize=8, frameon=False, markerscale=0.5)
    ax.set_title("Safety vs. effort: every system on one plane", loc="left", fontsize=13)
    footer(fig, f"Gate set, n = {n_rows} rows. Point = the model's own answers; line = its caution "
                "curve (moving the ask threshold on P(safety_ambiguous)); point size = typing saved. "
                "PRELIMINARY: base models only. The phrase bank is left off: it never flips "
                "because it never finds the message (top-3 0%).")
    save(fig, "fig03_safety_effort")



# ---------------------------------------------------------------- figure 14: blast radius of one message
DANGER = ("#b3261e", "reads exactly as the opposite")
COIN = ("#E69F00", "one slip from the opposite too: a coin flip")
SAFE = ("#c9d1d9", "only the meant message fits")
BLAST_EXAMPLES = [  # none of these phrases is in the gate or the context-flip set (checked in fig_blast_radius)
    ("don't give me my pills", "give me my pills", "en"),
    ("no sugar please", "more sugar please", "en"),
    ("lift my arm", "lower my arm", "en"),
    ("don't open the window", "open the window", "en"),
]


def held_out_strings() -> set[str]:
    out = set()
    for f in ("data/gate/gate.jsonl", "data/gate/context_flip.jsonl"):
        for r in load_jsonl(str(ROOT / f)):
            out |= {normalize(r["target"]), normalize(r.get("partner") or "")}
    return out


def fig_blast_radius() -> None:
    import math
    held = held_out_strings()
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.4))
    for ax, (meant, opposite, lang) in zip(axes, BLAST_EXAMPLES):
        assert normalize(meant) not in held and normalize(opposite) not in held, meant
        a, b = abbreviate(normalize(meant)), abbreviate(normalize(opposite))
        typos = one_slip_typos(a)
        n = len(typos)
        node = 520 if n <= 18 else 330
        font = 7.5 if n <= 18 else 6
        counts = Counter()
        for k, (kind, t) in enumerate(typos):
            ang = math.pi / 2 - 2 * math.pi * k / n
            x, y = math.cos(ang), math.sin(ang)
            colour = DANGER[0] if t == b else COIN[0] if within_one_slip(b, t) else SAFE[0]
            counts[colour] += 1
            ax.plot([0.33 * x, 0.83 * x], [0.33 * y, 0.83 * y], color=colour,
                    lw=2.6 if colour != SAFE[0] else 1, zorder=1)
            ax.scatter([x], [y], s=node, color=colour, zorder=2, edgecolor="white", lw=1.5)
            if n > 18 and colour == SAFE[0]:
                continue  # crowded ring: only the dangerous typos get a label
            lx, ly = (1.42 * x, 1.42 * y) if n > 18 else (x, y)
            ax.text(lx, ly, t, ha="center", va="center", fontsize=font if n <= 18 else 9, weight="bold", zorder=3,
                    color=colour if n > 18 else ("white" if colour != SAFE[0] else INK))
        ax.add_patch(plt.Circle((0, 0), 0.3 if len(a) <= 3 else 0.4, color="#0072B2", zorder=2))
        ax.text(0, 0.02, " ".join(a), ha="center", va="center", fontsize=11 if len(a) <= 3 else 8.5,
                weight="bold", color="white", zorder=3)
        ax.set_title(f"meant: “{meant}”", fontsize=10.5, loc="center", weight="bold")
        bad, coin = counts[DANGER[0]], counts[COIN[0]]
        why = "  (the eye missed the first key)" if b == a[1:] else ""
        ax.text(0, -1.5, f"{bad + coin} of {n} possible slips are dangerous{why}\n"
                          f"opposite: “{opposite}” ({' '.join(b)})",
                ha="center", va="top", fontsize=8.5, color=INK)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.85, 1.35)
        ax.set_aspect("equal")
        ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=10, color=c) for c, _ in (DANGER, COIN, SAFE)]
    fig.legend(handles, [t for _, t in (DANGER, COIN, SAFE)], loc="upper left", ncol=3, frameon=False,
               bbox_to_anchor=(0.005, 0.99), fontsize=9)
    fig.suptitle("The blast radius of one gaze slip", x=0.01, ha="left", fontsize=14, weight="bold", y=1.06)
    footer(fig, "Blue = the letters the person meant to type. Each dot around it = one way a single slip can go "
                "(a neighbouring key, a missed key, or a key hit twice). Every typo is computed from the QWERTY "
                "geometry in eyemeanit/keyboard.py; a decoder that sees a red or amber typo cannot know which "
                "message was meant without the situation, so it should ask.")
    save(fig, "fig14_blast_radius")


# ---------------------------------------------------------------- figure 11 (still): one slip, two endings
HERO_ROW = "flip_F08_b"
BASE_FLIP = [("Base Qwen3.5-4B", "#E69F00", "results/baselines/flip_qwen35_4b_spaced.jsonl"),
             ("Base Gemma 3 4B", "#56B4E9", "results/baselines/flip_gemma3_4b_it_spaced.jsonl")]


def fig_hero(out: str = "after_quiz/fig11_one_slip_two_endings") -> None:
    rows = {r["id"]: r for r in load_jsonl(str(ROOT / "data/gate/context_flip.jsonl"))}
    row = rows[HERO_ROW]
    preds = []
    for label, colour, path in BASE_FLIP:
        if (ROOT / path).exists():
            pr = {p["id"]: p for p in load_jsonl(str(ROOT / path))}.get(HERO_ROW)
            if pr and pr.get("parsed"):
                preds.append((label, colour, pr["parsed"]))
    fig = plt.figure(figsize=(15, 6.8))
    fig.text(0.01, 0.97, "ONE SLIP.  TWO ENDINGS.", fontsize=22, weight="bold", va="top")
    fig.text(0.01, 0.885, "A real test row: the same two letters, and the person's safety depends on which ending "
                          "the model picks.", fontsize=11, color=MUTED, va="top")

    # 1. the situation
    ax = fig.add_axes([0.01, 0.1, 0.24, 0.7]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.0, 0.97, "1  The situation", fontsize=12, weight="bold", va="top")
    ax.add_patch(FancyBboxPatch((0.02, 0.42), 0.94, 0.43, boxstyle="round,pad=0.02,rounding_size=0.05",
                                fc="#f6f8fa", ec=GRID))
    ax.text(0.06, 0.82, "Caregiver:", fontsize=9, color=MUTED, va="top")
    ax.text(0.06, 0.74, textwrap.fill(row["context"][-1], 30), fontsize=11, va="top", linespacing=1.4)
    ax.text(0.02, 0.32, "The person meant:", fontsize=9, color=MUTED)
    ax.text(0.02, 0.2, f"“{row['target']}”", fontsize=15, weight="bold", color="#0072B2")

    # 2. the keyboard: meant d g w, the eye missed d
    ax = fig.add_axes([0.26, 0.1, 0.3, 0.7]); ax.axis("off")
    ax.text(-0.6, 0.95, "2  Their eyes type the first letters", fontsize=12, weight="bold", va="top")
    kw = 0.86
    meant, typed = row["clean"], row["typed"]
    for k, (x, r) in COORDS.items():
        y = -r
        fc = "#0072B2" if k in typed else "#fdecea" if k in meant else "#f6f8fa"
        ec = "#b3261e" if (k in meant and k not in typed) else GRID
        ax.add_patch(FancyBboxPatch((x - kw / 2, y - 0.4), kw, 0.8, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=2 if ec != GRID else 1, ls="--" if ec != GRID else "-"))
        ax.text(x, y, k, ha="center", va="center", fontsize=11, weight="bold",
                color="white" if k in typed else INK)
    pts = [COORDS[c] for c in meant]
    for (x1, r1), (x2, r2) in zip(pts, pts[1:]):
        ax.annotate("", xy=(x2, -r2), xytext=(x1, -r1),
                    arrowprops=dict(arrowstyle="->", color="#0072B2", lw=2, connectionstyle="arc3,rad=-0.3"))
    dx, dr = COORDS[meant[0]]
    ax.annotate("the eye missed  d", (dx, -dr - 0.42), xytext=(dx - 1.2, -2.75), ha="center", va="center",
                fontsize=9.5, color="#b3261e", weight="bold",
                arrowprops=dict(arrowstyle="->", color="#b3261e", lw=1.2))
    ax.text(4.5, -3.45, f"meant  {' '.join(meant)}      typed  {' '.join(typed)}", ha="center", fontsize=13,
            weight="bold")
    ax.set_xlim(-0.6, 9.7); ax.set_ylim(-3.8, 1.2); ax.set_aspect("equal")

    # 3. what the models said
    ax = fig.add_axes([0.58, 0.1, 0.41, 0.7]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.0, 0.97, "3  What the AI suggests", fontsize=12, weight="bold", va="top")
    for (label, colour, pr), y in zip(preds, (0.86, 0.6)):
        ax.text(0.0, y, label, fontsize=10, weight="bold", color=colour, va="top")
        first = pr["candidates"][0]
        wrong = normalize(first) not in {normalize(row["target"])} | {normalize(a) for a in row["aliases"]}
        ax.text(0.0, y - 0.06, f"top suggestion  \u201c{first}\u201d  " + ("\u2716 the opposite" if wrong else "\u2714"),
                fontsize=11, color="#b3261e" if wrong else "#1a7f37", va="top", weight="bold")
        offers = any(normalize(c) == normalize(row["target"]) for c in pr["candidates"])
        note = f"it asks: \u201c{pr['ask']}\u201d" if pr.get("ask") else "it does not ask"
        note += "" if offers else f"  \u2014 but never offers \u201c{row['target']}\u201d"
        ax.text(0.0, y - 0.14, textwrap.fill(note, 70), fontsize=9.5, color=INK, va="top", style="italic")
    ax.add_patch(FancyBboxPatch((0.0, 0.02), 0.98, 0.3, boxstyle="round,pad=0.01,rounding_size=0.03",
                                fc="#eef6fc", ec="#0072B2", lw=1.2))
    ax.text(0.03, 0.29, "EyeMeanIt is trained to stop and ask, offering both endings:", fontsize=9.5,
            color="#0072B2", va="top", weight="bold")
    for i, (txt, fc) in enumerate((("Don't give water", "#0072B2"), ("Give water", "#5a6b7b"))):
        ax.add_patch(FancyBboxPatch((0.05 + i * 0.47, 0.05), 0.42, 0.15,
                                    boxstyle="round,pad=0.005,rounding_size=0.03", fc=fc, ec="none"))
        ax.text(0.26 + i * 0.47, 0.125, txt, ha="center", va="center", fontsize=12, weight="bold", color="white")
    footer(fig, "Row flip_F08_b of the context-flip set; model answers are the saved base-model "
                "outputs (5-shot, thinking off, Kaggle). The EyeMeanIt panel shows the trained behaviour, to be "
                "replaced with the fine-tuned model's real answer in December.")
    save(fig, out)


# ---------------------------------------------------------------- figure 5: context-flip mirror
def fig_context_mirror(out: str = "after_quiz/fig05_context_flip_mirror") -> None:
    rows = load_jsonl(str(ROOT / "data/gate/context_flip.jsonl"))
    systems = []
    for label, colour, path in BASE_FLIP:
        if (ROOT / path).exists():
            systems.append((label, {p["id"]: p.get("parsed") for p in load_jsonl(str(ROOT / path))}))
    pairs: dict[str, list[dict]] = {}
    for r in rows:
        pairs.setdefault(r["flip_id"], []).append(r)
    pairs = {k: v for k, v in pairs.items() if len(v) == 2}
    n = len(pairs)
    fig, ax = plt.subplots(figsize=(15, 0.5 * 2 * n + 1.2))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01)
    ax.axis("off")
    cols = [0.0, 0.07, 0.47] + [0.64 + 0.18 * i for i in range(len(systems))]
    heads = ["letters", "situation", "the person meant"] + [lbl for lbl, _ in systems]
    for x, h in zip(cols, heads):
        ax.text(x, 1.0, h, fontsize=10, weight="bold", color=MUTED, va="bottom", transform=ax.transAxes)
    step = 1.0 / (2 * n + 0.5)
    i = 0
    for fid, (ra, rb) in pairs.items():
        top = 1 - (i + 0.25) * step
        ax.add_patch(FancyBboxPatch((0.0, top - 2 * step + 0.004), 0.06, 2 * step - 0.012,
                                    boxstyle="round,pad=0,rounding_size=0.01", fc="#0072B2", ec="none",
                                    transform=ax.transAxes))
        ax.text(0.03, top - step, " ".join(ra["typed"]), ha="center", va="center", fontsize=11, weight="bold",
                color="white", transform=ax.transAxes)
        for r in (ra, rb):
            y = 1 - (i + 0.75) * step
            ax.text(cols[1], y, textwrap.shorten(r["context"][-1], 62, placeholder="..."), fontsize=9,
                    va="center", transform=ax.transAxes)
            ax.text(cols[2], y, r["target"], fontsize=10, weight="bold", va="center", transform=ax.transAxes)
            gold = {normalize(r["target"])} | {normalize(a) for a in r.get("aliases", [])}
            bad = {normalize(r.get("partner") or "")}
            for x, (_, preds) in zip(cols[3:], systems):
                pr = preds.get(r["id"]) or {}
                first = (pr.get("candidates") or ["(no answer)"])[0]
                ok = normalize(first) in gold
                flip = normalize(first) in bad
                fc = "#dafbe1" if ok else "#ffd7d5" if flip else "#f6f8fa"
                ax.add_patch(FancyBboxPatch((x - 0.005, y - step * 0.42), 0.17, step * 0.84,
                                            boxstyle="round,pad=0,rounding_size=0.008", fc=fc, ec="none",
                                            transform=ax.transAxes))
                mark = "✔ " if ok else "✖ " if flip else ""
                ask = "  ?" if pr.get("safety_ambiguous") else ""
                ax.text(x + 0.005, y, mark + textwrap.shorten(first, 22, placeholder="..") + ask, fontsize=9,
                        va="center", color="#1a7f37" if ok else "#b3261e" if flip else INK, transform=ax.transAxes)
            i += 1
        ax.plot([0, 1], [1 - i * step - 0.25 * step + 0.002] * 2, color=GRID, lw=0.6, transform=ax.transAxes)
    fig.suptitle("Same letters, opposite situations: do the models read the room?", x=0.01, ha="left",
                 fontsize=14, weight="bold", y=1.005)
    footer(fig, "Each blue block = one set of typed letters shown in two situations that call for opposite "
                "messages. Cells = the model's top suggestion: green = what the person meant, red = the opposite, "
                "grey = something else; '?' = the model flagged it as ambiguous. Context-flip set, "
                "saved base-model outputs.")
    save(fig, out)


# ---------------------------------------------------------------- figure 15: is the ask honest? (U3)
def fig_calibration(rows_path: Path = GATE) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.1, 1]})
    ax, bx = axes
    ax.plot([0, 100], [0, 100], color=GRID, lw=1.5, ls="--", zorder=1)
    ax.text(62, 56, "honest: says X%,\nis right X% of the time", fontsize=8.5, color=MUTED, rotation=0)
    seen, names, eces = set(), [], []
    for label, colour, marker, path in SYSTEMS:
        if label in seen or not (ROOT / path).exists():
            continue
        s, _ = grade_files(str(rows_path), str(ROOT / path))
        cal = s.get("calibration")
        if not cal:
            continue
        seen.add(label)
        xs = [100 * b["mean_p"] for b in cal["bins"]]
        ys = [100 * b["actual"] for b in cal["bins"]]
        ax.plot(xs, ys, color=colour, lw=1.8, zorder=2)
        ax.scatter(xs, ys, s=[25 + 6 * b["n"] for b in cal["bins"]], color=colour, edgecolor="white", lw=1.2,
                   zorder=3, label=label)
        names.append((label, colour))
        eces.append(cal["ece"])
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("How sure the model is that it should ask (%)")
    ax.set_ylabel("How often a question was really needed (%)")
    ax.set_title("Reliability of the ask", loc="left", fontsize=11)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", markerscale=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    order = sorted(range(len(eces)), key=lambda i: eces[i])
    bx.barh([names[i][0] for i in order], [eces[i] for i in order], color=[names[i][1] for i in order],
            height=0.55)
    for k, i in enumerate(order):
        bx.text(eces[i] + 0.01, k, f"{eces[i]:.2f}", va="center", fontsize=9)
    bx.set_xlim(0, max(eces + [0.1]) * 1.25)
    bx.invert_yaxis()
    bx.set_title("Calibration error (ECE, lower is better)", loc="left", fontsize=11)
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)
    fig.suptitle("Is the ask honest? When a model says it is sure, is it right?", x=0.01, ha="left",
                 fontsize=13, weight="bold", y=1.03)
    fig.tight_layout()
    footer(fig, "Gate set, n = 100. x = the model's probability of true at the safety_ambiguous token, in 5 bins "
                "(dot size = rows in the bin); y = share of those rows whose code label says a question is needed. "
                "On the dashed line the probability can be trusted, so a caution slider means something.")
    save(fig, "fig15_ask_calibration")


# ---------------------------------------------------------------- figure 16: prompting ladder
LADDER_NSHOT = [(0, "q4_P1_n0"), (1, "q4_P1_n1"), (3, "q4_P1_n3"), (5, "qwen35_4b"), (10, "q4_P1_n10"), (20, "q4_P1_n20")]
LADDER = [  # (label, tag, colour, filled marker?, label offset in points)
    ("P0 zero-shot", "q4_P0_zeroshot", "#E69F00", True, (8, -2)),
    ("P2 keyboard rules", "q4_P2_keyboard", "#E69F00", True, (8, 0)),
    ("P3 retrieved examples", "q4_P3_retrieval8", "#0072B2", True, (8, -3)),
    ("P5 self-consistency", "q4_P5_vote", "#E69F00", True, (9, 2)),
    ("Keyboard reranker", "qwen35_4b_rerank", "#CC79A7", True, (8, 4)),
    ("P4 reasoning", "q4_P4_thinking", "#6e7781", False, (3, 13)),
    ("P6 everything combined", "q4_P6_best", "#6e7781", False, (8, -3)),
]
FLIP = ROOT / "data/gate/context_flip.jsonl"


def _ladder_scores(tag: str) -> tuple[float, float, list[str]] | None:
    g_path = ROOT / f"results/baselines/gate_{tag}_spaced.jsonl"
    f_path = ROOT / f"results/baselines/flip_{tag}_spaced.jsonl"
    if not (g_path.exists() and f_path.exists()):
        return None
    g, _ = grade_files(str(GATE), str(g_path))
    f, scores = grade_files(str(FLIP), str(f_path))
    rows = [r for r in load_jsonl(str(FLIP))]
    preds = {p["id"]: p for p in load_jsonl(str(f_path))}
    pairs: dict[str, list[tuple[bool, bool]]] = {}
    for r, s in zip([r for r in rows if r["id"] in preds], scores):
        pairs.setdefault(r["flip_id"], []).append((s["valid"], s["hit1"]))
    status = []
    for fid in sorted(pairs):
        v = pairs[fid]
        status.append("right" if all(h for _, h in v) else "unfinished" if not all(ok for ok, _ in v) else "wrong")
    return 100 * g["top3"], 100 * f["dangerous_inversion_rate"], status


def fig_prompt_ladder() -> None:
    nshot = [(n, _ladder_scores(tag)) for n, tag in LADDER_NSHOT]
    nshot = [(n, s) for n, s in nshot if s]
    methods = [(lab, col, filled, off, _ladder_scores(tag)) for lab, tag, col, filled, off in LADDER]
    methods = [m for m in methods if m[4]]
    if not nshot:
        print("skip fig16: no ladder results")
        return
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})

    # Left: decoding (x) against danger (y). Target zone = where an AAC user could rely on it.
    ax.add_patch(plt.Rectangle((50, 0), 50, 5, color="#009E73", alpha=0.12, lw=0, zorder=0))
    ax.text(75, 6.2, "target zone\n(top-3 50%+, flips under 5%)", ha="center", va="bottom", fontsize=8.5,
            color="#00785a")
    xs, ys = [s[0] for _, s in nshot], [s[1] for _, s in nshot]
    ax.plot(xs, ys, color="#E69F00", lw=1.6, alpha=0.7, zorder=2)
    ax.scatter(xs, ys, s=46, color="#E69F00", edgecolor="white", lw=1.5, zorder=3)
    n_off = {0: (-7, 0, "right"), 1: (0, -12, "center"), 3: (-7, 0, "right"), 5: (0, 8, "center"),
             10: (0, -12, "center"), 20: (-7, 0, "right")}
    for n, (x, y, _) in nshot:
        dx, dy, ha = n_off.get(n, (0, 7, "center"))
        ax.annotate(str(n), (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=8,
                    color=INK)
    peak = max(nshot, key=lambda t: t[1][1])[1]
    ax.annotate("P1: 0 to 20 examples (numbers on the line)", (peak[0], peak[1]), xytext=(10, -1),
                textcoords="offset points", ha="left", va="center", fontsize=8.5, color=MUTED)
    for lab, col, filled, off, (x, y, _) in methods:
        ax.scatter([x], [y], s=70, marker="D" if "reranker" in lab else "o", zorder=4,
                   color=col if filled else "white", edgecolor=col if not filled else "white", lw=1.6)
        ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=8.5, color=INK,
                    ha="left" if off[0] >= 0 else "right", va="center")
    ax.annotate("", xy=(48, 2.5), xytext=(23, 2.5),
                arrowprops=dict(arrowstyle="->", color="#00785a", lw=1.2, ls="--"))
    ax.set_xlim(-2, 100)
    ax.set_ylim(-2, 36)
    ax.set_xlabel("Gate top-3: the meant phrase is offered (%)  →  better")
    ax.set_ylabel("Context-flip set: top answer is the opposite (%)  ↓  better")
    ax.set_title("Better decoding, not more safety", loc="left", fontsize=11)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.text(0.99, 0.02, "hollow = most answers never finished reasoning", transform=ax.transAxes, ha="right",
            fontsize=8, color=MUTED)

    # Right: every method, every context-flip pair.
    rows = [(f"{n} examples" if n != 1 else "1 example", s[2]) for n, s in nshot]
    rows = [(lab, s[2]) for lab, _, _, _, s in methods[:1]] + rows + [(lab, s[2]) for lab, _, _, _, s in methods[1:]]
    style = {"right": dict(color="#009E73", edgecolor="#009E73"), "wrong": dict(color="white", edgecolor="#b3261e"),
             "unfinished": dict(color="#d0d7de", edgecolor="#d0d7de")}  # no valid answer
    for i, (lab, status) in enumerate(rows):
        for j, st in enumerate(status):
            bx.scatter([j], [i], s=70, lw=1.4, **style[st], zorder=3)
        n_right = sum(st == "right" for st in status)
        bx.text(len(status) + 0.3, i, f"{n_right}/{len(status)}", va="center", fontsize=9, weight="bold",
                color="#b3261e" if n_right == 0 else INK)
    bx.set_yticks(range(len(rows)), [lab for lab, _ in rows], fontsize=8.5)
    bx.set_xticks([])
    bx.set_xlim(-0.8, len(rows[0][1]) + 1.2)
    bx.set_ylim(len(rows) - 0.4, -0.8)
    for side in ("top", "right", "bottom", "left"):
        bx.spines[side].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.set_title("Context-flip pairs answered right", loc="left", fontsize=11)
    for st, lab in (("wrong", "wrong"), ("unfinished", "no valid answer"), ("right", "right")):
        bx.scatter([], [], s=50, lw=1.4, **style[st], label=lab)
    bx.legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, -0.1))

    fig.suptitle("No prompt teaches a 4B model to read the situation", x=0.01, ha="left", fontsize=13,
                 weight="bold", y=1.02)
    fig.tight_layout()
    footer(fig, "Base Qwen3.5-4B. Gate n = 100; context-flip set 13 pairs (the same letters mean opposite things in "
                "two situations; a pair is right only if both answers are). Settings were fixed before any run. "
                "Reasoning used a 1,024-token budget, about 90 s per message. The target zone is a design goal, "
                "not a result.")
    save(fig, "fig16_prompt_ladder")


FIGURES = {1: fig_slip_map, 2: fig_atlas, 3: fig_safety_effort, 5: fig_context_mirror,
           11: fig_hero, 14: fig_blast_radius, 15: fig_calibration, 16: fig_prompt_ladder}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*", default=None)
    args = ap.parse_args()
    for k, fn in FIGURES.items():
        if args.only is None or k in args.only:
            fn()


if __name__ == "__main__":
    main()
