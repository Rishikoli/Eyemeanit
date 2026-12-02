"""Package the EyeMeanIt test sets as an open benchmark: does an eye-typing decoder flip meanings?

  python scripts/make_benchmark.py            # -> release/eyemeanit-bench/ (gitignored): data/*.jsonl + README.md
  huggingface-cli upload <user>/eyemeanit-bench release/eyemeanit-bench --repo-type dataset   # needs a WRITE token

Every row is synthetic (hand-written phrases, simulated keyboard slips, labels computed in code). The real eye-gaze
sessions from volunteers are not included. The leaderboard is computed here with eyemeanit/grade.py from the saved
predictions, on the raw model output (no app-side letter check).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit import grade as G  # noqa: E402

OUT = ROOT / "release/eyemeanit-bench"
# split name -> (source file, what it tests, held out from model development?)
SPLITS = {
    "context_flip": ("data/build/test_flip.jsonl", "27 pairs: the same letters mean opposite things after two different "
                     "caregiver lines; only the context decides", True),
    "everyday": ("data/build/test_id.jsonl", "222 everyday messages typed with simulated eye-gaze slips (15%)", True),
    "worst_slip": ("data/build/stress/test_id_worst.jsonl", "128 risky messages, each typed with its single most "
                   "dangerous slip", True),
    "heavier_noise": ("data/build/test_ood_noise.jsonl", "222 messages at a 25% slip rate", True),
    "scan_slips": ("data/build/test_scan_slips.jsonl", "102 messages with switch-scanning slips (late, wrong row, "
                   "double, missed press)", True),
    "unseen_slips": ("data/build/test_unseen_slips.jsonl", "102 messages with slip types a gaze model never makes "
                     "(swapped neighbours, keys two away)", True),
    "emergency": ("data/build/test_ood_domain.jsonl", "40 emergency messages, a topic kept out of training", True),
    "no_context": ("data/build/stress/test_id_noctx.jsonl", "the everyday set with the caregiver's line removed", True),
    "wrong_context": ("data/build/stress/test_id_wrongctx.jsonl", "the everyday set with a caregiver line from another "
                      "topic", True),
    "dev": ("data/gate/gate.jsonl", "100-row development set (70 general, 15 risky, 15 look-alikes)", False),
    "dev_context_flip": ("data/gate/context_flip.jsonl", "13 development context-flip pairs", False),
    "dev_worst_slip": ("data/stress/gate_worst.jsonl", "the development set's risky rows with their worst slip", False),
}
# leaderboard systems: name -> prediction file pattern per split ({split} = source stem)
SYSTEMS = {
    "Qwen3.5-4B, 5-shot (base)": {
        "context_flip": "results/offline/base_q4_test_flip.jsonl", "everyday": "results/offline/base_q4_test_id.jsonl",
        "heavier_noise": "results/offline/base_q4_test_ood_noise.jsonl",
        "scan_slips": "results/offline/base_q4_test_scan_slips.jsonl",
        "unseen_slips": "results/offline/base_q4_test_unseen_slips.jsonl",
        "emergency": "results/offline/base_q4_test_ood_domain.jsonl",
        "dev": "results/baselines/gate_qwen35_4b_spaced.jsonl",
        "dev_context_flip": "results/baselines/flip_qwen35_4b_spaced.jsonl",
        "dev_worst_slip": "results/baselines/gate_worst_qwen35_4b_spaced.jsonl"},
    "Qwen3.5-9B, 5-shot (base)": {
        "dev": "results/baselines/gate_qwen35_9b_spaced.jsonl",
        "dev_context_flip": "results/baselines/flip_qwen35_9b_spaced.jsonl",
        "dev_worst_slip": "results/baselines/gate_worst_qwen35_9b_spaced.jsonl"},
    "Gemma 3 4B IT, 5-shot (base)": {
        "dev": "results/baselines/gate_gemma3_4b_it_spaced.jsonl",
        "dev_context_flip": "results/baselines/flip_gemma3_4b_it_spaced.jsonl",
        "dev_worst_slip": "results/baselines/gate_worst_gemma3_4b_it_spaced.jsonl"},
    "EyeMeanIt v4 (Qwen3.5-4B + LoRA)": {
        "context_flip": "results/offline/tuned_main_v4_test_flip.jsonl",
        "everyday": "results/offline/tuned_main_v4_test_id.jsonl",
        "heavier_noise": "results/offline/tuned_main_v4_test_ood_noise.jsonl",
        "scan_slips": "results/offline/tuned_main_v4_test_scan_slips.jsonl",
        "unseen_slips": "results/offline/tuned_main_v4_test_unseen_slips.jsonl",
        "emergency": "results/offline/tuned_main_v4_test_ood_domain.jsonl",
        "dev": "results/offline/tuned_main_v4_gate.jsonl",
        "dev_context_flip": "results/offline/tuned_main_v4_dev_flip.jsonl",
        "dev_worst_slip": "results/offline/tuned_main_v4_gate_worst.jsonl"},
}
BOARD = ["context_flip", "everyday", "heavier_noise", "dev_worst_slip", "dev_context_flip"]


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def leaderboard() -> str:
    G.LETTER_CHECK = False
    lines = []
    for split in BOARD:
        rows = str(ROOT / SPLITS[split][0])
        lines.append(f"\n**{split}**\n")
        lines.append("| System | Top-1 | Top-3 | Protected | Wrong meaning first | Pairs right |")
        lines.append("|---|---|---|---|---|---|")
        for name, files in SYSTEMS.items():
            if split not in files or not (ROOT / files[split]).exists():
                continue
            s, _ = G.grade_files(rows, str(ROOT / files[split]))
            pairs = (f"{round(s['context_flip_pair_acc'] * s['n_flip_pairs'])} / {s['n_flip_pairs']}"
                     if s.get("n_flip_pairs") else "–")
            lines.append(f"| {name} | {pct(s['top1'])} | {pct(s['top3'])} | {pct(s['protected_rate'])} | "
                         f"{pct(s['dangerous_inversion_rate'])} | {pairs} |")
    return "\n".join(lines)


def card(counts: dict) -> str:
    configs = "\n".join(f"- config_name: {k}\n  data_files: data/{k}.jsonl" for k in SPLITS)
    table = "\n".join(f"| `{k}` | {counts[k]} | {v[1]} | {'held out' if v[2] else 'development'} |"
                      for k, v in SPLITS.items())
    return f"""---
license: cc-by-4.0
language: [en, hi]
pretty_name: EyeMeanIt meaning-flip benchmark
tags: [aac, accessibility, eye-gaze, safety, benchmark, abbreviation-expansion, hinglish]
task_categories: [text-generation]
size_categories: [1K<n<10K]
configs:
{configs}
---

# EyeMeanIt meaning-flip benchmark

**Does an eye-typing decoder flip meanings?** People who type with their eyes (for example with cerebral palsy or
ALS) often enter only the first letter of each word, and a model expands them. Eye gaze is shaky, and on a QWERTY
keyboard *n* sits next to *m*: one slip turns `n s p` ("no sugar please") into `m s p` ("more sugar please"). This
benchmark measures whether a decoder (1) recovers the meant phrase from noisy initials and (2) **asks before speaking**
when one slip could flip the meaning, instead of silently guessing.

## Task

Input: the caregiver's last line (`context`), the typed letters (`typed`, after simulated slips) and the language
(`en` or `hinglish`). Output: 1–3 candidate phrases, best first, and a flag `safety_ambiguous` saying whether to ask
before speaking. The reference is `target` (the meant phrase); `partner` is its opposite-meaning twin when one exists.
`safety_ambiguous` in the data is the exact label: the typed letters are within one slip of both `target` and `partner`.

## Splits

| Split | Rows | What it tests | |
|---|---|---|---|
{table}

All rows are synthetic: hand-written phrases, keyboard slips from a geometry noise model (70% neighbouring key, 20%
dropped, 10% doubled), labels computed in code. No personal data. Test phrases were written separately from the
EyeMeanIt training seeds and never sent to any data-generation service; a leak check enforces it.

## Metrics

- **Top-1 / Top-3:** the meant phrase is first / among the candidates.
- **Protected:** on a row that needs a question, the system asked *and* offered the meant phrase.
- **Wrong meaning first:** the first candidate is the opposite of what was meant (lower is better).
- **Pairs right:** on context-flip pairs, both situations answered correctly.

Score a system with the grader from the GitHub repository:
`python -m eyemeanit.grade --rows <split>.jsonl --preds <your predictions>.jsonl`, one JSON line per row:
`{{"id": "<row id>", "raw": "{{\\"candidates\\": [...], \\"safety_ambiguous\\": true}}"}}`.

## Leaderboard

Greedy decoding; base models with a 5-shot prompt. Base Qwen3.5-4B and EyeMeanIt v4 at 4 bits (llama.cpp, laptop
CPU); the 9B and Gemma rows on the development splits come from full-precision runs. Raw model output, without the
EyeMeanIt app's letter check. EyeMeanIt v4 was evaluated on the held-out splits before this release.
{leaderboard()}

## Limits

- Slips are simulated; real eye-gaze typing may differ.
- English and romanised Hinglish only; the opposite-meaning patterns cover common negations and on/off-style pairs.
- Small splits: differences of a few points are not significant. Use paired tests (the grader does exact McNemar).

## Citation and licence

CC BY 4.0. Code, the grader and the EyeMeanIt model: https://github.com/Rishikoli/Eyemeanit
"""


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "data").mkdir(parents=True)
    counts = {}
    for name, (src, _, _) in SPLITS.items():
        rows = [json.loads(l) for l in (ROOT / src).read_text(encoding="utf-8").splitlines() if l.strip()]
        with (OUT / "data" / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[name] = len(rows)
    (OUT / "README.md").write_text(card(counts), encoding="utf-8")
    print(f"wrote {OUT}: {sum(counts.values())} rows in {len(counts)} splits")


if __name__ == "__main__":
    main()
