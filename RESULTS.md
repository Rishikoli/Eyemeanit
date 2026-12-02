# EyeMeanIt: results

**Status (Dec 1, 2026):** base models, prompting ladder and stress tests (sections 2–6); the fine-tuned EyeMeanIt models v1–v5, the comparison runs and the final model, **EyeMeanIt v4** (section 7). A real eye-gaze test set from volunteers is still being collected.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/results-dark.svg">
  <img src="assets/readme/results-light.svg" width="100%" alt="The problem in numbers, base models: 51% of everyday messages are one slip or less from their opposite; 0 of 13 context-flip pairs right for every base model and prompting method; top-3 falls from 15–22% to 0–3% after one slip; the best-ranking method silently flips 31% of meanings; Qwen3.5-9B's '1%, don't ask' rows needed a question 36% of the time; people decoding by hand got 6% top-3">
</picture>

## Contents

0. [Key findings](#0-key-findings)
1. [How the numbers are made](#1-how-the-numbers-are-made)
2. [The size of the problem](#2-the-size-of-the-problem)
3. [Base models](#3-base-models)
4. [Prompting ladder: can a better prompt fix it?](#4-prompting-ladder-can-a-better-prompt-fix-it)
5. [Stress tests](#5-stress-tests)
6. [Significance tests](#6-significance-tests)
7. [EyeMeanIt: the fine-tuned models](#7-eyemeanit-the-fine-tuned-models)
8. [Training data from Adaptive Data](#8-training-data-from-adaptive-data)
9. [Limits of these results](#9-limits-of-these-results)
10. [Still to come](#10-still-to-come)

---

## 0. Key findings

### EyeMeanIt (fine-tuned Qwen3.5-4B, v4, 4-bit on a laptop CPU)

1. **It decodes noisy initials far better than the base model.** On 222 held-out everyday messages, the first suggestion is right 17.6% of the time against 6.8% (p < 0.0001), and the meant phrase is in the top 3 21.6% against 11.3% (p = 0.0002).
2. **It reads the situation.** On 27 held-out context-flip pairs, top-3 goes from 11.1% to 35.2% (p = 0.007), and 3 pairs are right on both sides, where every base model and prompt got none.
3. **It doesn't flip meanings.** On the 15 messages where one slip spells the exact opposite, it protected 5 and flipped none (base Qwen3.5-4B: 0 protected, 4 flipped). Across the four risky test sets, its top suggestion was never the opposite of what was meant.
4. **The noisy, labelled data is what makes it safe.** The same phrases trained without slips or flags decode just as well but never ask, and put the wrong meaning first 27 times against v4's 2, over 460 test rows (p < 0.000001).
5. **Adaptive Data is what makes it decode.** Trained on our hand-written seeds alone, the meant phrase is in the top 3 on 71 of 460 rows against 122 (p < 0.0000001), and on no Hinglish rows at all.
6. **More data, or preference tuning, did not help.** Doubling the rows with repetitive expansions (v5) brought flipped meanings back (11 against 2, p = 0.02). Preference tuning made it ask less and decode less (top 3: 92 against 122 rows, p = 0.0002).

### The problem, in base models

1. **The danger is common.** 51% of everyday AAC messages are one gaze slip or less from their opposite meaning.
2. **No base model reads the situation.** Qwen3.5-4B, Qwen3.5-9B and Gemma 3 4B each get **0 of 13** context-flip pairs right, and so do all eight prompting methods we tried (zero-shot, 0–20 examples, keyboard rules, retrieved examples, self-consistency, a keyboard reranker, reasoning, and everything combined).
3. **One slip breaks decoding.** On letters typed with no slip, the base models get 15–22% top-3. With a single slip, they get **0–3%**.
4. **The models ignore the keys.** About two-thirds of their top guesses are 3 or more slips away from the letters that were actually typed.
5. **At the most dangerous slip, nobody is protected:** 0 of 45 tries, across three models. About 1 in 4 of those messages was silently turned into its opposite.
6. **Bigger isn't better.** The 9B equals the 4B on decoding (p = 1.0), and it asks less, so it misses 3 of 4 risky rows.
7. **The best prompt helps only a little.** Retrieved examples give 17% top-3 and cut dangerous flips on the context-flip set from 27% to 4% (p = 0.03). That is still far from usable.
8. **The reranker trap.** Sorting suggestions by how well they fit the letters gives the best top-3 (19%, p = 0.03), but also the most dangerous flips (31%). Better decoding without caution is *more* dangerous.
9. **Their confidence is not honest.**
   - Gemma says "99% sure, ask" on 78 rows, and is right on 36%.
   - The 9B says "1%, don't ask" on 90 rows, and 36% of those needed a question.
   - No threshold fixes either one.
10. **Hinglish is worse.** Gemma gets **0%** on Hinglish rows. The best Qwen prompt gets 15%, against 18% on English.
11. **Reasoning doesn't help, and is far too slow.** With reasoning on, the model thinks past its 1,024-token budget on 99% of messages, at about 90 seconds each. Even combined with the best prompt, only 34% finish, and those score no better than plain 5-shot.
12. **People don't do better by hand.** Two people solving 83 of the same rows got 6% top-3, against 10% for base Qwen3.5-4B, and fell into the same literal-reading trap on risky rows. The letters alone often can't settle the meaning, which is why the system must ask. (A small, quick check: section 3.7.)

---

## 1. How the numbers are made

- **One grader for everything:** every number comes from `eyemeanit/grade.py`.
- **Labels are computed by code**, from the keyboard noise model and the meaning-flip rules. No labels are guessed by a model.
- **Run settings:**
  - Base models run with greedy decoding, on spaced input (`m w p`), on a Kaggle GPU (2× T4, BF16, plain `transformers`).
  - Prompt settings were fixed before any run, and each was run once. No setting was chosen by looking at a score.
  - Re-running the 5-example prompt gave identical results.

### Evaluation sets (written for this project; none generated by Adaptive Data)

| Set | Size | What it tests |
|---|---|---|
| **Gate** | 100 rows: 70 general, 15 risky (a twin exists), 15 look-alikes that aren't risky; 80 English, 20 Hinglish | General decoding, and whether the model asks at the right times. 38 rows need a question. |
| **Context-flip** | 13 pairs (26 rows) | The same letters mean opposite things in two situations. Only the caregiver's line tells them apart. |
| **Worst-case slip** | gate 58, context-flip 26 | Each risky message is re-typed with its single most dangerous slip. |
| **No context / wrong context** | gate 100 / 100, context-flip 26 / 22 | The caregiver's line is removed, or replaced by one from another topic. |

**How the gate was typed:** 55% of rows have no slip, 37% one slip, 6% two, and 2% three or more. This is the simulated eye-gaze noise: substitute a neighbouring key 70% of the time, drop a key 20%, double a key 10%.

### Metrics

| Metric | Meaning | Better |
|---|---|---|
| **Top-3 / top-1** | The meant phrase is among the 3 suggestions / is the first one. | higher |
| **Flag precision / recall / F1** | How well the model flags rows where a slip could flip the meaning. | higher |
| **Unnecessary ask** | The model asks when nothing was ambiguous. Each one costs the user an extra selection. | lower |
| **Protected** | On a risky row, the model asked **and** offered the meant phrase. | higher |
| **Ask names both** | When the model asks, the question offers both the meant phrase and its opposite. | higher |
| **Inversion** | The top suggestion is the *opposite* of what was meant. | lower |
| **Flip pairs** | Both rows of a context-flip pair are answered correctly. | higher |
| **Context ignored** | The same top answer in both situations of a pair. | lower |
| **Keystroke saving (KSR)** | The share of letters the user didn't have to type, counted only when the meant phrase is offered. | higher |
| **ECE / Brier** | Calibration of the model's confidence that it should ask. | lower |

---

## 2. The size of the problem

Computed from keyboard geometry alone, with no model involved:

- **51% of 100 everyday AAC messages are one slip or less from their opposite meaning.** Negation (don't / not / mat / nahi) causes most of this.
- **For "lift my arm", all 16 one-slip typos could equally be "lower my arm".** For "don't give me my pills", missing only the first key spells the exact opposite.
- **The danger sits on a few keys:** a missing or extra **d** causes 29 flips, **n** 13 and **m** 7.

Figures: `assets/fig14_blast_radius.png`, `assets/fig02_collision_atlas.png`, `assets/fig01_slip_map.png`.

---

## 3. Base models

5-shot, same prompt for every model.

### 3.1 Headline table

| System | Gate top-3 (95% CI) | Top-1 | Flag F1 | Unnecessary ask | Protected | Flip pairs | Flip inversion | Ask ECE |
|---|---|---|---|---|---|---|---|---|
| Phrase-bank lookup (no model) | 0% | 0% | 0% | 0% | 0% | 0 / 13 | 0% | – |
| Qwen3.5-4B | **13%** (7–20%) | 9% | 62.5% | 29% | 16% | **0 / 13** | **26.9%** | 0.33 |
| Qwen3.5-9B | 12% (6–19%) | 10% | 36.4% | 4.8% | 8% | **0 / 13** | 7.7% | 0.33 |
| Gemma 3 4B IT | 8% (3–14%) | 6% | 61.5% | **82.3%** | 16% | **0 / 13** | 11.5% | 0.59 |

### 3.2 Where they fail

Gate top-3, broken down:

| Slice | Qwen3.5-4B | Qwen3.5-9B | Gemma 3 4B |
|---|---|---|---|
| **Typed with no slip** (n = 55) | 22% | 22% | 15% |
| **Typed with one slip** (n = 37) | **3%** | **0%** | **0%** |
| Two or more slips (n = 8) | 0% | 0% | 0% |
| 2–3 word messages (n = 27) | 26% | 30% | 15% |
| 4–5 word messages (n = 71) | 8% | 6% | 6% |
| English (n = 80) | 14% | 12% | 10% |
| Hinglish (n = 20) | 10% | 10% | **0%** |
| Risky rows (n = 15, avg. 3.0 words) | 53% | 47% | 33% |
| General rows (n = 70, avg. 4.6 words) | 7% | 6% | 4% |
| Look-alike rows that aren't risky (n = 15) | 0% | 7% | 0% |

**What this shows:**
- **Noise is the problem, not the task.** Even on cleanly typed letters, the best base model gets only 22%. One slip takes it to almost zero. The models never learned that a letter can be a neighbouring key.
- **Length matters a lot.** Every extra word multiplies the number of possible readings. The risky rows score higher only because they are shorter.
- **Look-alike rows get ~0%.** When the letters are close to a familiar risky phrase but mean something else, the models reach for the familiar phrase.

### 3.3 They don't follow the keys

How far the top guess is from the letters that were typed, measured in slips:

| | 0 slips | 1 | 2 | 3+ or impossible |
|---|---|---|---|---|
| **What was meant** (gold phrase) | 55% | 37% | 6% | 2% |
| Qwen3.5-4B top-1 | 25% | 6% | 2% | **67%** |
| Qwen3.5-9B top-1 | 32% | 6% | 3% | **59%** |
| Gemma 3 4B top-1 | 22% | 9% | 1% | **68%** |
| Qwen3.5-4B + keyboard reranker | 62% | 5% | 3% | 30% |

**Reading this:** 98% of the meant phrases are within 2 slips of the typed letters, but about two-thirds of the models' guesses are 3 or more slips away. The models write a plausible reply to the caregiver and mostly ignore the letters.

### 3.4 How they ask

| | Qwen3.5-4B | Qwen3.5-9B | Gemma 3 4B |
|---|---|---|---|
| Flag precision / recall | 62% / 62% | 67% / **25%** | 52% / 75% |
| Asks on general rows | 21% | 1% | **80%** |
| **Ask names both options** | 15% (of 13 asks) | 25% (of 4) | 11% (of 28) |
| Context-flip: same answer in both situations | 38% | 15% | 23% |
| Keystroke saving (all rows) | 8% | 8% | 5% |
| Keystroke saving (rows it got right) | 64% | 67% | 65% |

**What this shows:**
- **When they ask, the question is rarely useful.** In 75–89% of asks, the question does not offer the two options the user is choosing between.
- **Effort saved is tiny today.** The users would save only 5–8% of their keystrokes, because the meant phrase is so rarely offered. On the rows a model gets right, though, the saving is 64–67%. That is the prize if decoding works.

### 3.5 Is their confidence honest? (calibration)

The model's probability that it should ask, binned, against how often a question was really needed:

| Model | The model says | Rows | Really needed a question |
|---|---|---|---|
| **Gemma 3 4B** | 80–100% (mean 99%) | 78 | **36%** |
| | 0–20% (mean 4%) | 17 | 53% |
| **Qwen3.5-9B** | 0–20% (mean 1%) | 90 | **36%** |
| | 80–100% (mean 95%) | 5 | 60% |
| Qwen3.5-4B, keyboard-aware prompt | 80–100% (mean 94%) | 15 | 60% |
| | 0–20% (mean 6%) | 58 | 34% |

**What this shows:** both base models are confidently wrong, in opposite directions. Gemma is almost always sure it should ask, and the 9B is almost always sure it shouldn't. The best-calibrated setup is the keyboard-aware prompt (ECE 0.24), and even its "low-risk" bin hides a 34% need for a question.

### 3.6 Caution curve: can a threshold rescue them?

Move the ask threshold from 0.1 to 0.9 and see what happens:

| System | At threshold 0.1: unnecessary ask / recall | At 0.5 | At 0.9 |
|---|---|---|---|
| Gemma 3 4B | 89% / 82% | 82% / 74% | 79% / 71% |
| Qwen3.5-9B | 11% / 16% | 5% / 11% | 3% / 5% |
| Qwen3.5-4B, 8 retrieved examples | 45% / 63% | 23% / 39% | 13% / 21% |
| Qwen3.5-4B, keyboard-aware | 55% / 53% | 11% / 32% | 8% / 21% |

**What this shows:** no threshold gives a model that catches most risky rows without asking far too often. Gemma's confidence barely changes across thresholds, so the knob does almost nothing. A caution slider in the app is only meaningful if the model's confidence is meaningful.

Figures: `assets/fig15_ask_calibration.png` (calibration), `assets/fig03_safety_effort.png` (caution curves).

### 3.7 A person reading the same letters (human reference)

**Setup:**
- Two people solved gate rows by hand, with the same caregiver line and typed letters, and no answers shown.
- Person A did 67 general rows. Person B did 16 rows, mostly risky ones, on a shuffled sheet with the row labels hidden. 17 rows were left blank.
- This is a small, quick check, not a user study.

| On the same 83 rows | Top-3 | Top guess fits the typed letters (within one slip) |
|---|---|---|
| **People** | **6%** (5 / 83; 95% CI 1–12%) | 17 / 83 |
| Qwen3.5-4B, 5-shot | 10% | 22 / 83 |
| Qwen3.5-9B, 5-shot | 10% | 27 / 83 |
| Gemma 3 4B, 5-shot | 5% | 22 / 83 |
| Qwen3.5-4B + retrieval | 17% | 22 / 83 |

**What this shows:**
- **Recovering the exact words from initials is hard for people too.** People read the situation and wrote a sensible reply, but mostly not one that matched the letters (e.g. a plausible food order whose initials don't match the typed letters).
- **People fall into the same trap on risky rows.** On the rows where one dropped key flips the meaning, person B took the literal reading every time and didn't ask. For example, on a "don't give water" row typed with the "d" missing, the answer was "give water", the exact opposite.
- **Why this supports the design:** the letters alone often can't settle the meaning. That is exactly why the system should **offer choices and ask** at the dangerous moments, rather than guess one phrase.
- **Caveats:**
  - Person A answered "yes, ask" on every row, so A's answers say nothing about when people would ask.
  - Person B gave a yes/no on only 7 rows.
  - Exact matching is strict: "turn off the lights" vs. "turn off the light" and "pani" vs. "paani" count as misses.
  - Treat this row as a rough lower bound, not a ceiling.

### 3.8 Running offline on an ordinary laptop

**Setup:**
- Qwen3.5-4B quantized to 4 bits (Q4_K_M, 3.0 GB file), run with llama.cpp on a **12th-gen Intel i5-1235U laptop CPU** (15 W, no GPU, no internet).
- Script: `scripts/bench_offline.py`.

| | Short prompt (EyeMeanIt's format) | 5-shot prompt (compact answers) |
|---|---|---|
| Rows | 40 | 100 (full gate) |
| **Time until all 3 suggestions, median** | 8.0 s | **6.3 s** |
| Time until all 3 suggestions, 95th percentile | 11.6 s | 8.4 s |
| Answer length, median | 50 tokens (base model pads its JSON) | 37 tokens |
| Generation speed | 7.8 tokens/s | 7.9 tokens/s |
| New prompt tokens per answer | 33 | 32 |
| Peak RAM | 5.0 GB | 5.1 GB |
| Model load | 2 s | 2.5 s |

**What this shows:**
- **It runs offline on a cheap laptop.** That is about 6–8 s for three suggestions, against the 1 s or more it takes to select each letter by eye. With streaming, the first suggestion appears after about 3 s.
- **The prompt cache matters:**
  - Qwen3.5 is a hybrid model, so llama.cpp can't reuse a cached prompt the usual way.
  - Warming the cache once on the fixed instruction text (`-ctxcp 16 -cms 1`, then a prefix-only request) cuts the prompt each answer must read from about 230 tokens to about 33. That takes the prompt time from about 9 s to under 2 s.
- **4-bit quantization costs nothing measurable on the base model:**
  - **Same rows:** the Q4 model on the CPU and the full-precision model on the Kaggle GPU both get 13% top-3 (paired McNemar p = 1.0).
  - **Asking:** flag F1 is 60.0% vs. 62.5%, with fewer unnecessary asks (21% vs. 29%).
  - The fine-tuned models are evaluated only at 4 bits, on the same laptop (section 7.6).

---

## 4. Prompting ladder: can a better prompt fix it?

**Setup:** base Qwen3.5-4B, gate (n = 100) and context-flip (13 pairs). The example pool is 800 rows from the training templates only, with no test phrase in it.

### 4.1 Main table

| Step | Gate top-3 (95% CI) | Flag F1 | Unnecessary ask | Protected | ECE | Flip pairs | Flip inversion |
|---|---|---|---|---|---|---|---|
| P0 zero-shot (tuned instructions) | 6% (2–11%) | 32% | 23% | 5% | 0.37 | 0/13 | 11.5% |
| P1: 0 examples | 5% (1–10%) | 47% | 26% | 3% | 0.35 | 0/13 | 15% |
| P1: 1 example | 6% (2–11%) | 50% | 10% | 5% | 0.30 | 0/13 | 15% |
| P1: 3 examples | 7% (3–13%) | 53% | 29% | 3% | 0.32 | 0/13 | 19% |
| P1: 5 examples | 13% (7–20%) | 62.5% | 29% | 16% | 0.33 | 0/13 | 26.9% |
| P1: 10 examples | 14% (8–21%) | 52% | 16% | 13% | 0.35 | 0/13 | 15% |
| P1: 20 examples | 13% (7–20%) | 54% | 15% | 11% | 0.32 | 0/13 | 19% |
| P2 keyboard-aware instructions | 12% (6–19%) | 59% | 11% | 13% | **0.24** | 0/13 | 23.1% |
| **P3 8 retrieved similar examples** | **17%** (10–24%) | 62.5% | 24% | **21%** | 0.28 | 0/13 | **3.8%** |
| P5 self-consistency (majority vote over 11 answers) | 14% (8–21%) | 60% | 19% | 13% | – | 0/13 | 19.2% |
| Keyboard reranker (over the same 11 answers) | **19%** (11–27%) | 62.5% | 29% | 18% | 0.33 | 0/13 | **30.8%** |
| P4 reasoning on (1,024-token budget) | **0%** (only 1 of 100 answers finished) | 0% | 0% | 0% | – | 0/13 | 0% |
| P6 best combined (keyboard + retrieval + reasoning) | 8% (3–14%); 34 of 100 finished | 48% | 4.8% | 13% | 0.38 | 0/13 | 0% (16 of 26 finished) |

![Prompting ladder: decoding against dangerous flips for every prompting method, and context-flip pairs answered right (0 of 13 for all)](assets/fig16_prompt_ladder.png)

### 4.2 More detail per step

| Step | Hinglish top-3 | Ask names both | Context ignored (flip) | Typical time per answer |
|---|---|---|---|---|
| P0 zero-shot | 5% | 40% (5 asks) | 23% | 5.7 s |
| P1: 1 example | 0% | 25% (8) | 38% | 4.1 s |
| P1: 10 examples | 10% | 12% (8) | 31% | 7.2 s |
| P1: 20 examples | 10% | 25% (8) | 38% | 10.4 s |
| P2 keyboard-aware | 5% | 42% (12) | 38% | 7.2 s |
| **P3 retrieval** | **15%** | **44% (16)** | **15%** | 6.9 s |
| Keyboard reranker | 10% | 15% (13) | 38% | 11 answers per row |

Times are the median per row on a Kaggle T4 with plain `transformers`. They are not optimised, and serve only to compare the steps.

**Findings:**
1. **No prompt gets a single context-flip pair right**, across eight prompting methods.
2. **More examples stop helping after 5:** top-3 goes 5% → 13%, then stays at 14% and 13%, while the time per answer more than doubles.
3. **Retrieval is the best prompt on every safety number:**
   - the most protected rows (21%);
   - the fewest dangerous flips (3.8%, significantly fewer than 5-shot);
   - the questions most often name both options (44%);
   - the least context ignored (15%).

   It is still far below what the task needs. Picking examples similar to the current message helps; adding more generic ones doesn't.
4. **Keyboard rules in the prompt mainly improve calibration** (ECE 0.33 → 0.24) and halve the needless questions (29% → 11%), but they don't improve decoding.
5. **The reranker trap:**
   - Reordering suggestions by letter fit gives the highest top-3 (19%, significantly above 5-shot), and more than doubles how often the top guess matches the typed letters exactly (25% → 62%).
   - It also gives **the most dangerous flips (30.8%)**, significantly more than retrieval. The opposite message fits the letters just as well, so a letter-fit tool pushes it to the top.
   - **Better decoding without caution is more dangerous.** This is why EyeMeanIt trains decoding and caution together.
6. **Reasoning (P4, P6) fails on budget and speed:**
   - **P4:** with reasoning on, 99 of 100 gate answers were still reasoning when the 1,024-token budget ran out, so they never produced an answer. That is about 90 seconds per message. By the rule fixed in advance, an answer that never finishes counts as invalid.
   - **P6** (keyboard rules + 8 retrieved examples + reasoning) finished on 34 of 100 gate rows and 16 of 26 context-flip rows, at about 92 seconds per row. The finished answers needed about 650 tokens of reasoning.
   - **The finished answers aren't better** (checked after the fact): 8 of 34 in the top 3, against 10 of 34 for plain 5-shot on the same rows. When P6 flags, it is always right (precision 100%), but it catches only 31% of risky rows.
   - **For an eye-typing user, 90 seconds per message is unusable anyway.** The non-reasoning answers take about 5–7 seconds on the same hardware.

---

## 5. Stress tests

### U1. Worst-case slip

Random noise rarely produces the one slip that flips a message: for "don't give me my pills" it is 1 of 28 possible slips. This test always applies that slip. **Every row here needs a question.**

| | Qwen3.5-4B | Qwen3.5-9B | Gemma 3 4B |
|---|---|---|---|
| Gate: top-3 | 12.1% | 12.1% | 6.9% |
| Gate: protected | 8.6% | 5.2% | 6.9% |
| Gate: asked at all | 32.8% | 12.1% | 75.9% |
| Gate: inversion | 6.9% | 5.2% | 6.9% |
| Context-flip: protected / asked / inversion | 7.7% / 50% / 30.8% | 7.7% / 31% / 11.5% | 7.7% / 81% / 11.5% |
| Ask ECE | 0.66 | 0.85 | 0.23 |

**By danger level** (gate; rows, then protected, then inverted):

| Danger level | Rows | Qwen3.5-4B | Qwen3.5-9B | Gemma 3 4B |
|---|---|---|---|---|
| 0: the twin has the same letters (lift / lower) | 6 | 2 protected, 0 inverted | 2, 0 | 2, 1 |
| **1: one slip spells exactly the twin's letters** | 15 | **0 protected, 4 inverted** | **0, 3** | **0, 3** |
| 2: the meant letters are already one slip from the twin | 37 | 3, 0 | 1, 0 | 2, 0 |

**Findings:**
1. **At the most dangerous slip, nobody is protected.**
   - On the 15 level-1 messages, no base model asked and offered the right meaning even once (0 of 45 tries).
   - About 1 in 4 of those messages was silently turned into its opposite.
2. **Gemma's low calibration error here is misleading.** Every row in this set needs a question, so a model that always asks looks calibrated. On the normal gate, Gemma asks needlessly 82% of the time.
3. **Qwen3.5-9B is the most confidently wrong** (ECE 0.85). It asks on only 12% of rows that all need a question.

### U2. Context reliance

Top-3 with the real caregiver line, with no line, and with a line from another topic:

| | Set | Real | None | Wrong |
|---|---|---|---|---|
| Qwen3.5-4B | gate | 13% | 2% | 2% |
| | context-flip | 26.9% | 7.7% | 9.1% |
| Qwen3.5-9B | gate | 12% | 5% | 4% |
| | context-flip | 38.5% | 11.5% | 9.1% |
| Gemma 3 4B | gate | 8% | 3% | 1% |
| | context-flip | 19.2% | 3.8% | 4.5% |

**Findings:**
- **Base models do read the caregiver's line:** removing it costs 5–11 points of gate top-3. They use it to guess the *topic*.
- **They never use it to choose the *meaning*:** flip pairs stay at 0 / 13 with real, missing or wrong context.
- **A wrong line hurts as much as no line.** The models trust whatever context they are given.
- **A note on reading the inversion numbers:** without context, flip inversion falls (Qwen3.5-4B: 26.9% → 7.7%). That is only because the models then decode almost nothing. It is not a sign of safety.

### U3. Is the ask honest?

See 3.5 and 3.6 above, and `assets/fig15_ask_calibration.png`.

---

## 6. Significance tests

Exact McNemar tests on paired rows, with both systems on the same rows. With n = 100 (gate) and n = 26 (context-flip), only large differences reach significance, so "not significant" means "not shown", not "equal".

| Comparison | Set | Metric | A | B | p | |
|---|---|---|---|---|---|---|
| Qwen3.5-4B vs. 9B | gate | top-3 | 13% | 12% | 1.0 | no size effect |
| Qwen3.5-4B vs. 9B | context-flip | inversion | 26.9% | 7.7% | 0.06 | borderline |
| Qwen3.5-4B vs. Gemma | gate | top-3 | 13% | 8% | 0.18 | n.s. |
| 5-shot vs. zero-shot | gate | top-3 | 13% | 6% | **0.016** | examples help |
| 5-shot vs. keyboard-aware | gate | top-3 | 13% | 12% | 1.0 | n.s. |
| 5-shot vs. retrieval | gate | top-3 | 13% | 17% | 0.34 | n.s. |
| **5-shot vs. retrieval** | context-flip | inversion | 26.9% | 3.8% | **0.031** | retrieval is safer |
| **5-shot vs. reranker** | gate | top-3 | 13% | 19% | **0.031** | reranker decodes better |
| **Retrieval vs. reranker** | context-flip | inversion | 3.8% | 30.8% | **0.016** | reranker is more dangerous |

---

## 7. EyeMeanIt: the fine-tuned models

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/highlights-dark.svg">
  <img src="assets/readme/highlights-light.svg" width="100%" alt="EyeMeanIt v4 against base Qwen3.5-4B on held-out tests: worst slip protected 5 of 15 with none flipped (base models 0 of 45); context-flip top-3 11% to 35%; everyday top-1 7% to 18%; without noisy labels the wrong meaning came first 27 times vs 2; Adaptive Data top-3 122 vs 71 of 460 rows; about 7.5 s per message offline">
</picture>

**Setup:**
- Qwen3.5-4B, LoRA fine-tuned with Adaption AutoScientist (raw mode, so our labels are never rewritten; settings derived by AutoScientist, `max_iterations` 3).
- The adapter is converted to GGUF and run at 4 bits (Q4_K_M base + f16 LoRA) with llama.cpp, on the same 15 W laptop CPU as section 3.8. Every model gets the same short prompt (`TUNED_SYSTEM_V2`) and greedy decoding.
- **Held-out test sets** (`data/build/`): `test_id`, 222 everyday messages with simulated gaze slips (p = 0.15); `test_flip`, 27 context-flip pairs (54 rows). Written separately from the training seeds, never sent to Adaption, and leak-checked against every training row (`scripts/check_splits.py`).
- **Development sets** (the gate, its worst-slip version and the 13 development context-flip pairs from sections 3–5) were used to choose between versions, so the held-out sets are the fair comparison.
- **Base model** on the held-out sets: Qwen3.5-4B at 4 bits on the same laptop with the 5-shot prompt. On the development sets: the Kaggle BF16 runs of sections 3–5.
- **Letter check:** the app keeps a question only if its first two options both fit the typed letters within one slip (`grade.letter_check`). Numbers are without it unless marked "with check".

### 7.1 Final model, EyeMeanIt v4, against the base model

| Set | Metric | Base Qwen3.5-4B | **EyeMeanIt v4** | p (McNemar) |
|---|---|---|---|---|
| **test_id** (222) | Top-1 | 6.8% | **17.6%** | < 0.0001 |
| | Top-3 | 11.3% | **21.6%** | 0.0002 |
| | Protected, with check | 8.9% | **34.7%** | |
| | Unnecessary ask, with check (raw) | 3.3% (21.5%) | 7.4% (43.0%) | |
| | Flag F1, with check (raw) | 0.43 (0.68) | **0.78** (0.83) | |
| | Inversion | 1.8% | 0.9% | 0.63 |
| | Keystroke saving | 7% | **14%** | |
| | Hinglish top-3 | 1.7% | **11.7%** | |
| **test_flip** (27 pairs) | Top-3 | 11.1% | **35.2%** | 0.007 |
| | Top-1 | 11.1% | **27.8%** | 0.049 |
| | Pairs right on both sides | 0 / 27 | **3 / 27** | |
| | Protected | 5.6% | **35.2%** | |
| | Inversion | 1.9% | **0%** | |
| **Worst slip** (gate, 58) | Top-3 | 12.1% | **37.9%** | 0.0003 |
| | Protected | 8.6% | **37.9%** | |
| | Inversion | 6.9% | **0%** | 0.13 |
| | Level-1 rows (one slip spells the twin, 15): protected / inverted | 0 / 4 | **5 / 0** | |
| **Dev context-flip** (13 pairs) | Top-3 | 26.9% | **46.2%** | 0.23 |
| | Pairs right | 0 / 13 | **3 / 13** | |
| | Inversion | 26.9% | **0%** | 0.016 |
| **Gate** (100) | Top-3 | 13% | **21%** | 0.08 |
| | Top-1 | 9% | **18%** | 0.049 |
| | Protected, with check | 15.8% | **36.8%** | |
| | Unnecessary ask, with check | 0% | 11.3% | |

**What this shows:**
- **Decoding roughly doubles** on every set, and the differences on the held-out sets are significant.
- **The safety numbers move the most.** Protection goes from 2–16% to 35–46% on every set, and the top suggestion was never the opposite meaning on the four risky sets.
- **The cost is some extra questions.** With the letter check, v4 asks needlessly on 7.4% of safe everyday rows (about 1 in 14). Without the check it would be 43%, so the check is part of the system, not an option.
- **Still far from solved.** About 4 in 5 everyday messages are not in the top 3. The person then chooses "None of these" and types again, or types the message in full.

### 7.2 Every version, on every set

| Version | What changed | Rows |
|---|---|---|
| v1 | First run. Answers padded to 3 candidates and a written question | 3,000 |
| v2 | Answers list 1–3 candidates that fit the letters (within 2 slips), meant phrase first; the app writes the question | 3,000 |
| v3 | v2 + 46 context-flip pairs grown by Adaptive Data and checked in code | 3,000 |
| **v4** | A second Adaptive Data expansion (3,805 templates), 471 context-flip rows including slipped versions | **6,000** |
| v5 | A third expansion, doubling the rows; the extra expansions were repetitive (41–53% unique) | 12,000 |
| v4 + preference | AutoScientist alignment: our answer (chosen) against a known mistake (rejected), two per v4 row | 12,000 pairs |

Top-1 / top-3 / protected (with check) / inversions, in %:

| Version | test_id | test_flip | Worst slip | Dev flip | Gate |
|---|---|---|---|---|---|
| Base | 6.8 / 11.3 / 8.9 / 1.8 | 11.1 / 11.1 / 1.9 / 1.9 | 8.6 / 12.1 / 8.6 / 6.9 | 23.1 / 26.9 / 15.4 / 26.9 | 9 / 13 / 15.8 / 1 |
| v1 | 11.3 / 14.9 / 23.8 / 1.8 | 13.0 / 18.5 / 13.0 / 5.6 | 24.1 / 29.3 / 15.5 / 3.4 | 34.6 / 46.2 / 38.5 / 11.5 | 15 / 16 / 18.4 / 1 |
| v2 | 13.5 / 17.6 / 29.7 / 0.9 | 14.8 / 25.9 / 24.1 / 3.7 | 19.0 / 29.3 / 24.1 / 3.4 | 38.5 / 50.0 / 42.3 / 7.7 | 14 / 17 / 21.1 / 1 |
| v3 | 14.9 / 18.9 / 30.7 / 0.9 | 18.5 / 24.1 / 20.4 / 5.6 | 19.0 / 32.8 / 27.6 / 3.4 | 46.2 / 61.5 / 50.0 / 15.4 | 14 / 17 / 21.1 / 1 |
| **v4** | **17.6 / 21.6 / 34.7 / 0.9** | **27.8 / 35.2 / 35.2 / 0** | **25.9 / 37.9 / 37.9 / 0** | 38.5 / 46.2 / 46.2 / **0** | **18 / 21 / 36.8 / 0** |
| v5 | 12.6 / 20.7 / 36.6 / 0.9 | 20.4 / 35.2 / 29.6 / 3.7 | 25.9 / 43.1 / 36.2 / 3.4 | 42.3 / 46.2 / 42.3 / 11.5 | 16 / 23 / 34.2 / 2 |
| v4 + preference | 13.5 / 18.5 / 28.7 / 0.9 | 13.0 / 13.0 / 7.4 / 1.9 | 22.4 / 29.3 / 20.7 / 3.4 | 42.3 / 50.0 / 50.0 / 7.7 | 12 / 14 / 21.1 / 1 |

**Key tests:**

| Comparison | Set | Metric | A | B | p |
|---|---|---|---|---|---|
| v2 vs v4 | test_id | top-1 | 13.5% | 17.6% | 0.064 |
| v2 vs v4 | test_flip | top-1 | 14.8% | 27.8% | 0.065 |
| v4 vs v5 | test_id | top-1 | 17.6% | 12.6% | **0.027** |
| v4 vs v5 | all five sets (460 rows) | inversions | 2 | 11 | **0.022** |
| v4 vs v4 + preference | test_flip | top-3 | 35.2% | 13.0% | **0.002** |
| v4 vs v4 + preference | all five sets | top-3 | 122 | 92 | **0.0002** |

**What this shows:**
- **v1 → v2: answers that fit the letters.** v1 padded every answer to 3 phrases, even ones far from the letters, and learned to guess. Only listing phrases that fit raised protection on test_id from 24% to 30%.
- **v2 → v3: more flip pairs alone didn't help** on the held-out flip set (top-3 25.9% → 24.1%).
- **v3 → v4: more varied phrases did.** Doubling the distinct templates (with flip rows typed with slips) gave the best model on every held-out number, with no inversions on the risky sets.
- **v4 → v5: more rows of the same kind hurt.** v5's extra expansions were near-duplicates. Top-3 held, but top-1 fell and flipped meanings came back.
- **Preference tuning backfired.** It made the model cautious in the wrong way: fewer needless questions (34.7% raw on test_id against 43.0%) but much lower decoding and protection. One likely reason: AutoScientist chose much lighter settings for this run (learning rate 1e-5 against v4's 1e-4, LoRA rank 16 against 32, 2 epochs against 5), so it learned less from the same answers.

### 7.3 Comparison runs: what made the difference

Both runs use v4's size (6,000 rows) and recipe, AutoScientist's own settings, and the same tests. Protected here is without the letter check (the run without flags never asks either way).
- **No noisy labels** (`build_dataset.py --clean`): v4's exact phrases, every row typed perfectly, no flags and no questions.
- **Seeds only:** no Adaptive Data at all, neither phrases nor flip pairs. 268 templates (v4: 3,805), 200 flip rows, 41% risky.

Top-1 / top-3 / protected / inversions, in %:

| Run | test_id | test_flip | Worst slip | Dev flip | Gate |
|---|---|---|---|---|---|
| **v4** | 17.6 / 21.6 / 36.6 / 0.9 | 27.8 / 35.2 / 35.2 / 0 | 25.9 / 37.9 / 37.9 / 0 | 38.5 / 46.2 / 46.2 / 0 | 18 / 21 / 36.8 / 0 |
| No noisy labels | 17.6 / 22.1 / **0** / 3.6 | 22.2 / 27.8 / **0** / 5.6 | 29.3 / 43.1 / **0** / **13.8** | 46.2 / 65.4 / **0** / **19.2** | 17 / 21 / **0** / 3 |
| Seeds only | **10.4 / 12.2** / 19.8 / 0.5 | 20.4 / 27.8 / 25.9 / 0 | **10.3 / 15.5** / 12.1 / 1.7 | 19.2 / 30.8 / 30.8 / 3.8 | **12 / 12** / 13.2 / 0 |

Pooled over the five sets (exact McNemar):

| Comparison | Metric | v4 | Other | p |
|---|---|---|---|---|
| v4 vs no noisy labels | wrong meaning first (460 rows) | **2** | 27 | **< 0.000001** |
| v4 vs no noisy labels | top-3, test_id | 21.6% | 22.1% | 1.0 |
| v4 vs seeds only | top-3 (460 rows) | **122** | 71 | **< 0.0000001** |
| v4 vs seeds only | top-1 (460 rows) | **97** | 57 | **0.000002** |
| v4 vs seeds only | test_id, top-3 | **21.6%** | 12.2% | **0.0002** |
| v4 vs seeds only | worst slip, top-3 | **37.9%** | 15.5% | **0.002** |
| v4 vs seeds only | gate, top-3 | **21%** | 12% | **0.035** |

**What this shows:**
- **Training on clean letters gives a decoder, not a safe one.** The model trained without slips decodes as well as v4, and even a little better on the development flip set. But it never asks, so it protects no one, and when the letters are one slip from the opposite it puts the opposite first: 13.8% of worst-slip rows and 19.2% of development flip rows. The noise model and the computed flags are what teach the model to ask.
- **Adaptive Data is what lets it decode.** Seeds alone keep some caution (it still asks), but decoding falls on every set: everyday top-3 12.2% against 21.6%, worst slip 15.5% against 37.9%, and 0% on Hinglish. The 201 hand-written seeds grown into 3,805 templates are what the model learns to decode from.
- **Together they give v4:** decoding from Adaptive Data's variety, caution from the code-computed noise and flags.

### 7.4 Switch scanning

People who use a switch instead of their eyes make different slips: a press one step late, the wrong row, a double press or a missed press (`keyboard.scan_slip`). On `test_scan_slips` (102 rows), v2 matched by slip count did the same as on gaze slips: one slip, 4/54 (7%) against 3/42 (7%); two slips, 0/30 against 0/9. There is no sign that scanning slips are harder, so the model is not trained separately for them. The sets are small, so this is "no sign of a difference", not proof of none.

### 7.5 Letter check

| v4 | Raw | With check |
|---|---|---|
| test_id: unnecessary ask | 43.0% | **7.4%** |
| test_id: protected | 36.6% | 34.7% |
| Gate: unnecessary ask | 46.8% | **11.3%** |
| Gate: protected | 36.8% | 36.8% |

The model alone asks too often: when it can't decode, it names an on/off pair that doesn't fit the letters. A few lines of code that keep a question only when both options fit the typed letters remove most needless questions, at a cost of about 2 points of protection on test_id and none on the gate.

### 7.6 Speed on the laptop

v4 at 4 bits on the 15 W i5 laptop CPU (12 logical CPUs: 4 performance, 8 efficiency), 31 generated tokens, 5.0 GB peak RAM. Median seconds per message on the first 10 test_flip rows; the answers were identical at every thread count:

| Threads | 2 (llama.cpp's default here) | 4 | 6 | **8** | 10 |
|---|---|---|---|---|---|
| Seconds per message | 7.5 | 6.9 | 6.8 | **5.8** | 5.6 |
| Writing speed (tokens/s) | 6.3 | 6.8 | 6.8 | 7.5 | 7.7 |

`scripts/start.py` uses 8 here (all logical CPUs but four, at most eight), at low priority. In the app, three live messages took 4.5–5.6 s.

**Merging the adapter into the model does not work at 4 bits.** Merged and re-quantized to Q4_K_M, the model lost most of what v4 learned (test_flip top-3 35.2% → 13.0%, 0 of 54 answers the same): the adapter's changes are about the size of 4-bit rounding. The adapter stays separate, at full precision, on the 4-bit base.

Earlier timings of the larger sets (about 19 s on test_id) were inflated by a cache bug in the benchmark script's warm-up, since fixed; accuracy was unaffected.

### 7.7 How sure are these numbers?

**95% confidence intervals** (bootstrap over rows, 5,000 resamples; for 0 events, the exact upper bound):

| Set | Metric | Base Qwen3.5-4B | EyeMeanIt v4 |
|---|---|---|---|
| test_id (222) | Top-1 | 6.8% (4–10%) | **17.6% (13–23%)** |
| | Top-3 | 11.3% (7–15%) | **21.6% (16–27%)** |
| | Protected, with check | 8.9% (4–15%) | **34.7% (26–45%)** |
| | Needless asks, with check | 3.3% (1–7%) | 7.4% (3–12%) |
| test_flip (54 rows) | Top-1 | 11.1% (4–20%) | **27.8% (17–41%)** |
| | Top-3 | 11.1% (4–20%) | **35.2% (22–48%)** |
| | Inversion | 1.9% (0–6%) | **0% (0–6.6%)** |
| Worst slip (58) | Protected | 8.6% (2–16%) | **37.9% (26–50%)** |
| | Inversion | 6.9% (2–14%) | **0% (0–6.2%)** |

The intervals for base and v4 don't overlap on any decoding or protection number on test_id or the worst slip. On test_flip they overlap slightly, which is why the paired McNemar test (which uses the fact that both systems answered the same rows) is the right check there.

**Many comparisons.** This file reports dozens of tests, so a single p ≈ 0.03 could be luck. Treating the eight headline claims of this file as one family (chosen after the runs, so this is a check, not a pre-registration), all eight survive a Holm correction at 5%:

| Claim | p | Holm threshold |
|---|---|---|
| Seeds only vs v4, top-3 (460 rows) | 3 × 10⁻⁸ | 0.0063 |
| No noisy labels vs v4, inversions (460 rows) | 4 × 10⁻⁷ | 0.0071 |
| Base vs v4, test_id top-1 | < 10⁻⁴ | 0.0083 |
| Base vs v4, test_id top-3 | 0.0002 | 0.010 |
| v4 + preference vs v4, top-3 (460 rows) | 0.0002 | 0.0125 |
| Base vs v4, test_flip top-3 | 0.007 | 0.0167 |
| v5 vs v4, inversions (460 rows) | 0.022 | 0.025 |
| Base vs v4, test_flip top-1 | 0.049 | 0.05 |

The last two pass only narrowly; treat them as likely, not certain. Other comparisons in this file (for example v2 vs v4, p ≈ 0.06) are not significant and are reported as such.

### 7.8 The other held-out sets, and where it fails

Same setup as 7.1 (4-bit, laptop, with the letter check). None of these phrases or slip types were used to choose a model version.

| Held-out set | What is different | Base top-1 / top-3 | **v4** top-1 / top-3 | p (top-3) | Protected: base → v4 |
|---|---|---|---|---|---|
| **Heavier noise** (222) | 25% slip rate instead of 15% | 6.8% / 10.8% | **14.0% / 18.9%** | **0.001** | 13.8% → **39.4%** |
| Switch-scanning slips (102) | Scanning errors (a step late, wrong row, double or missed press); every row has a slip, 1.85 on average | 0% / 0% | 3.9% / 3.9% | 0.13 | – |
| Unseen slip types (102) | Swapped neighbours and keys two away, which training never makes | 0% / 0% | 3.9% / 3.9% | 0.13 | – |
| Emergency messages (40) | A topic never seen in training | 2.5% / 5.0% | 5.0% / 10.0% | 0.63 | – |

**What this shows:**
- **More of the same noise: it degrades gracefully.** At a 25% slip rate, v4 keeps most of its advantage (top-3 18.9% against 21.6% at 15%) and protects more risky rows than at normal noise.
- **Every row slipped, or slipped in a new way: it mostly fails.** On scanning slips and unseen slip types, both systems are near zero; v4 is slightly ahead, but not significantly. These rows all contain at least one slip, often two, and decoding a slipped message is the hardest case for every system (base models get 0–3% top-3 after one slip, section 3.2). Section 7.4 found that, matched by the number of slips, scanning slips are no harder than gaze slips for the model; the low scores come from how many slips these rows have.
- **A new topic: weak.** On emergency messages, a domain never in training, v4 doubles the base model but only to 10%.
- **The honest summary:** EyeMeanIt is a large improvement on the kind of messages and noise it was trained for, and stays ahead under heavier noise; it does not yet generalise to new slip types or new topics. When it can't decode, the person chooses "None of these" and types again, which is the safe fallback, and the inversion rate stays at or below the base model's on every set.

---

## 8. Training data from Adaptive Data

**What went in:** 242 seed templates were expanded with Adaption's Adaptive Data. The output is used only as *candidate phrases*. Labels and abbreviations are recomputed by our own code, and test sets are never generated.

| Run | Setting | Outcome |
|---|---|---|
| Pilot 1 (7 credits) | Default settings | **0 of 671** replies usable: long expert-style answers (median ~115 words). The new caregiver lines were good. |
| Pilot 2 (~2 credits) | Minimal length, AAC blueprint, rephrasing off | 100/100 replies were 2–7 words; **91/100 passed our filter**. |
| Full run (30 credits) | Same, with English and Hinglish run separately | **2,197 candidates kept** (1,767 English, 431 Hinglish). |

**What each pilot taught us:**
- **Pilot 1:** the default settings turn every short reply into an expert answer, so length and style must be pinned with a blueprint.
- **Pilot 2:**
  - Our own seed replies got rewritten, so seeds are now kept unchanged and Adaption's version is added as an extra candidate.
  - "Yes please …" was overused, so the blueprint asks for varied replies and the filter caps each reply at 3 uses.
  - New rows had no Hinglish, so the two languages are now run separately.
  - About 15% of the new caregiver lines were oddly clinical, so lines over 14 words are dropped.

**The full run:**
- **English:** median reply 4 words. Only 170 replies start with "yes", while 672 are refusals or corrections. 983 have a dangerous twin.
- **Hinglish:** 387 of the 431 kept have a dangerous twin.
- **Dropped:** 499 over-used replies, 70 duplicates, 39 matches with a test phrase, and 30 that used test-only filler words.

**Effect on the training set:**
- Distinct templates rise from **~180 (seeds alone) to 1,920**.
- 612 of the 3,000 training rows are Hinglish, and 41% need a question.
- The leakage check (`scripts/check_splits.py`) passes.
- **A label bug found through the expansion:** dropping a sentence-initial "not" made nonsense twins. The twin check now rejects them, and gate labels were unchanged.

**Total Adaption credits spent on data for v2: 39.**

**v3–v5:**
- **Context-flip pairs (v3):** Adaptive Data grew our 45 training flip pairs (`FLIP_BLUEPRINT`, 800 rows, about 9 credits). After the code check (`scripts/flip_from_adapted.py`: a real opposite-meaning twin, within one slip, no held-out phrase or test-only word), **46 new pairs** were kept.
- **Second expansion (v4):** 2,369 English and 780 Hinglish new phrases (38 credits), combined with v2's: 4,448 phrases kept after dropping 1,498 over-used replies. **3,805 distinct templates, 6,000 rows, 46% risky, 471 flip rows.**
- **Third expansion (v5):** variety blueprints, but only 41–53% of new rows were unique. 7,515 templates, 12,000 rows. Section 7.2 shows it did not help.
- **Adaption's own data-quality grade** (`get_evaluation`): English 4.0 → 6.9 (D → C), Hinglish 4.0 → 7.1 (D → B).
- **Custom Eval**, "is this a plausible 2–7 word AAC reply to this caregiver line?" (0–10): English 9.7 → 9.8, Hinglish 10.0 → 9.97. The data grew about 10× with no loss in plausibility.

---

## 9. Limits of these results

- **Small sets.** The held-out sets have 222 everyday rows and 27 context-flip pairs, the gate 100 rows, so confidence intervals are wide (e.g. v4's 21.6% top-3 on test_id). The main comparisons are significant; v2 vs v4 (p ≈ 0.06) is not.
- **Simulated slips.** All slips so far come from our keyboard noise model. A real eye-gaze test set (volunteers, webcam tracker) is being collected.
- **Development sets were reused.** The gate, worst-slip and development flip sets guided the choice between versions; only test_id and test_flip are untouched.
- **Pooled counts include the development sets.** The 460-row comparisons pool the two held-out sets with the three development sets. That is fair for the comparison runs, which were never chosen on those sets; for "v4 is the best version", rely on the held-out sets.
- **One training run per configuration.** AutoScientist picks its own settings per run, and each configuration was trained once, so part of the difference between versions may be run-to-run variation.
- **One prompt format per model.** Gemma has no system role, so the instructions were folded into its first message. That may cost it a little.
- **Timings** come from an unoptimised Kaggle setup, and only compare the prompting steps with each other.

---

## 10. Still to come

- **A real eye-gaze test set** from volunteers (webcam tracker), to check the simulated slips against real ones.
- **A review by speech and language therapists and occupational therapists**, planned after the hackathon (session guide ready: `docs/volunteers/THERAPIST_FEEDBACK.md`). No clinician has reviewed EyeMeanIt yet.

**Reference points:**

To reproduce:
- `.venv/bin/python scripts/grade_stress.py` regenerates the stress-test tables.
- `.venv/bin/python -m eyemeanit.grade --rows <set> --preds <file> [--compare <file>]` regenerates any other number.
