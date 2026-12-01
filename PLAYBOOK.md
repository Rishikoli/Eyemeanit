# <img src="assets/playbook/img/icon-gaze.png" width="56" align="absmiddle" alt=""> EyeMeanIt playbook

<img src="assets/playbook/img/banner.png" width="100%" alt="Two keycaps: a white key, an arrow, then a red key: one slip. Beside them a speech bubble split into a red half and a blue half: two possible meanings.">

**How to build a small, offline model that decodes eye-typed initials and asks before a slip flips the meaning, with Adaption's Adaptive Data and AutoScientist. Including the mistakes we made, so you can skip them.**

> **Status (Dec 1, 2026):** final model EyeMeanIt v4, with comparison runs. Full tables: [RESULTS.md](RESULTS.md).

<img src="assets/playbook/recipe-brutal.svg" width="100%" alt="The recipe in six steps: write 201 seed templates by hand; grow them about 19 times with Adaptive Data and filter in code; compute every label in code; lock 640 held-out test rows that never go to Adaption; train with AutoScientist, about an hour per run; grade every system with one grader.">

<img src="assets/playbook/img/divider.png" width="100%" alt="">

## <img src="assets/playbook/img/section-problem.png" width="48" align="absmiddle" alt=""> 1. The problem in one paragraph

People with ALS or cerebral palsy often type with their eyes, entering only the first letter of each word. Eye gaze is shaky: a neighbouring key, a dropped key or a doubled key. On a QWERTY keyboard **n** sits next to **m**, so `n s p` ("no sugar please") becomes `m s p` ("more sugar please") with one slip. **51% of everyday AAC messages are one slip or less from their opposite.** A decoder should therefore do two jobs: suggest what was meant, and **ask** ("No sugar, or more sugar?") when the letters fit two opposite meanings. Base models do neither well: on the 15 most dangerous messages, three base models protected the user in **0 of 45** tries.

<img src="assets/playbook/img/divider.png" width="100%" alt="">

## <img src="assets/playbook/img/section-recipe.png" width="48" align="absmiddle" alt=""> 2. The recipe

| Step | What | Command |
|---|---|---|
| <img src="assets/playbook/img/step-seeds.png" width="36" alt=""> 1. Seeds | 201 hand-written templates: a caregiver line and a 2–7 word reply, English and Hinglish | `data/seeds/train_seeds.json`, checked by `scripts/check_seeds.py` |
| <img src="assets/playbook/img/step-expand.png" width="36" alt=""> 2. Adaptive Data | Upload the training templates only, expand with a style prompt (`AAC_BLUEPRINT`), no rephrasing; English and Hinglish separately. Two rounds took 201 seeds to 3,805 templates. Grow the context-flip pairs too (`FLIP_BLUEPRINT`) | `python scripts/adaption_cli.py upload …`, then `expand … --similar-rows N` |
| <img src="assets/playbook/img/step-labels.png" width="36" alt=""> 3. Filter and label in code | Keep 2–7 word replies with clean initials, drop any test phrase or test-only word; then initials → keyboard slips → opposite twins → flag → answer | `python scripts/build_dataset.py --v3 --flip-noisy 2 --n-train 6000 --train-candidates <adapted.jsonl>` |
| <img src="assets/playbook/img/step-leakcheck.png" width="36" alt=""> 4. Lock the test side | Test phrases are written separately and never uploaded; a leak check fails the build if any phrase, template or test-only word crosses splits | `python scripts/check_splits.py` |
| <img src="assets/playbook/img/step-training.png" width="36" alt=""> 5. AutoScientist | Upload the rows **raw** (trained as written), LoRA on Qwen3.5-4B, no hyperparameter overrides | `python scripts/adaption_cli.py upload <train_upload.jsonl> --raw`, then `train <id> --name … --iterations 3 --yes` |
| <img src="assets/playbook/img/step-evaluation.png" width="36" alt=""> 6. Grade | One grader for every system: held-out tests, worst-slip and context stress tests, exact McNemar tests, a human reference | `python -m eyemeanit.grade --rows … --preds … [--letter-check]` |

### The answer format

```
Context:
  [Caregiver]: Do you want sugar in your tea?
Typed: m s
Language: en
```
```json
{"candidates": ["more sugar", "no sugar"], "safety_ambiguous": true}
```

- **1–3 candidates**, each fitting the typed letters (within two slips), best first.
- When the flag is true, **the two readings come first, the meant one first**, and the app builds the question "More sugar, or no sugar?" itself. The model never writes the question: it was a fixed template, so generating it only cost time (about 2.5 s on a laptop).

### Training settings

AutoScientist derives its own settings from the model and the row count, and its docs advise against overriding them. We kept them, which also makes comparison runs fair: the same row count gets the same derived settings.

| | v1 | v2 | **v4 (final)** |
|---|---|---|---|
| Rows | 3,000 | 3,000 | **6,000** |
| Iterations | 2 (stopped at its 0.7 target) | 3 | 3 |
| Chosen settings | LoRA r 16, α 32, lr 5e-5, 3 epochs | LoRA r 16, α 32, lr 5e-5, 5 epochs | LoRA r 32, α 64, lr 1e-4, 5 epochs |
| Train loss | 1.39 → 0.55 | 1.18 → 0.31 | 1.18 → 0.24 |
| Wall time | 47 min | 63 min | 67 min |

AutoScientist's win rate is its internal search signal (v1 0.71, v2 0.63, v4 0.66; the run trained without noisy labels scored highest, 0.72, and is the least safe). **It does not track what matters here**, so we report only our grader's numbers.

<img src="assets/playbook/img/divider.png" width="100%" alt="">

## <img src="assets/playbook/img/section-lessons.png" width="48" align="absmiddle" alt=""> 3. What went wrong, and the fix

<img src="assets/playbook/lessons-brutal.svg" width="100%" alt="What went wrong, and the fix: padded answers taught guessing, candidates fitting the letters 82% to 100%; random order hid the context, meant phrase first 50% to 100%; check the flag in code, needless asks 73% to 13%; read your upload back, 0 credits lost; twice the rows made it worse, wrong meaning first 2 to 11; preference tuning backfired, top-3 right 122 to 92 of 460 rows.">

1. <img src="assets/playbook/img/lesson-padding.png" width="44" align="absmiddle" alt=""> **Padding taught the model to guess.** v1 filled every answer to three candidates with the nearest phrase in the bank, however far it was from the typed letters. The model learned that suggestions don't have to fit, and when it couldn't decode it invented an on/off pair (`t y f e`, "thank you for everything", came back as "turn the fan off / on"). **Fix:** only candidates within two slips, so an answer can have 1–3.
2. <img src="assets/playbook/img/lesson-order.png" width="44" align="absmiddle" alt=""> **Random order hid the context.** v1 shuffled the two readings on risky rows, so the meant phrase came first only half the time, exactly where the caregiver's line decides the meaning. **Fix:** the meant phrase always first, plus dedicated training rows where the same letters mean opposite things in two situations.
3. <img src="assets/playbook/img/lesson-flag.png" width="44" align="absmiddle" alt=""> **A model's flag needs a check in code.** Unchecked, v2 asks on 73% of safe gate rows. Because the label is defined by the letters, the app can verify it: keep the question only if both options fit the typed letters within one slip. **Needless questions drop from 73% to 13% on the development set, with the same protection; on the held-out everyday test they drop from 62% to 9% for a small cost in protection (31.7% → 29.7%).** Report every system both with and without this check.
4. <img src="assets/playbook/img/lesson-upload.png" width="44" align="absmiddle" alt=""> **Read your upload back.** A raw upload renames `prompt` / `completion` to `original_prompt` / `original_completion`. The first training call was refused (no credits spent) until we downloaded the dataset, saw the names, and confirmed all rows matched our file.
5. **Twice the rows made it worse.** v5 doubled v4 to 12,000 rows with a third Adaptive Data expansion, but only 41–53% of the new rows were unique. Top-3 stayed the same, top-1 fell (17.6% → 12.6% on the everyday test, p = 0.03) and flipped meanings came back (2 → 11 over 460 test rows, p = 0.02). **Fix:** measure how unique new rows are before training on them; grow variety, not volume.
6. **Preference tuning backfired.** AutoScientist's alignment mode on 12,000 pairs (our answer against a measured mistake: wrong order, silent flip, needless question, invented pair, padding) made the model ask less, but also decode and protect less (top-3 122 → 92 of 460 rows, p = 0.0002). AutoScientist picked much lighter settings for that run. **Fix:** keep supervised training when the answers are already computed exactly; test preference tuning against it, don't assume it adds.
7. **Smaller ones:** a judge prompt must use a 0–10 scale or Custom Eval refuses it (free); a background job that waits on `pgrep -f <pattern>` can match its own command line and wait forever.

<img src="assets/playbook/img/divider.png" width="100%" alt="">

## <img src="assets/playbook/img/section-evaluation.png" width="48" align="absmiddle" alt=""> 4. Honest evaluation

- **Held-out tests** are written separately from the training seeds, never sent to Adaption, and leak-checked: everyday messages, emergency messages (a domain never seen in training), heavier noise, slip types the training never makes, 27 context-flip pairs, and real eye-gaze sessions.
- **Stress tests:** every risky message re-typed with its single most dangerous slip; the caregiver's line removed or swapped.
- **Statistics:** bootstrap 95% CIs and exact McNemar tests on paired rows.
- **A human reference:** two people decoding 83 of the same rows by hand got 6% top-3. The letters alone often can't settle the meaning, which is why the system must ask.

**Final results, EyeMeanIt v4** (4-bit on a laptop; base model 5-shot, same laptop):

| | Base Qwen3.5-4B | EyeMeanIt v4 |
|---|---|---|
| Worst slip, 15 most dangerous messages: protected / flipped | 0 / 4 (0 / 45 protected across 3 base models) | **5 / 0** |
| Held-out everyday test (222 rows): top-1 | 6.8% | **17.6%** (p < 0.0001) |
| Held-out everyday test: top-3 | 11.3% | **21.6%** (p = 0.0002) |
| Held-out everyday test: protected, with the letter check | 8.9% | **34.7%** |
| Held-out everyday test: needless questions, with the letter check | 3.3% | 7.4% |
| Held-out context-flip test: top-3 | 11.1% | **35.2%** (p = 0.007) |
| Held-out context-flip test: top-1 | 11.1% | **27.8%** (p = 0.049) |
| Held-out context-flip test: pairs right in both situations | 0 / 27 | **3 / 27** |
| Risky test sets: top suggestion is the opposite meaning | 1–27% | **0%** |

**Comparison runs** (same size and settings as v4, the five test sets pooled):
- **Trained without noisy labels** (the same phrases typed perfectly, no flags): decodes just as well, never asks, and puts the wrong meaning first **27 times against v4's 2** (p < 0.000001). The code-computed noise and flags are what make it safe.
- **Seeds only** (no Adaptive Data): meant phrase in the top 3 on **71 against 122** of 460 rows (p < 0.0000001), 0% on Hinglish. Adaptive Data is what makes it decode.

Context-flip pairs remain the open problem: v4 gets 3 of 27 right on both sides, so most of the time it still offers both meanings and lets the person choose, which is the safe fallback.

<img src="assets/playbook/img/divider.png" width="100%" alt="">

## <img src="assets/playbook/img/section-offline.png" width="48" align="absmiddle" alt=""> 5. Running it offline

```bash
llama-server -m Qwen3.5-4B-Q4_K_M.gguf --lora eyemeanit-main-v4-lora-f16.gguf -c 4096 -ctxcp 16 -cms 1
python demo/server.py --llm-url http://127.0.0.1:8080 --prompt tuned_v2
```

- **About 7.5 s per message** (median, EyeMeanIt v4) on a 15 W Intel i5 laptop CPU, 5 GB RAM, no GPU, no internet. 4-bit quantization left base-model accuracy unchanged (13% vs 13% top-3, p = 1.0).
- **Qwen3.5 is a hybrid model:** llama.cpp only reuses a cached prompt prefix that was stored as a checkpoint. Start the server with `-ctxcp 16 -cms 1` and send the fixed instructions once at start-up; each message then reads about 33 new tokens instead of about 230. `demo/server.py` does this.
- **The interface is built for eye gaze:** large keys, typed letters right above them, "Clear all" far from "Speak" and needing a longer look, quick Yes / Wait / Help / No replies with Yes and No at opposite ends, and the two opposite readings shown big and far apart.

<img src="assets/playbook/img/divider.png" width="100%" alt="">

## <img src="assets/playbook/img/section-adapting.png" width="48" align="absmiddle" alt=""> 6. Adapting it

| To change | Edit | Then |
|---|---|---|
| **Language** | add seeds in the new language; add its negation words and opposite pairs to `eyemeanit/twins.py` | rebuild, check twins with `tests/`, retrain |
| **Keyboard layout** | the key positions in `eyemeanit/keyboard.py` (and `ROWS` in `demo/app.js`) | every label and slip is recomputed by the build |
| **Which meanings count as dangerous** | the twin rules in `eyemeanit/twins.py` | the flag and the letter check follow automatically |
| **Phrases for one person** | the demo's "My phrases" list | no retraining; personal phrases that fit the letters come first, and a personal phrase with an opposite twin still triggers the question |

<img src="assets/playbook/img/divider.png" width="100%" alt="">

## <img src="assets/playbook/img/section-limits.png" width="48" align="absmiddle" alt=""> 7. Limits

- A research prototype, **not a medical device**: never the only channel for urgent needs.
- Decoding initials is hard even for people, so expect many misses; the safety question matters more than raw accuracy.
- Slips are simulated except in the real-gaze set, which is small and uses webcam tracking.
- Only the opposite-meaning patterns in the twin list are protected.
