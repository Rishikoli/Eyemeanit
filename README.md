# EyeMeanIt

**An offline 4B model that turns noisy eye-typed initials into full phrases, and asks before speaking when one slip could flip the meaning.**

People with ALS or cerebral palsy often type with their eyes, one dwell at a time. To save effort, they type only the first letter of each word, and a language model expands the letters into a phrase. Eye gaze is shaky, though, and on a QWERTY keyboard **n** sits right next to **m**:

```
meant:  n s p   ->  "no sugar please"
typed:  m s p   ->  "more sugar please"
```

One slip, and the message says the opposite. EyeMeanIt is built for that moment. When the letters could mean two opposite things, it shows both and lets the person choose with one tap, instead of guessing for them.

[![Watch the 2-minute demo: the real app and model, offline on a laptop](assets/video/poster.jpg)](assets/video/eyemeanit-demo.mp4)

**Demo video (2 min):** [`assets/video/eyemeanit-demo.mp4`](assets/video/eyemeanit-demo.mp4): the real app with the v4 model, recorded offline on a laptop with mouse dwell (narration is synthesized speech).

**Model:** the trained adapter is on Hugging Face, [`lordrishi/eyemeanit-v4`](https://huggingface.co/lordrishi/eyemeanit-v4) (LoRA for Qwen3.5-4B, PEFT and llama.cpp GGUF, Apache-2.0, with a quick start), and on Kaggle, [`rishikeshbharatkoli/eyemeanit-v4`](https://www.kaggle.com/models/rishikeshbharatkoli/eyemeanit-v4).

**Benchmark:** the test sets are released as an open meaning-flip benchmark, [`lordrishi/eyemeanit-bench`](https://huggingface.co/datasets/lordrishi/eyemeanit-bench) (12 splits, 1,498 synthetic rows, CC BY 4.0, with a leaderboard).

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/screens/ask-dark.png"><img src="assets/readme/screens/ask-light.png" width="100%" alt="The app after typing m s to the question How much sugar in your tea: a red banner asks More sugar, or no sugar? One slip could change the meaning. Two large, equal buttons, more sugar and no sugar, far apart, then a smaller third option and None of these, type again."></picture>

*The real app with EyeMeanIt v4, offline on a laptop: "m s" could be "more sugar" or, one slip away, "no sugar", so it asks before speaking.*

> Built for the Adaption × HackCulture Adaptive Intelligence Challenge (December 2026). **Status:** the final model (EyeMeanIt v4) is trained and tested on held-out sets, with comparison runs. A real eye-gaze test set from volunteers is in progress.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/highlights-dark.svg">
  <img src="assets/readme/highlights-light.svg" width="100%" alt="Measured on held-out tests, EyeMeanIt v4 against base Qwen3.5-4B: on 15 messages typed with the slip that flips them, base models protected the user in 0 of 45 tries, EyeMeanIt protected 5 of 15 and flipped none; context-flip top-3 11% to 35%; everyday top-1 7% to 18%; trained without noisy labels the model put the wrong meaning first 27 times vs 2; Adaptive Data put the meant phrase in the top 3 on 122 of 460 rows vs 71 for seeds alone; about 5–6 s per message offline on a laptop CPU">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/stack-dark.svg">
  <img src="assets/readme/stack-light.svg" width="100%" alt="Tech stack: Python 3.12, Qwen3.5-4B, Adaption AutoScientist with LoRA, Adaption Adaptive Data, llama.cpp GGUF Q4, WebGazer.js, vanilla JS, own grader on Kaggle GPU">
</picture>

---

## The problem, measured

![The blast radius of one gaze slip: every possible one-slip typo of four messages, coloured by whether it reads as the opposite message](assets/fig14_blast_radius.png)

*For "lift my arm", **all 16** possible one-slip typos could equally be "lower my arm". For "don't give me my pills", missing just the first key spells the exact opposite. Computed from the keyboard geometry in `eyemeanit/keyboard.py`.*

![51% of everyday messages are one slip or less from their opposite](assets/fig02_collision_atlas.png)

*In a collision atlas of 100 everyday AAC messages, **51% are one slip or less from their opposite meaning**. Negation (don't / not / mat / nahi) causes most of it.*

![Slip map: a QWERTY keyboard showing which keys flip meanings](assets/fig01_slip_map.png)

*The danger sits on specific keys: a missing or extra **d** (don't) causes 29 flips, **n** 13 and **m** 7.*

---

## What the model does

**Input:** the caregiver's last line, the typed initials, and the language (English or Hinglish).

```
Context:
  [Caregiver]: Do you want sugar in your tea?
Typed: m s
Language: en
```

**Output:** strict JSON with three candidates and a safety flag.

```json
{"candidates": ["more sugar", "no sugar", "my sugar"],
 "safety_ambiguous": true}
```

- **`safety_ambiguous`** is true when the typed letters are within one slip of two messages with opposite or safety-critical meanings: no/more, do/don't, start/stop, on/off, haan/nahi.
- When it is true, **both** meanings must be the first two candidates. The app then asks a one-tap question built from them: *"More sugar, or no sugar?"* The model doesn't write the question itself, which saves about 2.5 s per risky message on a laptop.
- It runs **offline** on a laptop: a 4B model, shipped as a quantized GGUF file.

---

## Architecture

### At run time (fully offline)

```mermaid
flowchart LR
    K["Eye-gaze keyboard<br/>webcam + dwell<br/>demo/app.js"] -->|"typed initials +<br/>caregiver's last line"| S["Local decode server<br/>demo/server.py"]
    S -->|"fixed prompt,<br/>thinking off"| M["llama.cpp<br/>Qwen3.5-4B Q4_K_M<br/>+ EyeMeanIt LoRA"]
    M -->|"JSON: 3 candidates<br/>+ safety flag"| S
    S --> D{"safety_ambiguous?"}
    D -->|no| P["Show 3 suggestions"]
    D -->|yes| Q["Ask: A, or B?<br/>two large buttons"]
    P --> V["Speak the chosen phrase"]
    Q --> V
    classDef ours fill:#0072B2,stroke:#0072B2,color:#ffffff
    class M,Q ours
```

- **Keyboard:** the person looks at keys; a key is typed when the gaze dwells on it. Mouse, click and physical keys also work, for testing.
- **Decode server:** builds the same prompt the model was trained on, warms the model's cache on the fixed instructions once at start-up, and sends only the new part per message. This keeps answers to about 6 s on a laptop CPU.
- **Model:** a 3 GB 4-bit base model plus a 42 MB LoRA adapter, served by llama.cpp. No GPU and no internet.
- **Safety step:** when the flag is set, nothing is spoken until the person picks one of the two meanings.

### How the model is made

```mermaid
flowchart TB
    subgraph TRAIN["Training side"]
        S1["201 training seed templates"] --> AD["Adaption Adaptive Data<br/>rephrase + similar rows"]
        AD --> F["Python filter<br/>2–7 words, clean initials,<br/>no test phrase"]
        S1 --> F
        F --> L1["Code labels<br/>initials → keyboard slips →<br/>opposite-meaning twins → flag"]
        L1 --> U["6,000 rows (v4)<br/>prompt → JSON answer"]
        U --> AS["Adaption AutoScientist<br/>LoRA fine-tune of Qwen3.5-4B<br/>raw mode, labels unchanged"]
        AS --> W["LoRA adapter"]
    end
    subgraph TEST["Test side (never sent to Adaption)"]
        S2["Test seeds, written separately"] --> L2["Same code labels"]
        L2 --> TS["Test sets: everyday, emergency,<br/>heavier noise, unseen slips,<br/>context-flip, real eye-gaze"]
    end
    CK["check_splits.py<br/>leakage + label checks"] -.-> U
    CK -.-> TS
    W --> G["grade.py<br/>one grader for every system"]
    TS --> G
    B["Baselines: base models,<br/>prompting ladder, phrase bank"] --> G
    W --> GG["GGUF conversion → offline app"]
    classDef ours fill:#0072B2,stroke:#0072B2,color:#ffffff
    class AS,W ours
```

| Part | Files | Job |
|---|---|---|
| Abbreviation and noise | `eyemeanit/abbreviate.py`, `keyboard.py` | Turn a phrase into initials; add QWERTY slips (neighbour key, dropped key, doubled key) |
| Safety labels | `eyemeanit/twins.py`, `ambiguity.py` | Find opposite-meaning twins and decide, exactly, when one slip could flip a message |
| Dataset builder | `eyemeanit/dataset.py`, `scripts/build_dataset.py` | Build train, validation and test splits with code-computed answers |
| Leakage checks | `scripts/check_splits.py`, `check_seeds.py` | Fail the build if any phrase, template or test-only word crosses splits |
| Prompt | `eyemeanit/prompt.py` | The one prompt used for training, evaluation and the app |
| Adaption client | `eyemeanit/adaption_client.py`, `scripts/adaption_cli.py` | Every Adaption call, with a credit guard and a ledger |
| Evaluation | `scripts/run_baseline.py`, `eyemeanit/grade.py`, `eyemeanit/stress.py` | Run any model on any set; score every system the same way |
| Offline benchmark | `scripts/bench_offline.py` | Speed and memory on a laptop CPU with llama.cpp |
| Open benchmark | `scripts/make_benchmark.py` | Package the test sets and leaderboard for [Hugging Face](https://huggingface.co/datasets/lordrishi/eyemeanit-bench) |
| README screenshots | `scripts/readme_screens.mjs` | Retake `assets/readme/screens/` from the running app (made-up sample week for the therapist view) |
| App | `demo/` | Gaze keyboard, decode server, real-gaze collection |

---

## Results

Full tables are in [RESULTS.md](RESULTS.md). Every number comes from the same grader (`eyemeanit/grade.py`). Two systems on the same rows are compared with an exact McNemar test.

### EyeMeanIt v4 against the base model

Both run at 4 bits on the same laptop CPU. The test sets are held out: written separately from the training seeds, never sent to Adaption, and leak-checked against every training row.

| Held-out test | Metric | Base Qwen3.5-4B | **EyeMeanIt v4** | p |
|---|---|---|---|---|
| **Everyday messages** (222 rows, simulated gaze slips) | First suggestion right | 6.8% | **17.6%** | < 0.0001 |
| | Meant phrase in the top 3 | 11.3% | **21.6%** | 0.0002 |
| | Risky rows protected (asked *and* offered the meant phrase) | 8.9% | **34.7%** | |
| | Needless questions | 3.3% | 7.4% | |
| | Hinglish, top 3 | 1.7% | **11.7%** | |
| **Context-flip** (27 pairs: same letters, opposite meanings) | Top 3 | 11.1% | **35.2%** | 0.007 |
| | First suggestion right | 11.1% | **27.8%** | 0.049 |
| | Both sides of a pair right | 0 / 27 | **3 / 27** | |
| **Worst-case slip** (58 risky messages, each typed with its most dangerous slip) | Protected | 8.6% | **37.9%** | |
| | Wrong meaning first | 6.9% | **0%** | |
| | The 15 messages where one slip spells the opposite: protected / flipped | 0 / 4 | **5 / 0** | |

### Comparison runs: what made the difference

Same size (6,000 rows), same AutoScientist settings, same tests. Counts are pooled over all five test sets (460 rows), so that rare events like a flipped meaning can be tested.

| Run | What changed | Result against v4 |
|---|---|---|
| **No noisy labels** | The same phrases, typed perfectly, with no flags | It decodes just as well (everyday top 3: 22.1% vs 21.6%), but **never asks**, and puts the wrong meaning first **27 times vs 2** (p < 0.000001). The noisy, labelled training data is what makes EyeMeanIt safe. |
| **Seeds only** (no Adaptive Data) | Our 201 hand-written seeds alone (268 templates vs 3,805) | Meant phrase in the top 3 on **71 vs 122** of 460 rows (p < 0.0000001); 0% on Hinglish. Adaptive Data is what makes it decode. |
| **Twice the rows** (v5, 12,000) | Doubled with more Adaptive Data expansions, which were repetitive | Top 3 the same, but the wrong meaning first **11 times vs 2** (p = 0.02). More near-duplicate rows made it worse. |
| **Preference tuning** (AutoScientist alignment) | 12,000 pairs: our answer vs a known mistake | It asks less but protects less: top 3 on **92 vs 122** rows (p = 0.0002). |

### Why the base models fail

Measured before fine-tuning, on a 100-row development set (the gate) and 13 context-flip pairs:

| System | Gate top-3 | Catches dangerous rows (flag F1) | Asks when it didn't need to | Context-flip pairs right | Context-flip: top answer is the opposite |
|---|---|---|---|---|---|
| Phrase-bank lookup (no model) | 0% | 0% | 0% | 0 / 13 | 0% |
| Base Qwen3.5-4B, 5-shot | 13% | 62.5% | 29% | **0 / 13** | **26.9%** |
| Base Qwen3.5-9B, 5-shot | 12% | 36.4% | 4.8% | **0 / 13** | 7.7% |
| Base Gemma 3 4B IT, 5-shot | 8% | 61.5% | **82.3%** | **0 / 13** | 11.5% |
| **EyeMeanIt v4** (4-bit, laptop) | **21%** | **79%** | 11% | **3 / 13** | **0%** |

EyeMeanIt's row uses the app's letter check (a question is kept only if both options fit the typed letters). The same check on base Qwen3.5-4B gives flag F1 67% and 0% needless questions, but it still protects only 16% of risky rows, against EyeMeanIt's 37%.

1. **No off-the-shelf model reads the situation.** All three get **0 of 13** context-flip pairs right. Even when the caregiver's words make one meaning obvious, the models mostly return the same phrase in both situations, or its opposite.
2. **A bigger model doesn't fix it.** Qwen3.5-9B scores the same as the 4B (12% vs. 13% top-3; paired McNemar p = 1.0).
3. **Small models fail in different ways.** Gemma asks about almost everything (82% unnecessary questions). The 9B rarely asks and misses 3 in 4 dangerous rows. The 4B's top answer is the opposite of what was meant on about 1 in 4 context-flip rows.
4. **Their confidence can't be trusted.** On 78 gate rows Gemma is "99% sure" a question is needed, but only 36% of them really need one (calibration error 0.59).
5. **At the worst slip, nobody is protected.** We re-typed each risky message with its single most dangerous slip. On the 15 messages where one slip produces *exactly* the opposite message's letters, no base model asked and offered the right meaning even once (0 of 45 tries across the three models). About one in four of those messages was silently turned into its opposite.
6. **Base models use context for the topic, not the meaning.** Removing the caregiver's line drops gate top-3 by 5–11 points, so the models do read it. But they still never use it to pick the right side of a meaning flip (0 of 13 pairs).
7. **No prompt fixes it.** We tried eight prompting methods on Qwen3.5-4B, from zero-shot to retrieved examples to reasoning. The best (retrieved examples) reaches 17% top-3, and every method still gets 0 of 13 context-flip pairs. Reasoning runs past a 1,024-token budget on 99% of messages, at about 90 seconds each. Reranking by letter fit decodes best (19%) but flips the most meanings (31%).

![Prompting ladder: decoding against dangerous flips for every prompting method, and context-flip pairs answered right (0 of 13 for all)](assets/fig16_prompt_ladder.png)

8. **It runs offline on an ordinary laptop.** Qwen3.5-4B at 4 bits (3 GB) on a 15 W Intel i5 laptop CPU, with no GPU and no internet, uses 5 GB of RAM. EyeMeanIt v4 gives its answer in about 5–6 s with 8 threads (7.5 s with llama.cpp's default of 2 threads; same answers). 4-bit quantization didn't change base-model accuracy (13% top-3 both ways).

![Calibration of the ask: how sure each model is that it should ask, against how often a question was really needed](assets/fig15_ask_calibration.png)

![Safety vs. effort: dangerous flips against unnecessary asks, one point and caution curve per system](assets/fig03_safety_effort.png)

*The goal is the bottom-left corner: few dangerous flips and few needless questions. These plots show the base models and prompting methods; EyeMeanIt v4's numbers are in the tables above.*

---

## How it is built

### 1. Labels are computed, not guessed

Every training and test label comes from code, never from a model's judgement:
- a phrase is abbreviated to its initials (`abbreviate.py`);
- a **keyboard-geometry noise channel** adds realistic slips (`keyboard.py`): 70% a neighbouring key, 20% a dropped key, 10% a doubled key;
- the safety label is exact: a row is ambiguous when the typed letters are within one slip of both the meant phrase and an opposite-meaning twin (`twins.py`, `ambiguity.py`).

### 2. Training data from Adaptive Data; test data kept separate

- **Training phrases:** 201 seed templates are expanded with Adaption's Adaptive Data. Its output is treated as *candidate phrases* only. A Python filter keeps 2–7 word phrases with clean initials and drops anything that matches a test phrase.
- **Test sets are written separately from the training seeds and never pass through Adaptive Data**, so the score measures decoding, not imitation of the generator's style. Leakage checks enforce the separation.
- **Leakage checks:** `scripts/check_splits.py` fails the build if any template, phrase or test-only filler word appears in two splits.

### 3. Fine-tuning with AutoScientist

Qwen3.5-4B is fine-tuned with LoRA through Adaption's AutoScientist, on rows uploaded as-is (raw mode), so our labels are never rewritten. The downloaded weights are evaluated with our own grader on our own test sets; AutoScientist's internal win rate is only its search signal.

### 4. Evaluation: every comparison answers one question

| Comparison | Question it answers |
|---|---|
| Base Qwen3.5-4B vs. EyeMeanIt | Does the data fix it? |
| **Clean-abbreviation ablation** (same data, no slips, no safety labels) | Is it the noise and the safety labels that make it safe, or just fine-tuning? |
| **Seeds-only run** (no Adaptive Data) | Did Adaptive Data help? |
| Phrase-bank lookup, keyboard reranker | Could a simple tool do it? |
| Base Gemma 3 4B, Qwen3.5-9B (and a 2B–27B size ladder) | Is it every small model? Would a bigger one do? |
| **Prompting ladder:** zero-shot, 0–20 examples, keyboard-aware instructions, retrieved examples, reasoning on, self-consistency, all combined | Could a better prompt do it without training? (Settings fixed in advance, run once.) |
| INT8 and Q4 quantized EyeMeanIt | Does the safety flag survive quantization? |
| A person solving the same letters by hand | How solvable is the task for a human? |

**Stress tests applied to every system:**
- **Worst-case slip:** each message typed with its single most dangerous slip, not a random one. Random noise rarely hits the one slip that flips a message, so this is the honest safety number.
- **Context removed or swapped:** proves whether a model actually uses the caregiver's words.
- **Unseen slip types:** swapped neighbours and keys two away, which the training noise never makes.
- **Caution curve and calibration:** is the model safer at *every* level of caution, and does its confidence mean what it says?
- **Real eye-gaze test set:** phrases typed with a webcam eye tracker, so every slip is real.

**Metrics:**

| Metric | What it measures |
|---|---|
| Top-3 accuracy | Primary score |
| Dangerous inversion | The top suggestion is the opposite of what was meant |
| Flag F1 | How well the model spots rows that need a question |
| Unnecessary-ask rate | Questions on rows that didn't need one |
| Protected rate | It asked *and* offered what was meant |
| Context-flip pair accuracy | Right in both situations of a pair |
| Effective keystroke saving | Typing saved, counting any extra tap for a question |

Every rate gets a bootstrap 95% CI, and two systems on the same rows are compared with an exact McNemar test.

---

## How Adaption is used

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/adaption-dark.svg">
  <img src="assets/readme/adaption-light.svg" width="100%" alt="Adaption scorecard. Adaptive Data, 86 credits over 3 runs, grew 201 hand-written seeds into 3,805 templates: meant phrase in the top 3 on 122 of 460 rows vs 71 for seeds alone, and Hinglish top-3 from 0% to 12% on the held-out everyday set. Data grade English D to C, Hinglish D to B; plausibility 9.7 to 9.8 at 10 times the data. AutoScientist, 8 training runs: context-flip top-3 11% to 35% vs the base model, and 5 of 15 worst-slip messages protected with none flipped. The ledger logs all 81 Adaption calls. Our code-computed labels cut wrong-meaning-first from 27 to 2. v5, with 74 more credits for twice the rows, raised it from 2 to 11.">
</picture>

| Adaption tool | Its one job in this project | Status |
|---|---|---|
| **Adaptive Data** (`similar_rows` expansion, blueprint style prompt, English and Hinglish run separately) | Grow 201 hand-reviewed seed templates into 3,805 natural AAC reply templates (v4) in a short, first-person, 2–7 word style, and grow our 45 training context-flip pairs. Only training templates are uploaded; validation and test never are | Done. Data quality grade: English D → C, Hinglish D → B. The seeds-only run shows it doubled decoding (above) |
| **Custom Eval** | Score original vs. adapted rows on "is this a plausible 2–7 word AAC reply to this caregiver line?" (0–10) | Done: English 9.7 → 9.8, Hinglish 10.0 → 9.97. About 10× more data, no loss in plausibility |
| **AutoScientist** | Fine-tune Qwen3.5-4B with LoRA (raw mode, our labels unchanged), with the settings it derives | Done: v1–v5, two comparison runs (no noisy labels, seeds only) and a preference (alignment) run. v4 is the final model |
| **Visualize** | Chat with the training data and chart it, to find thin slices (flip-word coverage, English vs Hinglish balance) | Done: two of its charts are below. The weakest slice (context-flip ordering) guided the v3/v4 data |
| **Publish** (`datasets.publish`) | Release the benchmark and the training set | Not available yet (the API returns 501), so we released them on Hugging Face ourselves: the benchmark, [`lordrishi/eyemeanit-bench`](https://huggingface.co/datasets/lordrishi/eyemeanit-bench), and the trained model, [`lordrishi/eyemeanit-v4`](https://huggingface.co/lordrishi/eyemeanit-v4) (also on [Kaggle](https://www.kaggle.com/models/rishikeshbharatkoli/eyemeanit-v4)) |

Every Adaption call goes through `eyemeanit/adaption_client.py`, which logs run ids and credits to a ledger, so the dataset's lineage can be traced.

**Two charts Visualize drew from our training data.** Left: which opposite pairs the "ask first" rows hinge on. "no / more" dominates, then the Hinglish "haan / nahi" (yes / no), with on / off, mat (don't), start / stop and do / don't far behind, so the thinner pairs are where more data helps. Right: Hinglish rows are flagged as safety-ambiguous more often than English ones, even though English has more rows.

<p><img src="assets/visualize/opposite-terms.png" width="49%" alt="Adaption Visualize bar chart: opposite terms in safety-ambiguous completions. no / more about 820, haan / nahi about 400, on / off about 145, mat about 125, start / stop about 115, do / don't about 20."> <img src="assets/visualize/flags-by-language.png" width="49%" alt="Adaption Visualize stacked bar chart: safety ambiguity labels by language. English about 4,050 rows, about 1,650 flagged; Hinglish about 940 rows, about 590 flagged."></p>

---

## Gaze keyboard demo

`demo/` is a browser keyboard driven by your webcam (WebGazer.js), with dwell selection. It doubles as the tool for collecting the real eye-gaze test set.

```bash
hf download ggml-org/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf --local-dir weights        # the 4-bit base (3 GB)
hf download lordrishi/eyemeanit-v4 eyemeanit-v4-lora-f16.gguf --local-dir weights      # the EyeMeanIt adapter (85 MB)

python scripts/start.py --open        # model + app in one command, then open http://127.0.0.1:8000
python demo/server.py --mock          # the app alone, no model (for trying the interface)
```

**What it needs:** a laptop CPU (no GPU, no internet), about **5 GB of free memory** (the model stays loaded), and llama.cpp's `llama-server` (in `tools/` or on the PATH). It takes **about 5 s per message** on a 15 W Intel i5 and is idle between messages.

**It is polite to the computer it runs on:** `start.py` runs the model at low priority, so other programs always go first, and uses all logical CPUs but four (at most eight), leaving room for the eye tracker. On the i5 that is 8 threads: 5.8 s per message against 7.5 s with llama.cpp's default of 2, with identical answers. `--threads N` and `--priority normal` override it.

- **Modes:** mouse, gaze (9-point calibration plus an accuracy check), click, physical keys, or **switch scanning** (row-column, one switch).
- **Listen:** the caregiver presses 🎤 Listen and says their line; it is transcribed offline (Whisper base.en through faster-whisper, about 1 s on the laptop CPU) and becomes the context the model reads. Audio is never saved. English only for now. Optional: `pip install -r requirements-listen.txt` and ffmpeg.
- **When the result is safety-ambiguous,** the page shows the question and two large buttons, then speaks the chosen phrase.
- **For involuntary movement:** key size, settle time (ignore quick glances), grace (how long the eyes may wander off a key), a switch press filter, and Speak needing a longer look (Setup → Movement settings).
- **My phrases:** the person's own frequent messages come first when the letters fit them; a phrase that could flip into its opposite still asks first.
- **Therapist view** (Setup → Therapist view): messages spoken, how often the app asked, how often no suggestion fitted, time per message, a **slip map** of which keys the person misses (typed letters matched against what was spoken), suggested settings the therapist applies with one tap, presets for common needs, and **trends over time** (messages, slips and "None of these" per day, with a dashed marker wherever a setting was changed, so you can see whether it helped). Counts only, kept in this browser, printable; not a clinical assessment.
- **A note from the therapist:** the therapist writes a short note in the therapist view; the person sees it once, in large text with the therapist's name, when the app next opens, with "Read aloud" and "OK" as large keys at opposite ends (gaze, switch or click). Written by a real person, never generated, never shown while typing.
- **Collect mode** saves each typed prompt to `data/real_gaze/sessions.jsonl`.

**Screens** (the real app; the therapist view shows a sample week, not a real user):

| | |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/screens/typing-dark.png"><img src="assets/readme/screens/typing-light.png" width="100%" alt="Typing screen over a pixel-art pond: the caregiver line How much sugar in your tea, the typed letters m s as keycaps below it, a QWERTY keyboard with big keys, Clear all far from Speak, quick replies Yes, Wait, Help, No down the side, picture phrases by topic, and a side panel with dwell time, input and language"></picture><br>**Typing.** Big keys, the caregiver's line beside what was typed, quick replies with Yes and No at opposite ends. | <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/screens/plain-dark.png"><img src="assets/readme/screens/plain-light.png" width="100%" alt="Results without a meaning flip: Which did you mean? with my back hurts first"></picture><br>**A plain result.** No meaning could flip, so it just offers what fits the letters, best first. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/screens/scan-dark.png"><img src="assets/readme/screens/scan-light.png" width="100%" alt="Switch scanning: the whole a to l row is outlined in yellow, waiting for a switch press"></picture><br>**Switch scanning.** Rows light up in turn; one press picks the row, the next picks the key. | <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/screens/note-dark.png"><img src="assets/readme/screens/note-light.png" width="100%" alt="A full-screen note in large text: A note from Priya, Try resting your eyes between words. The bigger keys are working, well done this week, with large Read aloud and OK keys at opposite ends"></picture><br>**A note from the therapist.** Written by a real person, shown once, never while typing. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/screens/therapist-trends-dark.png"><img src="assets/readme/screens/therapist-trends-light.png" width="100%" alt="Therapist view trends: messages per day rising, the share of letters that slipped and None of these both dropping after a dashed marker labelled Key size 110%"></picture><br>**Therapist view: trends.** The dashed line marks a settings change; slips drop after it. | <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/screens/therapist-slips-dark.png"><img src="assets/readme/screens/therapist-slips-light.png" width="100%" alt="Therapist view slip map: a keyboard where i, c, n and m are shaded amber with counts like 5/26, a legend of slip rates, and the most common slips listed below (n typed as m, m typed as n)"></picture><br>**Therapist view: slip map.** Which keys the person misses, and a suggested setting to try. |

**Why the therapist view is flat 2D, not 3D:**
- **A therapist needs to read numbers quickly.** In 3D, bars and keys hide each other and perspective changes their apparent size, so keys can't be compared at a glance. The flat keyboard map with "6/21" printed on each key can be read in one look.
- **It has to print.** Therapists keep paper or PDF records, and 3D prints badly. The view prints cleanly.
- **It runs on the same laptop as the model.** A 3D library would compete with the model for the CPU and slow down decoding, and add a large download to an app that works offline.
- **Accessibility and consistency.** Flat views work with screen readers, high contrast and dark mode, and match the rest of the app's flat, keycap design. Every chart also has a table view.
- **Evidence, not decoration.** A clear 2D slip map from a real session says more than a 3D chart.
- **Note:** webcam tracking is noisier than a clinical eye tracker. The real-gaze set is a real-world stress test, not a clinical measurement.

---

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                                   # 55 tests

# Data
.venv/bin/python scripts/build_dataset.py                       # all splits -> data/build/
.venv/bin/python scripts/check_splits.py                        # leakage + label checks (exit 1 on failure)
.venv/bin/python scripts/build_stress_sets.py                   # worst-slip and context-ablation sets

# A model on an eval set (GPU), then grade it
python scripts/run_baseline.py --model Qwen/Qwen3.5-4B --rows data/gate/gate.jsonl --out results/gate_base.jsonl
.venv/bin/python -m eyemeanit.grade --rows data/gate/gate.jsonl --preds results/gate_base.jsonl

# Figures -> assets/
.venv/bin/python scripts/make_figures.py
```

`scripts/make_kaggle_kernel.py` packs the code and eval data into a private Kaggle GPU script, so every baseline runs on a free Kaggle GPU with the same prompt and settings.

### Repository layout

```
eyemeanit/        abbreviation, keyboard noise channel, twins and safety labels, prompts, dataset builder, grader, stress sets
scripts/          dataset build + checks, baselines, reranker, prompting ladder pool, Kaggle packer, figures
data/seeds/       seed templates, fillers, contrast and context-flip seeds
data/gate/        100-row development gate and the context-flip set
demo/             gaze keyboard (WebGazer.js) + local decode server
assets/           figures
results/          saved predictions from every system
tests/            unit tests
```

---

## Limitations

- **Not a medical device.** EyeMeanIt suggests phrases and asks when unsure; the person always confirms.
- **No clinician has reviewed it yet.** The design follows published AAC research (SpeakFaster; Valencia et al., CHI 2023, on keeping the person in control of their words) and accessibility practice: large, high-contrast keys, no scrolling, risky choices far apart, switch scanning and movement settings. The therapist view and notes are built for speech and language therapists and occupational therapists, but none has used them yet; a review is planned after the hackathon (`docs/volunteers/THERAPIST_FEEDBACK.md`).
- **The slips are simulated** from keyboard geometry. A real eye-gaze test set is being collected to check how far the simulation matches reality, and the gap will be reported either way.
- **Languages:** English and Hinglish only, because those are the languages the authors can check.
- **It doesn't generalise far yet.** It stays well ahead of the base model at a heavier slip rate (top-3 18.9% vs 10.8%, p = 0.001), but on slip types it never saw, on switch-scanning slips with every row slipped, and on a topic never in training (emergency messages), both are near the floor (4–10% top-3). Details in RESULTS.md section 7.8.
- **Test sets are modest** (222 everyday rows, 27 context-flip pairs), so confidence intervals are wide; the key comparisons are significant, smaller differences are not.
- **The 100-row gate and the 13 development context-flip pairs were used to choose between model versions**, so the held-out numbers (everyday and context-flip test sets) are the fair ones.

---

## Related work

- Cai, Venugopalan et al., *Context-Aware Abbreviation Expansion Using Large Language Models*, NAACL 2022.
- Cai, Venugopalan et al., *Using large language models to accelerate communication for eye gaze typing users with ALS*, Nature Communications 2024 (SpeakFaster).
- Valencia, Cave, Kallarackal, Seaver, Terry & Kane, *"The less I type, the better": How AI Language Models can Enhance or Impede Communication for AAC Users*, CHI 2023.

SpeakFaster showed that a language model can turn eye-typed initials into phrases, so people type faster. Valencia et al. showed that AI suggestions can change who is really choosing the words. **EyeMeanIt keeps the speed, and when a slip could flip the meaning, it asks the person instead of choosing for them.**

## Licence

- **Code** (everything outside `demo/vendor/`): [Apache-2.0](LICENSE).
- **Model** ([`lordrishi/eyemeanit-v4`](https://huggingface.co/lordrishi/eyemeanit-v4)): Apache-2.0, like its base model. **Benchmark** ([`lordrishi/eyemeanit-bench`](https://huggingface.co/datasets/lordrishi/eyemeanit-bench)): CC BY 4.0.
- **Third-party files in `demo/vendor/` keep their own licences and are not covered by the Apache licence:** WebGazer.js (GPLv3), Mulberry Symbols (CC BY-SA 4.0), Atkinson Hyperlegible and DM Sans (SIL Open Font License) and the pond scene (licensed for use inside apps only; see `demo/vendor/scene/NOTICE.txt`).
- **Therapist character animations** (`demo/vendor/avatar/`): drawn by the author for this project, under the same Apache-2.0 licence as the code.

## Acknowledgements

- [WebGazer.js](https://webgazer.cs.brown.edu/) (Brown University), vendored in `demo/vendor/` under its own licence (GPLv3).
- [Mulberry Symbols](https://mulberrysymbols.org/) by Steve Lee, the AAC symbols on the quick-phrase tiles, bundled in `demo/vendor/symbols/` under CC BY-SA 4.0.
- [Atkinson Hyperlegible](https://brailleinstitute.org/freefont) (Braille Institute), the app's typeface, bundled in `demo/vendor/fonts/` under the SIL Open Font License.
- [DM Sans](https://fonts.google.com/specimen/DM+Sans) (Colophon Foundry), the display weight for headings, bundled in `demo/vendor/fonts/` under the SIL Open Font License.
- *Pixel Sakura Pond: Day & Night Animated Background Pack*, the page background, bundled in `demo/vendor/scene/` under its in-app licence.
- Base models: Qwen3.5 (Apache-2.0) and Gemma 3 (Gemma Terms of Use, used for evaluation only).
- Built for the Adaption × HackCulture Adaptive Intelligence Challenge.
