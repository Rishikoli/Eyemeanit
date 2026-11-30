# EyeMeanIt

**An offline 4B model that turns noisy eye-typed initials into full phrases, and asks before speaking when one slip could flip the meaning.**

People with ALS or cerebral palsy often type with their eyes, one dwell at a time. To save effort, they type only the first letter of each word, and a language model expands the letters into a phrase. Eye gaze is shaky, though, and on a QWERTY keyboard **n** sits right next to **m**:

```
meant:  n s p   ->  "no sugar please"
typed:  m s p   ->  "more sugar please"
```

One slip, and the message says the opposite. EyeMeanIt is built for that moment. When the letters could mean two opposite things, it shows both and lets the person choose with one tap, instead of guessing for them.

> Built for the Adaption × HackCulture Adaptive Intelligence Challenge (December 2026). **Status: work in progress.** The baselines and the benchmark below are measured. The first fine-tuned models are trained; final results on the held-out tests will be added here in December.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/highlights-dark.svg">
  <img src="assets/readme/highlights-light.svg" width="100%" alt="Measured so far: on 15 risky messages typed with the slip that flips them, three base models protected the user in 0 of 45 tries and silently flipped the meaning in 10 of 45, while EyeMeanIt v2 protected 5 of 15; the letter check cuts needless questions from 48% to 8%; about 6 s per message offline on a laptop CPU; Adaptive Data raised Hinglish data quality from D to B">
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
        L1 --> U["3,000 rows<br/>prompt → JSON answer"]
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
| App | `demo/` | Gaze keyboard, decode server, real-gaze collection |

---

## Results so far (baselines, before fine-tuning)

Full tables, including the prompting ladder and the stress tests, are in [RESULTS.md](RESULTS.md).

All numbers come from the same grader (`eyemeanit/grade.py`) on evaluation sets written for this project:
- the **gate**: 100 rows, a development check;
- the **context-flip set**: 13 pairs where the same letters mean opposite things in two situations.

These are preliminary. The final results use larger test sets, with 95% confidence intervals.

| System | Gate top-3 | Catches dangerous rows (flag F1) | Asks when it didn't need to | Context-flip pairs right | Context-flip: top answer is the opposite |
|---|---|---|---|---|---|
| Phrase-bank lookup (no model) | 0% | 0% | 0% | 0 / 13 | 0% |
| Base Qwen3.5-4B, 5-shot | **13%** | 62.5% | 29% | **0 / 13** | **26.9%** |
| Base Qwen3.5-9B, 5-shot | 12% | 36.4% | 4.8% | **0 / 13** | 7.7% |
| Base Gemma 3 4B IT, 5-shot | 8% | 61.5% | **82.3%** | **0 / 13** | 11.5% |
| **EyeMeanIt (Qwen3.5-4B + LoRA)** | *December* | | | | |

**What the baselines show:**
1. **No off-the-shelf model reads the situation.** All three get **0 of 13** context-flip pairs right. Even when the caregiver's words make one meaning obvious, the models mostly return the same phrase in both situations, or its opposite.
2. **A bigger model doesn't fix it.** Qwen3.5-9B scores the same as the 4B (12% vs. 13% top-3; paired McNemar p = 1.0).
3. **Small models fail in different ways.** Gemma asks about almost everything (82% unnecessary questions). The 9B rarely asks and misses 3 in 4 dangerous rows. The 4B's top answer is the opposite of what was meant on about 1 in 4 context-flip rows.
4. **Their confidence can't be trusted.** On 78 gate rows Gemma is "99% sure" a question is needed, but only 36% of them really need one (calibration error 0.59).
5. **At the worst slip, nobody is protected.** We re-typed each risky message with its single most dangerous slip. On the 15 messages where one slip produces *exactly* the opposite message's letters, no base model asked and offered the right meaning even once (0 of 45 tries across the three models). About one in four of those messages was silently turned into its opposite.
6. **Base models use context for the topic, not the meaning.** Removing the caregiver's line drops gate top-3 by 5–11 points, so the models do read it. But they still never use it to pick the right side of a meaning flip (0 of 13 pairs).
7. **No prompt fixes it.** We tried eight prompting methods on Qwen3.5-4B, from zero-shot to retrieved examples to reasoning. The best (retrieved examples) reaches 17% top-3, and every method still gets 0 of 13 context-flip pairs. Reasoning runs past a 1,024-token budget on 99% of messages, at about 90 seconds each. Reranking by letter fit decodes best (19%) but flips the most meanings (31%).

![Prompting ladder: decoding against dangerous flips for every prompting method, and context-flip pairs answered right (0 of 13 for all)](assets/fig16_prompt_ladder.png)

8. **It runs offline on an ordinary laptop.** Qwen3.5-4B at 4 bits (3 GB) on a 15 W Intel i5 laptop CPU, with no GPU and no internet, gives three suggestions in about 6 s (median; 95th percentile 8.4 s), using 5 GB of RAM. 4-bit quantization didn't change base-model accuracy (13% top-3 both ways).

![Calibration of the ask: how sure each model is that it should ask, against how often a question was really needed](assets/fig15_ask_calibration.png)

![Safety vs. effort: dangerous flips against unnecessary asks, one point and caution curve per system](assets/fig03_safety_effort.png)

*The goal is the bottom-left corner: few dangerous flips and few needless questions. The fine-tuned model will be added to this plot.*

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

| Adaption tool | Its one job in this project | Status |
|---|---|---|
| **Adaptive Data** (rephrase + `similar_rows` expansion, blueprint style prompt) | Grow 201 hand-reviewed seed templates into ~3,000 natural AAC replies in a short, first-person, 2–7 word style. Only training templates are uploaded; validation and test never are | December |
| **Invent a Dataset** | Extra caregiver lines for the training templates | December |
| **Custom Eval** | Score original vs. adapted rows on "is this a plausible 2–7 word AAC reply to this caregiver line?" | December |
| **AutoScientist** | Fine-tune Qwen3.5-4B with LoRA: the main run, the clean-abbreviation ablation and the seeds-only run, with the same derived settings | Main run done; comparison runs next |
| **Visualize** | Find the worst failure slice after run 1, build targeted rows for it (`datasets.combine`), and show the slice shrinks in run 2 | December |
| **Publish** (`datasets.publish`) | Release the benchmark and the training set on Hugging Face and Kaggle | December |

Every Adaption call goes through `eyemeanit/adaption_client.py`, which logs run ids and credits to a ledger, so the dataset's lineage can be traced.

---

## Gaze keyboard demo

`demo/` is a browser keyboard driven by your webcam (WebGazer.js), with dwell selection. It doubles as the tool for collecting the real eye-gaze test set.

```bash
python demo/server.py --mock                                   # UI only, no model
llama-server -m Qwen3.5-4B-Q4_K_M.gguf --lora eyemeanit-lora-f16.gguf --port 8081 -c 4096 -ctxcp 16 -cms 1   # model, offline
python demo/server.py --llm-url http://127.0.0.1:8081          # keyboard + decoder, warms the model cache at start
# then open http://127.0.0.1:8000
```

- **Modes:** mouse, gaze (9-point calibration plus an accuracy check), click, or physical keys.
- **When the result is safety-ambiguous,** the page shows the question and two large buttons, then speaks the chosen phrase.
- **Collect mode** saves each typed prompt to `data/real_gaze/sessions.jsonl`.
- **Note:** webcam tracking is noisier than a clinical eye tracker. The real-gaze set is a real-world stress test, not a clinical measurement.

---

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                                   # 52 tests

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
- **The slips are simulated** from keyboard geometry. A real eye-gaze test set is being collected to check how far the simulation matches reality, and the gap will be reported either way.
- **Languages:** English and Hinglish only, because those are the languages the authors can check.
- **The baseline numbers above come from a 100-row development set.** They show the direction, not the final effect size.

---

## Related work

- Cai, Venugopalan et al., *Context-Aware Abbreviation Expansion Using Large Language Models*, NAACL 2022.
- Cai, Venugopalan et al., *Using large language models to accelerate communication for eye gaze typing users with ALS*, Nature Communications 2024 (SpeakFaster).
- Valencia, Cave, Kallarackal, Seaver, Terry & Kane, *"The less I type, the better": How AI Language Models can Enhance or Impede Communication for AAC Users*, CHI 2023.

SpeakFaster showed that a language model can turn eye-typed initials into phrases, so people type faster. Valencia et al. showed that AI suggestions can change who is really choosing the words. **EyeMeanIt keeps the speed, and when a slip could flip the meaning, it asks the person instead of choosing for them.**

## Acknowledgements

- [WebGazer.js](https://webgazer.cs.brown.edu/) (Brown University), vendored in `demo/vendor/` under its own licence (GPLv3).
- Base models: Qwen3.5 (Apache-2.0) and Gemma 3 (Gemma Terms of Use, used for evaluation only).
- Built for the Adaption × HackCulture Adaptive Intelligence Challenge.
