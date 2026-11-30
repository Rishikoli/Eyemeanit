# Running a real-gaze session (for the organiser)

One volunteer, about 15–20 minutes, about 34 phrases. The data goes to `data/real_gaze/sessions.jsonl`, on this laptop only.

## Before the first session

- [ ] Write the ~100 prompts in `data/real_gaze/prompts.json`. Everyday AAC replies, 2–7 words, about a third with a meaning-flip twin (no/more, on/off, start/stop, do/don't). Numbers written as words. **Not** copied from the training seeds; `check_splits.py` checks this.
- [ ] Print or share `VOLUNTEER_INFO.md`.
- [ ] Prepare a list of codes, P01, P02, … **Don't write names next to them.** If a volunteer wants their data deleted later, they give you their code.

## Each session

1. **Start the page.** Collect mode doesn't need the model:
   ```bash
   cd ~/EyeMeanIt && .venv/bin/python demo/server.py --mock
   ```
   Then open http://127.0.0.1:8000 in Chrome.
2. **Set up:**
   - a quiet room with light **in front of** the volunteer, not behind them;
   - the laptop on a table, the face 50–70 cm from the screen;
   - glasses on are fine.
3. **Input → Eye gaze**, then **Calibrate**: 9 dots, 5 clicks each. Then the 3-second accuracy check.
   - If the error is bigger than about one key width, calibrate again.
4. **Tick "Collect test data"**, enter the volunteer's code, and let them read and accept the consent note **themselves**.
5. **Round 1, slow:** set the dwell slider to **1000 ms**. 17 phrases.
6. **Round 2, fast:** set the dwell slider to **600 ms**. 17 phrases. *(These two speeds give the speed vs. safety comparison, U5.)*
7. **For each phrase:**
   - The volunteer types the first letters by eye. Delete and Clear are hidden in collect mode: **slips stay in**.
   - Press **Save ✓**, or **Skip** if the tracking clearly broke (for example, they looked away).
8. **Quick check after the session:**
   ```bash
   .venv/bin/python scripts/real_gaze.py stats
   ```

**Each volunteer automatically starts at a different prompt** (P01 at prompt 1, P02 at 35, P03 at 69, …), so **3 volunteers × 34 phrases cover all 100 prompts**. Use the codes P01, P02, P03 in that order.

## Withdrawal

```bash
.venv/bin/python scripts/real_gaze.py withdraw P04
```
This deletes all of that volunteer's rows and keeps a `.bak` copy. Delete the copy too once you're sure.

## Targets

- **Now:** 3 volunteers × 34 phrases = 102 rows, every prompt typed once.
- **Minimum for a solid result:** 5 volunteers × 34 phrases = 170 rows.
- **Good:** 10 volunteers = 300 rows.

Only rows typed in **Eye gaze** mode count toward the real-gaze test set.
