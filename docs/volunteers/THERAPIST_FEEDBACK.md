# Expert feedback session (speech-language therapist, special educator, OT)

**About 30 minutes. No patient data is involved:** the expert tries the app themselves and gives their professional view. If they bring a client who wants to try it, use the volunteer consent note and codes (`VOLUNTEER_INFO.md`); for anyone under 18, a parent or guardian must agree as well.

## What to send beforehand (copy and adapt)

> Hello, I'm building EyeMeanIt, a free, offline typing aid for people who use eye gaze or switches, for example people with cerebral palsy or ALS. It turns the first letters of each word into full messages, and when one slip of the eye or switch could flip a message into its opposite ("no sugar" vs "more sugar"), it asks before speaking. Could I have 30 minutes of your professional feedback? You'd try it on a laptop; nothing about your clients is recorded.

## Session plan

1. **2 min: the idea.** Show "no sugar" → "more sugar" and the "A, or B?" question.
2. **10 min: they try it.** Mouse dwell first, then eye gaze (calibrate), then switch scanning (Space bar as the switch). Type 3–4 short messages each.
3. **5 min: settings.** Key size, settle time, grace, switch press filter, "Speak needs a longer look".
4. **5 min: therapist view** (Setup → Therapist view), after the messages they typed in step 2: the counts, the slip map, the suggested settings and the presets. Ask them to apply one suggestion and say whether they agree with it.
5. **10 min: questions** (below). Write their answers in their own words.
6. **3 min: permission.** Ask whether you may quote them, and how (name and role, role only, or not at all).

## Questions

**Fit**
1. Which of your clients could use initial-letter typing? Which couldn't, and why (literacy, vision, fatigue, motor control)?
2. Is the "ask before a meaning flip" step helpful, or would it slow people down too much? When should it never ask?

**Access**
3. For people with cerebral palsy: are the eye-gaze settle time and grace enough for involuntary movements? What values would you start with?
4. For switch users: is row-column scanning the right default? What scan speed? Should "Clear all" and instant replies need a confirm press?
5. Are the quick replies (Yes / Wait / Help / No, or Haan / Ruko / Madad / Nahi) the right ones? What's missing?

**Language and daily life**
6. Is Hinglish support useful for your clients? Which phrases would they actually type every day?
7. What would make a family or school actually keep using it after the first week?

**Safety**
8. Which meaning flips worry you most in real care (medicine, pain, positioning, calling for help)?
9. Anything in the app that could cause harm or confusion?

**Therapist view**
10. Would you use this report? How often (each session, weekly)?
11. Is the slip map useful for choosing settings? Are the suggestions and presets sensible starting points, and what would you change?
12. What is missing that you track today (fatigue over a session, time of day, accuracy by input method)?
13. Would you leave a short note for a client in the app ("A note from …")? What would you write, and how often?

## After the session

- Save notes as `docs/volunteers/feedback/E01.md` (use codes; record names only with permission). This folder isn't published unless the expert agreed to be quoted.
- Turn concrete requests into issues; mention what changed because of the feedback in the README ("Expert feedback").
