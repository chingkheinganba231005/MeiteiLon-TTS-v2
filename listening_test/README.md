# Listening test (MOS)

A blind listening test for native Manipuri speakers. It runs in any phone or computer browser, takes about 10 minutes and needs no sign-in. It was built for v1 and is used unchanged in v2, so v1, v2 and the other systems are judged on one scale.

## What a listener does

1. Reads a short welcome (anonymous, about 10 minutes) and ticks consent.
2. Answers three questions:
   - is Manipuri their first language
   - can they read Meitei Mayek
   - are they wearing headphones

   No name, email or age is asked.
3. Rates **2 practice sentences** (not scored).
4. Rates **21 sentences**: they press Play, then pick
   - *How natural does it sound?* 1–5
   - *How correct is the pronunciation, including tone?* 1–5

   The buttons unlock only after the sentence has played to the end.
5. Presses **Send**. If the network fails, they can retry or download their answers.

## Design

| | |
|---|---|
| Sentences | the 40 benchmark sentences (`benchmark/rasa40.json`, Rasa test split, 20 per speaker) |
| Systems | Recordings, MeiteiLon TTS v1, OmniVoice (zero-shot), Indic Parler-TTS, Indic-TTS FastPitch |
| Per listener | 20 scored sentences, 4 per system, no sentence twice, random order |
| Groups | 10; together they cover all 200 (sentence, system) pairs once. A listener gets a random group. |
| Attention check | one recording played backwards. A listener who rates it above 3 on either question is left out. |
| Clips | 24 kHz, trimmed, the same loudness, 64 kbit/s MP3 under random names. `key.json` says which is which. |

The scorecard was checked on these exact clips (`scripts/site_clips.py`, then `meiteilon2.eval.scorecard`). For the v1 clips it gives CER 0.051, WER 0.235, UTMOS 3.41 and pitch correlation 0.685, the same as v1's own measurement (0.049, 0.235, 3.40, 0.684).

## Run it

1. **Make the answer form (once, about 3 minutes).**
   - At forms.google.com, make a blank form, for example "Manipuri listening test answers".
   - Add **one** question of type **Paragraph** (long answer), titled "Answer".
   - In *Settings*, turn off email collection and sign-in, so anyone can answer.
   - In *Responses*, link it to a Google Sheet.
   - Open the three-dot menu, choose **Get pre-filled link**, type `x` in the answer box, press **Get link** and copy it.
2. **Publish:**
   ```bash
   python scripts/publish_listening_test.py --form "<the pre-filled link>"
   ```
   This puts the test on the free static Space `Chingkheinganba/meiteilon-listening-test` and prints the link to share.
3. **Find listeners.** Aim for at least 20 native speakers who finish (two per group); 30 or more is better. For comparison, AI4Bharat's published Manipuri MOS used 3 raters.
4. **Score.** In the Sheet, choose File → Download → Comma-separated values, then run:
   ```bash
   python scripts/listening_test.py score --responses answers.csv --out listening_test/results.json
   ```
   Listeners are kept if they consented, finished, passed the attention check and speak Manipuri as their first language. Each system gets a mean opinion score for naturalness and for pronunciation with a 95% interval. MeiteiLon is compared with every other system by a Wilcoxon signed-rank test on listeners' paired means, with Holm correction.

## Adding v2 later

Rebuild with the v2 clips added as one more system:

```bash
python scripts/listening_test.py build --system v2=bench/v2 ...
```

The salt in `key.json` keeps the existing clip names, and the form keeps working.
