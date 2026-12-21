# MeiteiLon TTS v1: a full review before v2

Repo studied: `manipuri-tts` at commit afd13aa (the same as GitHub `main`).
I read every document (README, ARCHITECTURE, DETAILS, REVIEW_v2, the paper and the tone report) and the code that matters: model, data, text frontend, tone discovery, training, calibration, head refit, benchmark and web export. Where a document and the code differ, this review goes by the code.

---

## 1. What v1 is, in one picture

```
Meitei Mayek text
  │
  ├─ normalizer: numbers become words, punctuation becomes 4 break types, Latin and Bengali are dropped
  ├─ syllable parser: onset / vowel / glide / coda, Apun, Lum Iyek → 41 sound symbols, each with its role
  │
  ├─ MeiteiLon-BERT (3.4M, frozen; trained on about 7M tokens of text)
  ├─ text encoder: 6 Conformer layers, d256, plus speaker+style vector
  │
  ├─ pause predictor: for every space, none / short / long pause
  ├─ duration predictor: frames per sound (one fixed answer per sentence)
  ├─ syllable prosody: tone class (LEVEL/FALL) + 4 pitch points per rhyme (flow, 10 steps)
  │
  ├─ mel decoder: flow matching, 10 ConvNeXt blocks d384 (25.8M), 32 steps (16 in the apps)
  └─ vocoder: NVIDIA BigVGAN-v2 24 kHz (about 114M params, pretrained, never fine-tuned)
```

- **Training:** one model, everything trained together for 150k steps on one A100, with alignment learned on the fly (MAS). 42.9M trainable parameters.
- **Data:** Rasa Manipuri only: 2 studio speakers (F 27.5 h, M 23.6 h), 23,484 training clips, styles = Wikipedia, news, book, conversation, names, app prompts and 6 emotions.

## 2. Results it reached (40 Rasa test sentences)

| system | CER ↓ | WER ↓ | UTMOS ↑ | pitch match ↑ |
|---|---|---|---|---|
| real recordings | 0.049 | 0.240 | 3.81 | |
| recordings through the vocoder | 0.050 | 0.249 | 3.80 | 0.994 |
| **MeiteiLon TTS v1** | **0.045** | **0.228** | 3.36 | **0.674** |
| OmniVoice (zero-shot, cloned voice) | 0.096 | 0.254 | **3.96** | 0.447 |
| Indic Parler-TTS | 0.181 | 0.434 | 2.87 | 0.306 |
| Indic-TTS FastPitch | 0.124 | 0.307 | 2.38 | 0.359 |

In plain words: v1 is the **clearest** Manipuri TTS and follows a native speaker's **melody** best. It is **not the most natural-sounding**: UTMOS 3.36 against 3.81 for the real recordings. The vocoder is not to blame (it loses almost nothing: 3.80), so the gap is in what the acoustic model produces.

**Update:** with every clip trimmed the same way, OmniVoice is clearer than v1 to both recognizers ([FINDINGS.md](FINDINGS.md), sections 1 and 2). v1 still follows the melody best.

Tone: synthesized syllables land in the same tone class as the recording 79.5% of the time (ceiling 98.6%).

---

## 3. Decisions that were right, and v2 keeps

| decision | why it was right (evidence) |
|---|---|
| **Read Meitei Mayek directly with a syllable parser** (no Bengali script, no pronunciation dictionary) | The script already shows the syllable structure. The parser also leaves the "silent inherent vowel" in loanwords to the model, which learned it: 21 ms after ꯔ inside a word vs 85 ms after ordinary consonants, even for unseen loanwords like "supermarket". A hard rule would have broken native words like ꯂꯩꯔꯕ. |
| **Model pauses between words explicitly** (none / short / long at every space) | Pause F1 0.69–0.73 vs 0.11 if you only pause at punctuation. Most real pauses fall at plain spaces. |
| **Find tone in the recordings, and keep it only if it repeats** | Classes were accepted only if two random halves of the corpus agreed (kappa 0.548 vs about 0 shuffled). This is a careful, honest method; the 4,900-word lexicon is a real asset. |
| **A strong evaluation setup** | A fixed benchmark, a Manipuri speech recognizer for CER/WER, UTMOS, DNSMOS, pitch match, recordings scored as a ceiling, and a tuner that changes a setting only if a paired test says the gain is real. |
| **Admit what didn't work** | Quality classes gave under 0.04 UTMOS, so they were not used. The overfit heads were found and repaired. |
| **Colab-proof engineering** | Resumes after a disconnect, atomic checkpoints, ONNX export checked against PyTorch, a JS frontend that matches Python on 35,000 texts. This is why the phone app worked first time. |

---

## 4. What holds back naturalness, emotion and fluency

These are the real bottlenecks, most important first. Each one is visible in the code or the numbers.

### 4.1 A small model, trained from zero, on two voices
The mel decoder (25.8M) learned *everything* about how speech sounds from 51 hours of two people. Modern natural-sounding systems start from models trained on tens of thousands of hours. This is the main reason for UTMOS 3.36 vs 3.81. OmniVoice, which has never been trained on Manipuri, already sounds more natural (3.96). It is less clear (CER 0.096) and follows the melody less well (0.447).

### 4.2 The rhythm is the same every time (fixed durations)
- The duration predictor gives one answer per sound, trained with squared log error. That gives the *typical* length. The code even needs a correction factor (`dur_scale`) because this choice makes speech come out too fast on smaller models.
- Pauses: the most likely class is picked (argmax), and the pause biases had to be calibrated because argmax under-pauses.
- Only the mel noise and the 4 pitch points are random. So every reading of a sentence has the same timing, and the timing is an "average speaker". This is a well-known cause of flat, robotic delivery.

### 4.3 Melody is only pitch, and only 4 straight-line points per syllable
- Each syllable's rhyme gets 4 log-F0 points, joined by straight lines, and the decoder is told that curve exactly.
- Syllables under 50% voiced give no target.
- **Loudness, voice quality (breathy, tense, shaky) and speaking rate are not modelled at all.** The model only gets them through the style label. Yet anger, fear and happiness live largely in loudness, tempo and voice quality, not only pitch.

### 4.4 Emotion is just a label
- `speaker + style` is one vector added everywhere (`global_cond` in acoustic.py).
- Nothing controls intensity (a little happy vs very happy), and nothing mixes emotions.
- Speaker and emotion are tangled in one vector, so emotion can't move to a new voice.
- Each emotion is a small slice of two speakers' data. The app's "moods" are exactly these labels.

### 4.5 One sentence at a time
- The encoder sees only one sentence.
- `synthesize.py` splits long text at full stops (and at commas after 30 words) and glues the pieces with fixed silences: 0.30 s, or 0.35 s after a question or exclamation.
- So each sentence starts fresh, with the same pitch reset, and paragraphs sound like a list of separate sentences.
- No context from the previous sentence reaches the model.

### 4.6 The text-to-prosody parts memorised the training data
- Best validation step of each head, out of 150k: pause head 10k, pitch-contour head 14k, tone head 36k. After that they memorised (330 passes over 22k clips).
- It was repaired afterwards by refitting the heads (`refit_heads.py`). The cause is simply too little varied data for predicting prosody from text.

### 4.7 Text understanding is tiny
- MeiteiLon-BERT is 3.4M parameters trained on about 7M tokens.
- For words not in the tone lexicon, tone is guesswork: a probe on the BERT's features reaches AUC 0.61 against 0.65 for a random copy, so the BERT adds nothing for unseen words.
- 13% of test syllables are in unseen words, and the lexicon covers only about 59% of syllables.
- We now have MeiteiLon-2B, trained on far more Manipuri text: a much stronger text model to draw on.

### 4.8 The tone classes may be partly "emphasis", not only lexical tone
- The FALL class's average contour is +1.0 +1.0 +0.9 +0.5 semitones: mostly *higher*, with only a small fall at the end.
- BIC kept improving up to K = 5 classes; K = 2 was chosen because the literature says two tones.
- Kappa 0.548 is moderate, word roots keep their class only 67.5% of the time, and no native speaker has checked the lexicon.
- So the labels likely mix lexical tone with stress or emphasis. v2 should use them as a **soft hint**, not force them.

### 4.9 The vocoder was never adapted, and it is the slowest part on phones
- The BigVGAN fine-tune on the model's own mels ran out of memory on the L4 and was never finished.
- It is also the biggest single cost: in the browser, about half of the synthesis time is the vocoder (about 114M params).
- Measured with the app's own code (4 CPU cores): 1.7 s of compute per 1 s of speech.

### 4.10 The data pipeline only works for studio audio
These steps are fine for Rasa but will break on IndicVoices (noisy rooms, phone microphones, hundreds of speakers):
- pause detection = 35 dB below the loudest frames
- edge trimming at 40 dB
- no loudness normalisation
- no denoising or quality filter
- fixed F/M pitch ranges

### 4.11 Naturalness has never been measured by people
- No listening test has been run; one is prepared in `scripts/listening_test.py` but has never been used.
- UTMOS is not trained on Manipuri: it even rates OmniVoice above the real recordings.
- The benchmark is 40 sentences.
- The recognizer likes even pacing: v1's CER is *lower* than the real recordings'.
- We can't claim "more natural" in v2 without a real listening test.

---

## 5. Smaller code-level notes (checked line by line)

The code is careful overall. No bugs were found that would change the published numbers. Points worth knowing for v2:

- **Alignment speed:** alignment (MAS) is copied to the CPU and run with numba every training step. It is fine at this size but becomes a bottleneck with 10× more data.
- **Guidance:** classifier-free guidance drops the text *and* the pitch curve together, so guidance also exaggerates the pitch curve. v1 uses a strength of 1.5.
- **Quality classes:** `final.yaml` trained *with* 5 quality classes, but inference uses class "unknown" because the gain was too small. The released model therefore carries an unused embedding.
- **Decoder steps:** 32 Euler steps by default, 16 in the apps. Sway sampling exists but is off.
- **Normalizer:** Latin and Bengali characters are silently dropped (reported as "unknown"), so English words, brand names and URLs are skipped.
- **Number words:** the code marks them `NUMBER_WORDS_NEED_REVIEW = True`. They still need a native-speaker check.

---

## 6. What this means for v2

This follows the plan we agreed. Nothing new is added; this is where each finding lands.

| v1 limit | v2 answer (from the agreed plan) |
|---|---|
| 4.1 small model, 2 voices | Start from a large pretrained speech model. The bake-off decides between OmniVoice, F5-TTS and CosyVoice. OmniVoice already reads Meitei Mayek and sounds the most natural, so it starts as the favourite. F5-TTS needs Mayek added to its character list; CosyVoice's text tokenizer splits Mayek into many small byte pieces. |
| 4.2 fixed rhythm, 4.3 pitch only | Use a model that generates rhythm, pitch, loudness and voice quality together, with sampling (flow and LM-based models do). Keep the v1 pause and pitch metrics to check it. |
| 4.4 emotion = label | Learn emotion from many speakers and other languages' emotion data. Control it with an intensity setting, and keep it separate from the voice. |
| 4.5 one sentence at a time | Read with the previous sentence as context (paragraph reading). |
| 4.6 memorising, 4.10 studio-only data | More, varied data: Rasa + IndicTTS + IndicVoices-R + filtered IndicVoices. Add a new cleaning step (loudness normalisation, quality filter, transcript check with our STT, pauses by voice activity). |
| 4.7 tiny text model, 4.8 tone | MeiteiLon-2B as the text understanding. The tone lexicon goes in as a soft hint, not a forced label. |
| 4.9 vocoder | Adapt the vocoder (or use the base model's own) on our data; then distil to fewer steps for phones. |
| 4.11 no human test | Step 1 of the plan: a listening test of v1, real recordings and OmniVoice with native speakers, so v2 has a real target to beat. |

**Kept from v1 as they are:**
- the syllable parser and normalizer
- the benchmark, tuner and paired-test rules
- the tone lexicon
- Colab-proof training
- the ONNX parity checks
- the app integration

**Lesson for the new run:**
- Watch each part's validation loss, not just the total; v1's best ASR step was 50k of 150k.
- Choose the final checkpoint by CER **and** a listening check, not by loss alone.
