# Findings, step 1 onwards

A running log of what was measured, on what, and what it changed. Everything here ran on a CPU
with real data. Newest sections at the bottom.

## 1. The scorecard on the 40 listening-test sentences

`benchmark/scorecard_rasa40.json`: the 40 listening-test sentences (Rasa test recordings, 20
female and 20 male), as the listening-test clips (`scripts/site_clips.py`). Recognizers hear every
clip with its silent edges trimmed (section 2).

| system | CER | WER | CER (STT) | WER (STT) | UTMOS | UTMOS p10 | clips < 3.0 | DNSMOS | time / rec. |
|---|---|---|---|---|---|---|---|---|---|
| recordings | 0.047 | 0.233 | 0.045 | 0.233 | 3.79 | 3.21 | 7 % | 3.24 | 1.00 |
| v1 | 0.049 | 0.228 | 0.049 | 0.242 | 3.41 | 2.87 | 17 % | 3.26 | 1.01 |
| OmniVoice | **0.039** | **0.189** | **0.031** | **0.165** | **3.91** | **3.39** | **0 %** | **3.41** | 0.87 |
| FastPitch | 0.073 | 0.264 | 0.075 | 0.278 | 2.36 | 1.91 | 95 % | 3.08 | 1.09 |
| Parler | 0.184 | 0.436 | 0.180 | 0.412 | 2.87 | 1.93 | 57 % | 3.21 | 1.13 |

Melody and tone (section 3), against the real speaker:

| system | pitch corr | pitch RMSE (cents) | tone AUC | tone gap (st) | syllable height corr | syllable contour RMSE (st) | pitch movement (st) |
|---|---|---|---|---|---|---|---|
| recordings | | | 0.700 | 2.01 | | | 3.58 |
| v1 | **0.685** | **245** | **0.746** | **2.03** | **0.555** | **3.00** | 2.97 |
| OmniVoice | 0.448 | 335 | 0.667 | 1.55 | 0.347 | 3.76 | **3.43** |
| FastPitch | 0.358 | 327 | 0.679 | 1.19 | 0.254 | 3.47 | 2.11 |
| Parler | 0.311 | 343 | 0.619 | 0.93 | 0.184 | 3.70 | 2.63 |

Before trimming, the recordings matched v1's published scores (CER 0.049, WER 0.240, UTMOS 3.81,
DNSMOS 3.25). In short:
* **OmniVoice** (zero-shot, not fine-tuned by us) is the clearest and most natural, with no
  bad clips. Its tones are weaker than the real speaker's, and its syllable melody agrees with the
  real speaker only as much as another person's would (section 4).
* **v1** has the best tone and melody, but 17 % of its clips sound clearly worse than they should,
  and its melody is flatter than the speaker's.

## 2. IndicConformer drops first words after silence

v1's benchmark gave OmniVoice CER 0.096 and FastPitch 0.124. The listening-test copies of the
same clips score 0.060 and 0.071. Those copies have their silent edges trimmed. IndicConformer
(NeMo, per-feature normalization) often drops the first word or two when a clip starts with silence
or noise. CER by how the edges are handled:

| system | IndicConformer as is | trimmed | trimmed + 50 ms | STT as is | trimmed | trimmed + 50 ms |
|---|---|---|---|---|---|---|
| recordings | 0.050 | 0.046 | 0.047 | 0.046 | 0.045 | 0.045 |
| v1 | 0.051 | 0.051 | 0.049 | 0.050 | 0.053 | 0.049 |
| OmniVoice | 0.060 | 0.044 | **0.039** | 0.032 | 0.033 | 0.031 |
| FastPitch | 0.071 | 0.070 | 0.073 | 0.077 | 0.080 | 0.075 |
| Parler | 0.181 | 0.178 | 0.184 | 0.176 | 0.174 | 0.180 |

Adding silence back (0.1 s of zeros, or 0.25 s of faint noise) made every system worse; the
level of the clip made no difference. The scorecard now trims every clip, keeping 50 ms of edge,
before both recognizers. With that, OmniVoice is as clear as the recordings to IndicConformer and
clearer to MeiteiLon STT. v1's claim to be the clearest system rested partly on this habit of
the recognizer.

## 3. A tone measure that works on any system

v1's tone score (79.5 %) used v1's own aligner, with the recordings' timing forced on the model,
so it could not be computed for normal synthesis or for other systems. `meiteilon2/eval/tone.py`
finds syllables in the audio itself with CTC forced alignment (MeiteiLon STT, 20 ms frames), then
uses v1's syllable pitch features.

Check against ground truth: v1 knows the exact timing of everything it says. On 12 sentences
(262 syllables), the aligner's syllable starts are within 19 ms of v1's on median and within
40 ms for 83 % of syllables. Rhyme starts are off by 17 ms on median, with no bias (2 ms).

How real speakers do it, on the 300 held-out Rasa recordings (`rasa300`, 150 female, 150 male):

| | all | female | male |
|---|---|---|---|
| tone AUC (FALL above LEVEL; 0.5 = no difference) | 0.724 | 0.734 | 0.720 |
| tone gap, semitones | 2.03 | 1.67 | 2.37 |
| pitch movement (SD within an utterance), semitones | 3.41 | 3.00 | 3.82 |
| syllables with enough pitch to measure | 95 % | 97 % | 93 % |

The lexicon's classes are clearly present in real speech, so the measure is working, and these are the
targets for v2. (The lexicon was found in Rasa's training recordings of the same two speakers; these
sentences were held out.)

## 4. Where v1's tone goes wrong (in progress)

**The tone class is not the problem.**

* On 12 sentences with v1's plan recorded, the decoder follows the planned pitch (correlation 0.87
  between planned and produced pitch).
* v1's tone head picks the lexicon's class for only 64.5 % of the syllables the lexicon knows.
  But forcing the lexicon's classes into v1 changes almost nothing. On the 40 sentences, same
  seed, scored against the real speaker:

| | v1, own tones | v1, lexicon tones | real speaker |
|---|---|---|---|
| tone AUC | 0.740 | 0.738 | 0.700 |
| tone gap, semitones | 2.00 | 2.06 | 2.01 |
| syllable height, correlation with the real speaker | 0.550 | 0.560 | |
| syllable contour RMSE against the real speaker, semitones | 3.03 | 2.97 | |
| pitch movement, semitones | 2.99 | 3.01 | 3.58 |
| CER (STT) | 0.055 | 0.054 | |

The per-sentence difference in syllable-height correlation is +0.008 (95 % interval −0.008 to
+0.025). v1 already makes FALL syllables higher than LEVEL ones by as much as the real speaker does.

**v1's average melody is within human variation.** 29 sentences in Rasa's test set were read by
both speakers. Between the two, syllable heights correlate at 0.34. v1 against the speaker it
imitates: 0.55.

**What differs is the shape, in specific places.** Same sentences, syllable by syllable, v1
against the real speaker (`python -m meiteilon2.eval.tone`; semitones; ≠ marks a difference whose
95 % interval, resampling sentences, excludes 0):

| position | syllables | height (real / v1) | slope (real / v1) | curvature (real / v1) | local height (real / v1) |
|---|---|---|---|---|---|
| word-initial | 376 | −0.03 / −0.02 | −1.12 / −0.92 | −0.68 / −1.05 | −0.32 / −0.34 |
| word-medial | 318 | +0.10 / +0.15 | −1.04 / −1.16 | −2.06 / −2.82 | +0.25 / +0.38 |
| word-final | 312 | +0.03 / +0.19 | −1.11 / −0.41 ≠ | −3.48 / −1.01 ≠ | −0.03 / +0.07 |
| before full stop | 29 | −0.60 / −1.39 | −0.80 / −0.58 | −0.47 / −0.01 | −0.01 / −0.54 |
| before comma | 18 | +0.32 / −0.11 ≠ | −3.30 / −3.29 | −3.51 / −2.72 | +0.54 / −0.20 ≠ |

* **Word endings are flattened.** The real speaker's last syllable of a word rises and falls
  (curvature −3.5); v1's barely moves (−1.0). Word endings carry the suffixes (ꯒꯤ, ꯅ, ꯗ, ꯕ, ꯁꯤꯡ),
  so this is heard in almost every word.
* **No lift before a comma.** The real speaker keeps the pitch up before a comma (+0.5 above the
  neighbours), signalling that more is coming; v1 drops it (−0.2).
* **Everything is squeezed.** v1's syllable features vary 17 to 27 % less than the real speaker's
  (standard deviation of height 2.26 against 2.85, slope 4.13 against 4.97, curvature 9.0
  against 12.3).

**More randomness does not help.** Raising v1's prosody temperature from 0.8 to 1.0 leaves
the pitch movement at 3.05 semitones (0.8: 2.99; real speaker 3.58) and every tone line within
0.03 of the default. The flattening is learned into the prosody model, not a sampling setting.

Next: the same on all 300 held-out sentences (109 commas, 20 questions), with v1's plan recorded,
to see whether the flattening is in the plan or comes from the decoder.

## 5. Fuzzy audio (in progress)

Most v1 clips sound clean, but some sound as if recorded through a poor microphone.

* It is a tail, not the average: 7 of 40 v1 clips score UTMOS below 3.0 (recordings 3, OmniVoice
  0), and the worst sit up to 1.3 below their own recording.
* **Not copied from the recordings.** All 300 real Rasa test recordings in rasa300 score UTMOS
  3.16 or more: mean 3.96, low tenth 3.62, none below 3.0 (female 4.05, male 3.88; book, news
  and Wikipedia reading 3.86 to 3.98, conversation 4.00). The step 2 data survey checks whether
  the training recordings have a poor tail.
* **Not the vocoder.** The recordings through v1's vocoder score UTMOS 3.80 against 3.81 (v1's
  benchmark, full precision). The half-precision copy in the web demo and the apps, on 16 of
  the recordings, loses 0.035 on average (one clip lost 0.45).
* **Three kinds of bad clip.** Each of three sentences was spoken 6 times by v1 (ONNX, 32 steps)
  with different random seeds:

| sentence | UTMOS over 6 seeds | mean | recording | kind |
|---|---|---|---|---|
| MNI_M_UMANG_00036 | 2.46 to 3.13 | 2.79 | 3.89 | the text: bad every time |
| MNI_F_WIKI_01066 | 2.76 to 3.66 | 3.10 | 4.20 | the text: bad most of the time |
| MNI_F_BOOK_00922 | 3.45 to 4.25 | 3.86 | 4.34 | the random draw: the listening-test clip (3.11) was unlucky |

1. **A text bug.** MNI_M_UMANG_00036 is full of dotted abbreviations (ꯑꯥꯏ.ꯗꯤ., ꯏ.ꯑꯦꯐ.ꯄꯤ.ꯑꯣ.). v1's
   normalizer read every dot as a full stop, so each letter was spoken as a sentence of its own,
   with a pause after it. 13 of 340 Rasa test sentences have such abbreviations. Fixed in the v2
   frontend: dots inside a chain of Meetei Mayek letters are word boundaries (the Meetei full stop
   is ꯫).
2. **Text unlike the training data.** MNI_F_WIKI_01066 is full of English loanwords with
   consonant clusters (ꯃꯥꯎꯟꯇꯦꯟ ꯏꯟꯁꯇꯤꯇ꯭ꯌꯨꯠ, ꯂꯤꯊꯤꯌꯝ ꯑꯥꯢꯌꯟ, ꯕꯦꯇ꯭ꯔꯤ). Two voices and 51 h of
   Rasa do not cover them well; v2's training set adds 450 h with many speakers.
3. **The random draw.** For the same sentence, UTMOS varies by about 0.3 (standard deviation)
   from seed to seed. Any sentence can come out worse than it should.

## 6. How clean is each speech source? (step 2 survey)

60 random clips per source (6 random blocks of the training files; `python -m meiteilon2.data.survey`,
per-clip rows in `benchmark/survey/`). MeiteiLon STT was trained on IndicVoices, so its error on
the IndicVoices sets is optimistic; on Rasa and IndicTTS it is a fair check of the transcripts.

| source | hours | speakers | UTMOS | below 3.0 | DNSMOS signal / background | bandwidth | transcript error (STT CER, median) |
|---|---|---|---|---|---|---|---|
| IndicTTS Manipuri | 21 | 2 | 4.17 | 0 % | 3.45 / 4.12 | 17 kHz | 0.048 (after Bengali-to-Mayek conversion) |
| Rasa | 51 | 2 | 3.73 | 18 % | 3.55 / 4.12 | 20 kHz | 0.013 |
| IndicVoices-R | 24 | 127 | 2.43 | 95 % | 3.37 / 3.99 | 20 kHz | 0.037 |
| IndicVoices | 406 | many | 2.11 | 90 % | 3.28 / 3.47 | 8 kHz (28 % phone band) | 0.025 |

* **Rasa and IndicTTS are studio quality.** Rasa's low clips are all emotion recordings (anger
  2.85, disgust 2.76; reading and conversation 3.96 to 4.04), with clean background and full band.
  UTMOS marks down shouted and emotional speech, so these are not bad recordings, and
  emotional clips must be judged against other emotional clips.
* **IndicVoices-R is not studio quality.** It is IndicVoices passed through a restoration model:
  the background is clean and the band is full, but the voice itself scores low (signal 3.37
  against Rasa's 3.55; UTMOS above 3.5 for 2 % of clips). It is 97 % unscripted talk, and its
  clips are cut with no silence before or after the speech.
* **IndicVoices is field recording**: 16 kHz, 28 % phone band (those clips score UTMOS 1.82),
  noisy background (3.47), quiet (−31 dB).
* **So the clean data is about 72 hours from 4 voices** (Rasa and IndicTTS), not 450. Trained
  on as-is, the IndicVoices sets would teach the model the "bad microphone" sound of the worst v1 clips.
  They are still the only source of many speakers and of real unscripted speech, so v2 uses
  them only with a recording-quality label the model is conditioned on (and generates with the
  clean label), and checks on the scorecard that the clean voices do not get worse.

## 7. How long a sentence lasts: a better rule than OmniVoice's

OmniVoice fixes the length of a sentence before it speaks: character weights times the speed of one
reference clip. Fine-tuning cannot change that rule. It makes most sentences too short, and it is why
OmniVoice loses to v1 on speaking time (0.87 against 1.01 on the 40 sentences).

`meiteilon2/omni/length.py` predicts the length from the syllable parser instead (a weight per
consonant, vowel, off-glide, coda, word and pause; a speed per speaker and style), fitted on 23,401
Rasa training clips whose text is in no test set. Against the real length on the 300 held-out
sentences:

| | median ratio | average error | within 10 % |
|---|---|---|---|
| OmniVoice's rule | 0.92 | 11.8 % | 48 % |
| v1 (its produced audio) | 0.97 | 9.4 % | 65 % |
| length model, speaker and style known | **1.00** | **8.2 %** | **69 %** |
| length model, speaker only | 1.01 | 10.5 % | 56 % |

It needs the style: speaking speed differs between conversation, news and book reading, and without
the style the model is worse than v1. This is the length only; how the time is shared between the
words is still up to the speech model.

## 8. OmniVoice trained on a little Rasa speech (CPU trial 1)

The whole pipeline, end to end on a CPU: 320 Rasa clips (34 minutes, 2 voices, no emotional styles), 150 steps
in 54 minutes, learning rate 2e-5, everything trained except the text embedding table (457 of 613 million weights). Then 40 sentences spoken by OmniVoice before and after,
with the same settings for both (16 steps, the length model of section 7, the same seeds). Rows in
`benchmark/scorecard_trial1.json`.

**Held-out loss went down at every level.** 30 clips the model never saw, the same masks for both:

| audio hidden | before | after |
|---|---|---|
| 30 % | 2.967 | 2.882 |
| 60 % | 4.055 | 3.918 |
| 90 % | 5.453 | 5.220 |
| mean | 4.158 | 4.007 |

**The speech itself is about the same, and flatter:**

| | recordings | v1 | before | after |
|---|---|---|---|---|
| CER / CER (STT) | 0.047 / 0.045 | 0.049 / 0.049 | 0.035 / 0.034 | 0.040 / 0.035 |
| WER / WER (STT) | 0.233 / 0.233 | 0.228 / 0.242 | 0.182 / 0.189 | 0.192 / 0.189 |
| UTMOS / low tenth | 3.79 / 3.21 | 3.41 / 2.87 | 3.87 / 3.45 | 3.89 / 3.57 |
| DNSMOS | 3.24 | 3.26 | 3.38 | 3.37 |
| pitch correlation | | 0.685 | 0.384 | 0.376 |
| syllable height correlation | | 0.555 | 0.306 | 0.299 |
| tone gap (st) | 2.01 | 2.03 | 1.60 | 1.36 |
| pitch movement (st) | 3.58 | 2.97 | 3.24 | 2.82 |
| time / recording | 1.00 | 1.01 | 0.96 | 0.97 |

* Before against after, one line is a sure difference (pitch movement, worse); the other 16 are too close to call.
* The length model works in speech, not only on paper: speaking time goes from 0.87 with OmniVoice's rule to
  0.96, with no training.
* **The trained model is flatter than the clips it learned from**, so the data alone does not explain it.
  Pitch movement (whole clips): female 2.63 st in the training clips, 3.04 before, 2.08 after; male 3.19, 2.85, 2.63.
* One possible cause, tested below: OmniVoice always takes the single likeliest token at each step (`class_temperature` 0). Where
  the melody is uncertain, that gives the middle one every time.

**Drawing tokens does not bring the melody back.** 16 of the 40 sentences (short, no emotional styles) spoken again
with `class_temperature` 1.0, which draws from the likeliest 10 % of tokens:

| 16 sentences | recordings | v1 | before | before, drawn | after | after, drawn |
|---|---|---|---|---|---|---|
| pitch movement (st) | 3.70 | 2.97 | 3.16 | 3.34 | 2.62 | 2.70 |
| pitch correlation | | 0.696 | 0.385 | 0.372 | 0.355 | 0.444 |
| syllable height correlation | | 0.620 | 0.243 | 0.244 | 0.280 | 0.254 |
| CER (STT) | 0.083 | 0.075 | 0.058 | 0.062 | 0.073 | 0.065 |
| UTMOS | 4.01 | 3.71 | 3.91 | 3.80 | 3.92 | 3.89 |

No line is surely better, and the naturalness of the original model gets worse (-0.11). So always taking the
likeliest token is not the cause, and OmniVoice's default stays. As with v1's temperature (section 4), the
melody has to be learned.

**No GPU run on this evidence.** The rule asks for a better scorecard, and the loss is the only thing that clearly
improved. Next on the CPU, trial 2: about five times the speech with emotions included, twice the steps, and a
speaking-style label on every clip (`meiteilon2/omni/labels.py`), so a news reader, a conversation and an angry
voice are not averaged into one melody. Measured on the same held-out clips and sentences.

## 9. More speech, all emotions and style labels (CPU trial 2)

2,261 Rasa clips (4.1 hours, both voices in equal parts, every emotion), each with a label such as "female,
conversation" or "male, angry". 280 steps in 74 minutes, about one and a half passes over the data, otherwise as
trial 1 ([configs/omni/train_cpu_trial2.json](../configs/omni/train_cpu_trial2.json)). Same 30 held-out clips, same masks.

| held-out loss | original | trial 1 | trial 2, half way | trial 2, end |
|---|---|---|---|---|
| 30 % hidden | 2.961 | 2.882 | 2.897 | 2.861 |
| 60 % hidden | 4.051 | 3.918 | 3.932 | 3.893 |
| 90 % hidden | 5.444 | 5.220 | 5.290 | 5.228 |
| mean | 4.152 | 4.007 | 4.039 | 3.994 |

(Trial 1 with the plain label it was trained on, the others with the style label.)

* **Training longer helps.** The end is better than half way on all 30 clips (-0.045, 95 % range -0.056 to -0.036).
* **Seven times the speech is not clearly better than trial 1** at this length of training (-0.013, range -0.026 to
  +0.001).
* **The style label is not used yet.** The same clips scored again with another label:

| change in loss against the right label | original | trial 2, end |
|---|---|---|
| style left out | +0.006 | +0.001 (not sure) |
| wrong style | +0.003 | +0.001 (not sure) |
| wrong voice | +0.033 | +0.035 |

  The voice label matters, the style label does not. (`dev_loss --labels given plain wrong_style wrong_voice`)

**The 40 sentences, spoken as in trial 1** (trial 2 is given the style label too). Rows in
`benchmark/scorecard_trial2.json`.

| | recordings | v1 | original | trial 1 | trial 2 |
|---|---|---|---|---|---|
| CER / CER (STT) | 0.047 / 0.045 | 0.049 / 0.049 | 0.035 / 0.034 | 0.040 / 0.035 | 0.037 / 0.033 |
| WER / WER (STT) | 0.233 / 0.233 | 0.228 / 0.242 | 0.182 / 0.189 | 0.192 / 0.189 | 0.218 / 0.197 |
| UTMOS / low tenth | 3.79 / 3.21 | 3.41 / 2.87 | 3.87 / 3.45 | 3.89 / 3.57 | 3.93 / 3.48 |
| DNSMOS | 3.24 | 3.26 | 3.38 | 3.37 | 3.37 |
| pitch correlation | | 0.685 | 0.384 | 0.376 | 0.431 |
| pitch error (cents) | | 245 | 354 | 334 | 328 |
| syllable height correlation | | 0.555 | 0.306 | 0.299 | 0.287 |
| tone gap (st) | 2.01 | 2.03 | 1.60 | 1.36 | 1.71 |
| pitch movement (st) | 3.58 | 2.97 | 3.24 | 2.82 | 2.96 |
| time / recording | 1.00 | 1.01 | 0.96 | 0.97 | 0.96 |

* **Against the original model** (same settings) two of the 17 lines are surely better, naturalness (+0.06, only just)
  and pitch error (-27 cents). The other 15 are too close to call, and WER leans the wrong way (0.182 to 0.218).
* **Most of trial 1's flatness is gone.** Pitch movement of whole clips, female voice: 3.04 original, 2.08 trial 1, 2.66
  trial 2, 2.63 in the training clips. Male: 2.85, 2.63, 2.71, 3.19. Against trial 1 no line of the scorecard is a sure
  difference on 40 sentences.
* **Against v1** it is surely better on six lines (naturalness and its low tenth, clarity, both CERs, bad clips) and
  surely worse on the four melody lines (pitch correlation and error, syllable height and contour).
* **It learned the direction of Manipuri word melody.** Pitch of a word's first syllable minus its last (local
  height, semitones; `python -m meiteilon2.eval.tone`): real speakers -0.48, the original +0.66, trial 1 +0.20, trial 2
  -0.30, v1 -0.66. The original is surely wrong (+0.55 to +1.73 above the recordings). Trial 2 surely moved (-1.58 to
  -0.44 from the original) and is no longer distinguishable from the recordings. This was noticed after looking at the
  results, so it counts only if trial 3 shows it again.
* **Word endings are still flat.** Curvature of a word's last syllable: recordings -3.4, v1 -1.0, trial 2 -0.3. The lift
  before a comma is partly back (local height +0.58 real, -0.69 original, +0.07 trial 2; only 18 commas).
* **Still no GPU run.** Longer training lowers the loss, but the speech has not yet followed it far enough. The weights moved
  by only 0.03 % in trial 2, so the next question is whether the melody follows when the model learns more. Trial 3 is trial 2
  with a learning rate of 1e-4 instead of 2e-5 and nothing else changed.

## 10. What a real person scores on the melody lines

Pitch correlation and pitch error compare a system with **one** recording of the sentence. People do not all read
a sentence with the same melody, so what would a real person score?

* **Another person:** for 46 of the 300 test sentences the other Rasa speaker also recorded the text
  (`benchmark/human_pairs.json`).
* **The same person again:** 23 sentences of 6 to 20 words that one speaker recorded twice in Rasa's
  training files (`benchmark/reread_pairs.json`).

| | sentences | pitch correlation | pitch error (cents) |
|---|---|---|---|
| the same person, second reading | 23 | 0.74 | 198 |
| another person | 46 | 0.51 | 344 |
| v1 | 46 | 0.70 | 256 |
| OmniVoice (sections 5 to 9) | 40 | 0.38 to 0.45 | 328 to 354 |

v1 is surely closer to the recording than the second person is (+0.20, 95 % range +0.13 to +0.26; 88 cents, 55 to 123).
The same holds for both voices, and for longer sentences.

* **These lines measure closeness to one speaker, not "being human".** A system that learned a speaker's usual melody
  comes closer to that speaker than another person does. v1 does this while its melody is too flat in other ways (section 4).
* **The target is the same person's second reading, about 0.74.** A voice that copies a speaker should also copy that
  speaker's melody. v1 is close to this. OmniVoice at 0.38 to 0.45 is far below it, at the level of another person.
* The female speaker repeats her melody closely (0.86, 146 cents, 14 sentences), the male speaker less so (0.55, 280
  cents, 9 sentences). The sentences are not the same ones in every row, and most of the re-readings are short news
  sentences, so 0.74 is a guide and not an exact limit.
* It agrees with section 4: syllable heights of the two people correlate at 0.34, v1 with its speaker at 0.55.
* The lines that compare whole groups of syllables with the recordings (tone gap, tone AUC, pitch movement, melody by
  position) do not have this problem.

`python -m meiteilon2.eval.human_level --recordings DIR --others DIR v1=DIR` (another person)
`python -m meiteilon2.eval.human_level --recordings DIR --others DIR --pairs benchmark/reread_pairs.json` (same person)

## 11. Learning five times faster (CPU trial 3)

Trial 2 again with a learning rate of 1e-4, OmniVoice's default, instead of 2e-5
([configs/omni/train_cpu_trial3.json](../configs/omni/train_cpu_trial3.json)). It also ran in bf16 instead of full
precision, for speed only: the training losses of the first 15 steps agree within 0.2 %. **It is worse.**

| held-out loss | original | trial 2 | trial 3 |
|---|---|---|---|
| 30 % hidden | 2.961 | 2.861 | 2.959 |
| 60 % hidden | 4.051 | 3.893 | 3.961 |
| 90 % hidden | 5.444 | 5.228 | 5.276 |
| mean | 4.152 | 3.994 | 4.066 |

* **Worse than trial 2 on 29 of 30 clips** (+0.071, 95 % range +0.060 to +0.083), also worse than trial 2 half way.
* On the same training batches the loss is 0.13 above trial 2 in the first 35 steps, 0.20 above it around step 70, and
  comes back to 0.08 as the learning rate falls. One batch is only about 80 seconds of speech, too little for steps
  this large. **2e-5 stays the setting for batches of this size.** A GPU run has larger batches and needs its own short
  test of the learning rate.

**The 40 sentences** (`benchmark/scorecard_trial3.json`):

| | recordings | v1 | original | trial 2 | trial 3 |
|---|---|---|---|---|---|
| CER / CER (STT) | 0.047 / 0.045 | 0.049 / 0.049 | 0.035 / 0.034 | 0.037 / 0.033 | 0.056 / 0.051 |
| WER / WER (STT) | 0.233 / 0.233 | 0.228 / 0.242 | 0.182 / 0.189 | 0.218 / 0.197 | 0.247 / 0.237 |
| UTMOS / low tenth | 3.79 / 3.21 | 3.41 / 2.87 | 3.87 / 3.45 | 3.93 / 3.48 | 3.87 / 3.51 |
| pitch correlation | | 0.685 | 0.384 | 0.431 | 0.354 |
| pitch error (cents) | | 245 | 354 | 328 | 351 |
| tone gap (st) | 2.01 | 2.03 | 1.60 | 1.71 | 1.35 |

* Surely worse than trial 2 on pitch correlation, pitch error and both CERs, surely better on nothing. Surely worse than
  the original on all four error rates.
* **The word melody moved the right way again**, but less: first minus last syllable -0.10 semitones (real speakers -0.48,
  original +0.66, trial 2 -0.30). It is surely below the original (-1.29 to -0.22) and not distinguishable from the
  recordings. So what trial 2 showed was not chance: Rasa does teach the direction.
* **The loss alone does not show this.** Trial 3 has a better loss than the original (4.066 against 4.152) and still
  makes more errors when it speaks. Every trial has to be scored on speech.

## 12. Do Rasa's clips say their text?

While looking for sentences read twice by one speaker (section 10), 13 of 62 clips turned out to say something quite
different from their text. All 13 share their text with another clip, and all are of the male speaker. So the 2,291
clips of trial 2 (4.2 hours) were transcribed with MeiteiLon STT and compared with their texts
(`python -m meiteilon2.omni.check_text`).

* **It is rare: 3 of 2,291 clips** (0.1 %, 20 seconds) have the wrong text, all male, none of them held out. The median
  character error is 0.03 and nine in ten clips are at or below 0.1; all 30 held-out clips are at or below 0.11.
* It is common only among clips whose text appears twice: 241 of Rasa's 23,484 training clips.
* It cannot explain the results of the trials or of v1. The check stays part of the data preparation (`--clean`).

## 13. v1's melody with OmniVoice's sound

v1 has the better melody (sections 4 and 9), OmniVoice the better sound. OmniVoice writes speech in 8 layers of audio
codes, 25 frames a second. **Where is the melody in them?** v1's 40 sentences were written in these codes and played back
from the first layers only:

| v1's speech played from | pitch correlation | pitch error (cents) | UTMOS |
|---|---|---|---|
| the original clip | 0.685 | 245 | 3.41 |
| all 8 layers | 0.682 | 243 | 3.55 |
| the first 4 | 0.661 | 252 | 3.53 |
| the first 2 | 0.636 | 257 | 3.14 |
| the first alone | 0.629 | 263 | 1.99 |

Most of the melody is in the first layer, and the sound quality is in the others. So: **keep v1's first layer, and let
OmniVoice fill in the other seven** while it reads the text and hears a real recording of the speaker
(`python -m meiteilon2.omni.rebuild`). No training was needed. The model is trial 2's; 16 steps, bf16.

The number of layers to keep was chosen on 12 of the 40 sentences (keeping 2: UTMOS 3.88 and CER 0.050; keeping 1: 3.99
and 0.038), so those 12 are not independent of that choice.

**All 40 sentences** (`benchmark/scorecard_rebuild.json`):

| | recordings | v1 | OmniVoice | trial 2 | v1 rebuilt |
|---|---|---|---|---|---|
| CER / CER (STT) | 0.047 / 0.045 | 0.049 / 0.049 | 0.039 / 0.031 | 0.037 / 0.033 | 0.034 / 0.038 |
| WER / WER (STT) | 0.233 / 0.233 | 0.228 / 0.242 | 0.189 / 0.165 | 0.218 / 0.197 | 0.185 / 0.199 |
| UTMOS / low tenth | 3.79 / 3.21 | 3.41 / 2.87 | 3.91 / 3.39 | 3.93 / 3.48 | 3.92 / 3.48 |
| DNSMOS | 3.24 | 3.26 | 3.41 | 3.37 | 3.24 |
| pitch correlation | | 0.685 | 0.448 | 0.431 | 0.673 |
| pitch error (cents) | | 245 | 335 | 328 | 247 |
| syllable height correlation | | 0.555 | 0.347 | 0.287 | 0.522 |
| tone gap (st) | 2.01 | 2.03 | 1.55 | 1.71 | 1.96 |
| pitch movement (st) | 3.58 | 2.97 | 3.43 | 2.96 | 2.99 |

* **Against v1: surely better on 7 of the 17 lines, surely worse on none.** Better: naturalness and its low tenth, bad
  clips (17 % to 0), and all four error rates. The melody lines and DNSMOS are level, most of them a little behind.
* **Against OmniVoice** it is surely better on five lines (the four that compare melody with the recording, and sentence
  length) and surely worse on four: DNSMOS (-0.17), both error rates of MeiteiLon STT, and pitch movement.
* **Not enough yet for the goal**: better than both on every line.
* It inherits v1's melody with its faults: the last syllable of a word is too flat, and the lift before a comma is
  missing.

**Less of v1, more of OmniVoice?** On 12 of the sentences v1's first layer was kept only at every second or third frame:

| 12 sentences | pitch correlation | UTMOS | DNSMOS |
|---|---|---|---|
| v1 | 0.622 | 3.43 | 3.25 |
| trial 2 | 0.391 | 3.96 | 3.37 |
| first layer at every frame | 0.610 | 3.99 | 3.19 |
| at every 2nd frame | 0.564 | 3.93 | 3.20 |
| at every 3rd frame | 0.573 | 3.89 | 3.18 |

It costs melody and brings no clarity back, so every frame is kept.

**DNSMOS** is not about loudness or silence (setting both equal changes nothing). Real studio recordings score 3.22, v1
rebuilt 3.23, v1 3.26 and OmniVoice 3.40 (20 of the sentences). v1 rebuilt is as clear as the real recordings, and
OmniVoice scores above them.

**Room for a better melody.** How closely a syllable's height follows the recording:

| | female | male |
|---|---|---|
| the same speaker, second reading (14 and 9 sentences) | 0.84 | 0.41 |
| v1 | 0.61 | 0.52 |
| v1 rebuilt | 0.61 | 0.47 |

The female speaker repeats herself far more closely than v1 follows her, so v1's pitch plan can still improve there.

## 14. A better pitch plan for v1

v1 plans four pitch points per syllable before it speaks, and the plan is too flat (section 4). A small network
(`meiteilon2/tone/melody.py`, 5 copies of a two-layer GRU, 2 MB in `assets/melody.pt`) corrects the plan. It sees the plan, v1's own
reading of the text, the tone word list, and each syllable's place, length, speaker and style.

It learns from recordings **v1 was not trained on**: Rasa's test split without the 340 benchmark clips and without any
clip that says a benchmark text. 2,147 clips, 60,017 measured syllables. On v1's own training clips the plan would look
better than it is.

Planned against real pitch, with the noise v1 speaks with (clip r: pitch correlation within a clip; height r and slope r:
over syllables):

| | plan | error (st) | clip r | height r | slope r |
|---|---|---|---|---|---|
| 5-fold, unseen clips | v1 | 3.01 | 0.611 | 0.633 | 0.295 |
| | corrected | 2.92 | 0.654 | 0.679 | 0.352 |
| rasa300 | v1 | 2.83 | 0.624 | 0.658 | 0.273 |
| | corrected | 2.76 | 0.665 | 0.699 | 0.330 |
| rasa40 | v1 | 3.12 | 0.591 | 0.598 | 0.298 |
| | corrected | 3.04 | 0.630 | 0.640 | 0.354 |

The **plan** is better on every line, for both voices, on all three sets. The settings were chosen by the 5-fold check,
before the two test sets were looked at. (An earlier version of this table scored the network's own prediction instead of
the mix v1 speaks with, and showed a slightly larger gain.)

**Only part of it reaches the speech.** The same 38 one-sentence texts of rasa40 at each stage, without and with the
correction, and the 95 % interval of the change:

| | height r | change | error (st) | change |
|---|---|---|---|---|
| plan | 0.598 → 0.645 | +0.027 to +0.065 | 3.05 → 2.97 | −0.138 to −0.024 |
| v1's speech | 0.645 → 0.659 | −0.010 to +0.035 | 3.01 → 3.13 | −0.022 to +0.231 |
| rebuilt by OmniVoice | 0.626 → 0.651 | −0.019 to +0.073 | 3.03 → 3.10 | −0.132 to +0.299 |

v1's speech already follows the recording better than its own plan does (0.645 against 0.598): the decoder repairs some
of the plan's mistakes by itself, so part of the correction is spent twice. In the female voice the rebuilt speech has
more error than before (+0.01 to +0.51 st); in the male voice it leans the right way, but 18 sentences cannot settle it.

**On the scorecard** (rasa40, rebuilt with `--keep 1`):

| | v1 | rebuilt | rebuilt, corrected | recordings |
|---|---|---|---|---|
| pitch correlation | 0.685 | 0.673 | 0.707 | |
| pitch movement (st) | 2.97 | 2.99 | 3.42 | 3.58 |
| syllable height r | 0.555 | 0.522 | 0.572 | |
| tone gap (st) | 2.03 | 1.96 | 2.50 | 2.01 |
| UTMOS | 3.41 | 3.92 | 3.89 | 3.79 |
| DNSMOS | 3.26 | 3.24 | 3.27 | 3.24 |
| CER | 0.049 | 0.034 | 0.034 | 0.047 |

* Against the rebuilt voice without it: surely better on pitch correlation and pitch movement, surely worse on none.
* Against v1: surely better on 7 of 17 lines, surely worse on none; 5 lean the wrong way.
* Against OmniVoice: surely better on 5, surely worse on 1 (DNSMOS); before the correction it was worse on 4.
* The flat melody is largely fixed. The tone gap now overshoots the recordings, though not surely.

40 sentences are too few to settle the melody lines; rasa300 is being spoken.

## 15. What a native listener heard

A native speaker listened to 8 of the 40 sentences (real speaker, v1, rebuilt, rebuilt with the corrected melody). They
found the newest voice very good, with three faults. None of the scorecard's lines had shown them.

**1. One clip starts in one voice and changes to another.** `meiteilon2/eval/voice.py` now measures this: a
speaker-recognition network compares every 1.2 s of a clip with real clips of the speaker (cosine, 1 = same). In that clip
the new voice scores 0.42 to 0.45 over the first 1.6 s and 0.70 to 0.75 at the end; v1 stays between 0.64 and 0.80.
It is not only that clip (40 sentences):

| | whole clip | female | male | worst 1.2 s |
|---|---|---|---|---|
| recordings | 0.82 | 0.83 | 0.80 | 0.53 |
| v1 | 0.83 | 0.84 | 0.82 | 0.57 |
| OmniVoice | 0.72 | 0.77 | 0.66 | 0.47 |
| rebuilt | 0.70 | 0.76 | 0.65 | 0.40 |
| rebuilt, corrected melody | 0.69 | 0.75 | 0.64 | 0.41 |

So the voice of v1 is lost in part, and this is a line where the new voice is clearly behind v1. Where it goes (12 sentences):

* **The codec.** v1 through all 8 layers and back scores 0.73 instead of 0.81. Nothing built on these codes can do better
  than that without a better decoder.
* **The male voice prompt.** The clip OmniVoice hears is not typical of him: 0.79 against his centre, where his average
  training clip has 0.87. The new male voice is closer to that one clip (0.69) than to the speaker (0.64).

* **A more typical prompt gives most of the loss back.** Training clips of 5 to 12 s in calm styles were ranked by how close
  they are to the speaker's centre (no test clips, no test texts). The same 12 sentences, rebuilt from v1:

  | | whole clip | female | male | worst 1.2 s |
  |---|---|---|---|---|
  | v1 | 0.83 | 0.82 | 0.83 | 0.53 |
  | old prompt | 0.67 | 0.72 | 0.62 | 0.36 |
  | one typical clip (6.7 s) | 0.77 | 0.79 | 0.75 | 0.44 |
  | two typical clips joined (12 s) | 0.76 | 0.78 | 0.74 | 0.43 |

  One typical clip is +0.10 better than the old prompt (95 % interval +0.06 to +0.14, 11 of 12 sentences) and its worst part
  +0.08 (+0.05 to +0.12). Two clips are no better and a third slower. The other scorecard lines show no clear change on 12
  sentences. The new prompts are in `benchmark/omnivoice_refs_typical.json`.

* **All 40 sentences** with the typical prompt and the corrected melody:

  | | whole clip | female | male | worst 1.2 s |
  |---|---|---|---|---|
  | v1 | 0.83 | 0.84 | 0.82 | 0.57 |
  | OmniVoice (old prompt) | 0.72 | 0.77 | 0.66 | 0.47 |
  | new voice, old prompt | 0.69 | 0.75 | 0.64 | 0.41 |
  | new voice, typical prompt | 0.78 | 0.80 | 0.76 | 0.49 |

  The clip the listener noticed now scores 0.63 to 0.69 over its first 1.6 s (0.42 to 0.45 before) and 0.57 to 0.71 after.
  Clips that start at least 0.15 below the rest of the clip: 1 of 40 (3 before; v1 1). It is still behind v1, and OmniVoice
  has not yet been scored with the new prompt.
* No scorecard line changes surely against the old prompt. Against v1 it is surely better on 7 of 17 and surely worse on
  none; against OmniVoice surely better on 5 and worse on 1 (DNSMOS). One clip is below 3.0 on UTMOS: a surprised sentence
  whose own recording scores 2.83.

**2. A swallowed vowel** (ꯍꯟꯊꯔꯛꯄ said as "hantharkpa"). The text is split correctly. v1 makes ꯊ 0.25 s long (0.12 s in the
recording) and hurries ꯔꯛ, and the new voice takes over v1's timing. One of the two recognizers still
mishears the word in the newest version. It is a single slip and not a habit: over 1,150 syllables
v1's lengths are right on average for open and closed syllables in every position, and 3 % are more than 1.7 times too long.

**3. ꯄꯤꯖꯖꯥ (pizza) is read as written**, "pijaja"; the real speaker says ꯄꯤꯖꯥ. The spelling is common (11 training clips). A rule
for doubled letters would break words that do have both syllables, such as ꯊꯥꯖꯖꯕ or ꯂꯩꯅꯅ, so there is a list of exceptions,
`assets/spoken_as.json`. Scoring uses the same list, so either spelling counts as right for every system. Both
recognizers now hear ꯄꯤꯖꯥ in the new voice.

**Second listening.** The same listener heard the version with the typical prompt and the pizza fix on the same 8 sentences:
the voice change in that clip is gone, and the other new clips sound good. This is one listener who knew which clip was
which, so it does not replace the blind test.

## 16. The newest voice on 300 sentences

The combined voice with the corrected melody and the typical prompt (section 15), on the 300 Rasa test sentences, against v1
and the real recordings. All three were scored the same way (`bench/` files r300_*.json, merged).

| | recordings | v1 | new voice |
|---|---|---|---|
| character errors (IndicConformer) | 3.3 % | 3.8 % | **3.0 %** |
| word errors (IndicConformer) | 17.6 % | 18.3 % | **15.8 %** |
| character errors (MeiteiLon STT) | 3.5 % | 3.9 % | **3.1 %** |
| word errors (MeiteiLon STT) | 18.1 % | 18.8 % | **16.9 %** |
| naturalness (UTMOS) | 3.96 | 3.45 | **3.97** |
| worst tenth (UTMOS) | 3.62 | 3.05 | **3.65** |
| clips below 3.0 | 0 % | 7 % | **0 %** |
| clarity (DNSMOS) | 3.35 | 3.30 | 3.31 |
| melody match with the recording | | 0.694 | 0.699 |
| pitch error, cents | | **237** | 256 |
| tone separation (AUC, closest to 0.725) | 0.725 | **0.743** | 0.769 |
| tone gap, semitones (closest to 2.04) | 2.04 | **2.00** | 2.58 |
| syllable height match | | 0.587 | 0.591 |
| syllable shape error, semitones | | **2.83** | 2.95 |
| pitch movement, semitones (closest to 3.41) | 3.41 | 2.97 | **3.51** |
| speaking time against the recording | 1.00 | 0.98 | 1.01 |
| likeness to the real speaker | 0.844 | **0.843** | 0.810 |
| likeness, worst 1.2 s | 0.569 | **0.580** | 0.494 |

The check against v1 (paired, 95 %): surely better on 7 lines (naturalness, worst tenth, all four error lines, bad clips) and
on pitch movement; level on 5; **surely worse on 4**: pitch error, syllable shape error, tone separation and tone gap. So
the goal is not reached.

**Why the tone lines got worse.** The new voice makes falling and level syllables more different than a real speaker does:
2.58 semitones against 2.04. On the 40 sentences the step without the corrected melody keeps v1's gap (1.97), and the
step with it does not (2.51), so the correction causes it, not OmniVoice. Over 2,285 training sentences the correction moves
the tone classes by -0.09 (unknown), -0.15 (level) and +0.44 semitones (falling) on average. v1's voice already makes the
contrast between them (its gap is right), so this push comes on top of it. `MelodyCorrector(..., tone_shift=1)` and
`v1_onnx --tone_shift 1` take the average push per class out and keep the rest; `python -m meiteilon2.tone.melody classes`
stores the class averages in the model file (the networks stay the same).

v1 speaking the 40 other test sentences (not the 300), before OmniVoice:

| | recordings | v1 | corrected | push taken out | half taken out |
|---|---|---|---|---|---|
| tone gap, semitones | 2.01 | 2.03 | 2.59 | 1.90 | 2.18 |
| tone separation (AUC) | 0.700 | 0.746 | 0.762 | 0.685 | 0.725 |
| syllable height match | | 0.555 | 0.569 | **0.578** | 0.570 |
| syllable shape error, semitones | | **3.00** | 3.09 | 3.01 | 3.04 |
| pitch movement, semitones | 3.58 | 2.97 | 3.46 | 3.41 | 3.42 |
| melody match | | 0.689 | 0.710 | 0.699 | 0.711 |
| pitch error, cents | | **248** | 252 | 254 | 251 |

Taking the push out brings the tones back to a real speaker's contrast and keeps the livelier melody (pitch movement 3.4).
OmniVoice's rebuild lowers the gap by about 0.08 (1.96 against 2.03 for v1, 2.50 against 2.59 corrected), so 0.65 of the
push is taken out for the rebuilt voice.

**Pitch error and pitch movement pull against each other.** The pitch error is the distance between two contours with
their means removed, so a flatter voice makes a smaller error unless its melody follows the recording more closely. With v1's
pitch movement (2.97) and melody match (0.694), matching the recordings' movement (3.41) without a larger error needs a melody
match of about 0.73. So the pitch error can only be beaten by a melody that is truly closer to the speaker's, not by more or
less movement.

**Likeness.** On 300 sentences the new voice is at 0.81 against 0.84 for v1 and for the recordings, and its worst moments are
lower (0.49 against 0.58).

## 17. The tone fix in the new voice, and what does not lift clarity

All on the 40 sentences (not the 300), the whole chain: v1 with the corrected melody speaks, OmniVoice rebuilds it with the
typical prompt. "Fixed" takes out 0.65 of the tone push (section 16).

| | recordings | v1 | OmniVoice | before the fix | fixed | fixed, 32 steps | fixed, cleaner prompts |
|---|---|---|---|---|---|---|---|
| character errors / (STT) | 4.6 / 4.4 % | 4.9 / 4.9 % | 3.9 / 3.0 % | 3.6 / 3.4 % | 3.7 / 4.1 % | 3.5 / 3.5 % | 3.9 / 3.7 % |
| naturalness (UTMOS) | 3.79 | 3.41 | 3.91 | 3.87 | 3.95 | 3.94 | 3.96 |
| clarity (DNSMOS) | 3.24 | 3.26 | 3.41 | 3.25 | 3.24 | 3.23 | 3.22 |
| melody match | | 0.685 | 0.448 | 0.689 | 0.690 | 0.694 | 0.695 |
| pitch error, cents | | 245 | 335 | 259 | 254 | 249 | 251 |
| tone separation (AUC) | 0.700 | 0.747 | 0.669 | 0.756 | 0.720 | 0.710 | 0.716 |
| tone gap, semitones | 2.02 | 2.04 | 1.57 | 2.49 | 2.16 | 2.02 | 2.05 |
| syllable height match | | 0.555 | 0.347 | 0.596 | 0.578 | 0.571 | 0.576 |
| syllable shape error | | 3.00 | 3.76 | 2.98 | 3.05 | 3.03 | 3.07 |
| pitch movement | 3.58 | 2.97 | 3.43 | 3.42 | 3.33 | 3.28 | 3.30 |
| likeness to the speaker | | | | 0.78 | 0.78 | 0.78 | 0.76 |

* **The fix works in the new voice.** The tone gap goes from 2.49 to 2.02-2.16 (recordings 2.02) and tone separation
  from 0.756 to 0.710-0.720. Against v1 no line is surely worse any more; 8 are surely better. Pitch error, syllable shape
  and clarity are still a little behind (not sure on 40 sentences).
* **32 steps instead of 16** (OmniVoice's own setting) brings MeiteiLon STT's errors back (3.5 % instead of 4.1 %) and
  lowers the pitch error a little. It takes twice as long.
* **Clarity does not follow the prompt.** The clearest prompt clips that are as typical of each speaker (DNSMOS 3.54 and
  3.52 against 3.33 and 3.42) give the same clarity (3.22) and less likeness, so the typical prompts stay. The male voice
  is the lower one (3.16 against 3.30 for the female voice), and it follows v1's own male voice (3.21), not its prompt
  (3.42). OmniVoice on its own scores 3.37-3.41 with the same kind of prompts (section 13), so keeping v1's first layer
  costs about 0.15 of clarity; keeping it only at every 2nd or 3rd frame did not bring it back (section 13). Within each
  voice, clarity does not rise with a faster speaking rate.
* `MelodyCorrector(strength=...)` now scales the melody change apart from the tone push, and `v1_onnx --melody_strength`
  sets it.

## 18. OmniVoice with the same prompts, and how much of the melody correction reaches v1's voice

**A fair OmniVoice.** The OmniVoice clips used so far come from v1's benchmark, made with a prompt we do not know. OmniVoice's
own model was run again on the 40 sentences with the same typical prompts as the new voice (32 steps, its own length rule;
`omni/generate.py --bf16`, bench/dev40.json "omni_c1"):

| | v1 | OmniVoice (v1's benchmark) | OmniVoice, same prompts | new voice (fixed, 32 steps) |
|---|---|---|---|---|
| character errors / (STT) | 4.9 / 4.9 % | 3.9 / 3.0 % | 3.3 / 3.3 % | 3.5 / 3.5 % |
| naturalness (UTMOS) / worst tenth | 3.41 / 2.87 | 3.91 / 3.39 | **4.02 / 3.68** | 3.94 / 3.60 |
| clarity (DNSMOS) | 3.26 | 3.41 | 3.28 | 3.23 |
| melody match | 0.685 | 0.448 | 0.518 | **0.694** |
| pitch error, cents | **245** | 335 | 329 | 249 |
| syllable height match | 0.555 | 0.347 | 0.376 | **0.571** |
| pitch movement (recordings 3.58) | 2.97 | 3.43 | **3.56** | 3.28 |
| likeness to the speaker | 0.83 | 0.72 | 0.79 | 0.78 |

With the same prompts the clarity gap to OmniVoice is 0.05, not 0.18, but this OmniVoice is more natural (4.02). Against it
the new voice is surely better on the melody lines and behind (not sure) on naturalness, clarity, errors and pitch movement.
v1 and OmniVoice sit at the two ends: v1 with a flat but safe melody (small pitch error), OmniVoice with lively but wrong
pitch. Beating both on every line needs a melody that follows the speaker more closely, about 0.72 (section 16).

**What does not lift clarity.** OmniVoice's original model instead of trial 2 for the rebuild: 3.23 (its melody match is
higher, 0.708, and the pitch error 246, nearly v1's). OmniVoice on its own with only v1's length kept: 3.29, with the melody
gone (0.44). Matching the sound balance of OmniVoice or of the recordings: no change (DNSMOS of ours 3.28 -> 3.27, of
OmniVoice's 3.42 -> 3.38 with our balance). Clarity is the same for calm and emotional sentences.

**How the correction reaches v1's voice** (1,028 syllables, v1 without and with the correction from the same seeds,
against the recordings). Per syllable the change was split into height, slope and curvature:

| | planned change, sd | change in v1's speech, sd | share that reaches the speech | best size |
|---|---|---|---|---|
| height | 0.84 st | 0.95 st | 0.69 | **0.37** |
| slope | 0.77 | 2.73 | 0.64 | 1.11 |
| curvature | 1.15 | 8.30 | 0.93 | 0.74 |

Most of a planned change does reach the speech, but any change also makes v1's voice wander in slope and curvature (moving
whole syllables by 0.16 st changes the measured slopes by 1.5 st). The height part of the correction points the right way
only weakly in the speech, because v1's voice already places syllable heights well; the best size for it is about 0.37 of
what the network says, while slope and curvature should stay about as they are. `MelodyCorrector(height=...)` and
`v1_onnx --melody_height` scale the height part on its own (section 19).

## 19. Melody settings in v1's own sound, and how noisy the pitch lines are

**The pitch error moves a lot from one random draw to the next.** Two draws of v1 for the same sentences (the benchmark's
v1 clips and our own run of the same model) differ by 47 cents per sentence (standard deviation). A 40-sentence mean
therefore moves by about ±7 cents, and a 300-sentence mean by about ±3. On the 40 sentences, pitch-error differences
under about 10 cents mean nothing. The worst sentences change most: one sentence goes from 163 to 353 cents between two
draws of v1.

All rows below are v1 with the correction (tone push 0.65 taken out unless stated), 40 sentences, scored in v1's own sound:

| setting | pitch corr | pitch error | tone AUC | tone gap | height r | contour | pitch movement |
|---|---|---|---|---|---|---|---|
| recordings | | | 0.700 | 2.01 | | | 3.58 |
| v1, benchmark clips | 0.685 | 245 | 0.746 | 2.03 | 0.555 | 3.00 | 2.97 |
| v1, our draw, no correction | 0.689 | 248 | 0.739 | 2.06 | 0.562 | 3.00 | 3.00 |
| correction | 0.703 | 254 | 0.709 | 2.05 | 0.578 | 3.00 | 3.43 |
| whole-syllable moves × 0.4 | 0.688 | 253 | 0.732 | 2.19 | 0.572 | 3.00 | 3.22 |
| whole-syllable moves × 0.15 | 0.686 | 250 | 0.748 | 2.20 | **0.598** | **2.93** | 3.10 |
| tone push all out, moves against the phrase line × 0.15 | 0.689 | 254 | 0.718 | 1.96 | 0.568 | 3.00 | 3.33 |
| the same, × 0.35 | 0.694 | 254 | 0.719 | 2.07 | 0.581 | 2.96 | 3.31 |
| correction, calmer pitch draws (0.4 instead of 0.8) | **0.708** | 250 | 0.710 | 2.13 | 0.593 | 2.95 | 3.37 |
| correction, no randomness in the pitch draws | 0.699 | 254 | 0.707 | 2.10 | 0.589 | 2.96 | 3.35 |

* Moving whole syllables less (× 0.15) gives the best syllable heights and contours, as section 18 predicted, but the tone
  gap overshoots and the speech gets flatter.
* Keeping the phrase's rise and fall and shrinking only each syllable's step away from it loses that gain, so the phrase
  line the network adds is not what helps. The height setting scales whole-syllable moves.
* Calmer pitch draws are a little better on four lines; no randomness at all is not better than 0.4. Most of the remaining
  pitch error is not the draw but the model.
* Every pitch-error difference in this table is inside the noise above.

## 20. Trying to make the new voice more like its speaker

The new voice is less like the real speaker than v1 (0.78 against 0.83 on the 40 sentences). The speaker's own recordings
of the same sentences score 0.82: v1 sounds more like the speaker's average voice than the speaker does in any one clip.
All rows below are rebuilt from the same v1 speech (with the tone fix) by the original OmniVoice in 16 steps, unless stated:

| | likeness | worst 1.2 s | naturalness | clarity | pitch error | pitch movement |
|---|---|---|---|---|---|---|
| recordings | 0.819 | 0.525 | 3.79 | 3.24 | | 3.58 |
| v1 | **0.826** | **0.570** | 3.41 | 3.26 | **245** | 2.97 |
| OmniVoice on its own, same prompts | 0.793 | 0.553 | **4.02** | **3.28** | 329 | 3.56 |
| typical prompts | 0.780 | 0.491 | 3.93 | 3.23 | 246 | 3.38 |
| guidance 3 instead of 2 | 0.781 | 0.489 | 3.86 | 3.23 | 257 | 3.38 |
| the clips most like each speaker | 0.781 | 0.474 | 3.92 | 3.25 | 252 | 3.45 |
| two typical clips joined (14 to 16 s) | 0.792 | 0.493 | 3.88 | 3.26 | 254 | 3.53 |
| a conversation prompt for conversation sentences, 32 steps | 0.785 | 0.501 | 3.94 | 3.27 | 248 | 3.28 |

* Stronger guidance and prompts that match the speaker better do not help. Two joined clips help a little (+0.012), but
  naturalness and pitch error get surely worse.
* The gap comes from a few clips where the voice drifts for a moment: 5 to 7 of the 40 clips have a 1.2 s stretch below
  0.4, against one for v1 and one for OmniVoice. It is the same in short and long sentences.
* So the prompt is not the limit; the model's filling-in is. Section 21 trains it on that task.

## 21. Training OmniVoice on the rebuild task (CPU trial 4)

In the rebuild, OmniVoice sees all of v1's first codebook and fills in the other seven. In its own training that case
almost never comes up: each token is hidden at random. `train.py --fill_ratio 0.5` turns half of the training samples into
exactly that task (after the prompt the first codebook stays visible, a share of the other seven is hidden). Trial 4 is
trial 2 with that change: the same 4.1 hours of Rasa, 280 steps, learning rate 2e-5, bf16
([configs/omni/train_cpu_trial4.json](../configs/omni/train_cpu_trial4.json)), 68 minutes.

Held-out loss on 30 unseen clips, same masks (`dev_loss.py --fill` for the rebuild task):

| | original | trial 2 | trial 4 |
|---|---|---|---|
| rebuild task (mean of 30/60/90 % hidden) | 3.325 | 3.205 | 3.205 |
| OmniVoice's own task | 4.152 | 3.994 | 4.010 |

The loss does not separate trial 4 from trial 2, but the speech does. The 40 sentences rebuilt from the same v1 speech,
same prompts, 16 steps:

| | v1 | OmniVoice, same prompts | original model | trial 2 | trial 4 |
|---|---|---|---|---|---|
| character errors / (STT) | 4.9 / 4.9 % | 3.3 / 3.3 % | 4.1 / 3.7 % | 3.7 / 4.1 % | 3.3 / 3.8 % |
| naturalness / worst tenth | 3.41 / 2.87 | **4.02** / 3.68 | 3.93 / 3.61 | 3.95 / 3.55 | 3.94 / **3.71** |
| clarity | 3.26 | **3.28** | 3.23 | 3.24 | 3.24 |
| melody match | 0.685 | 0.518 | **0.708** | 0.690 | 0.704 |
| pitch error, cents | **245** | 329 | 246 | 254 | 248 |
| syllable height match | 0.555 | 0.376 | 0.574 | 0.578 | **0.595** |
| syllable contour error, st | 3.00 | 3.65 | 3.04 | 3.05 | **2.94** |
| pitch movement (recordings 3.58) | 2.97 | **3.56** | 3.38 | 3.33 | 3.34 |
| likeness | **0.826** | 0.793 | 0.780 | 0.780 | 0.787 |

* **Against trial 2:** surely better on melody match, ahead on 11 more lines (contour error -0.11 st, pitch error -5 cents),
  behind on 5, none of them surely.
* **Against v1:** surely better on 8 lines, surely worse on none; behind on clarity, pitch error, position, tone gap and
  length, none surely.
* **Against OmniVoice with the same prompts:** surely better on four melody lines and on length; behind on naturalness,
  clarity, the four error rates, bad clips, position and pitch movement, none surely.
* It is the first time the syllable contours beat v1's (2.94 against 3.00).

So practising the rebuild task helps where the loss cannot see it. Section 22 checks whether more training helps more.

## 22. More training on the same speech, and the silence at the edges

**Trial 5: 280 more steps.** Trial 4 trained for another 280 steps on the same 4.1 hours (560 in all, a new cosine
schedule, [configs/omni/train_cpu_trial5.json](../configs/omni/train_cpu_trial5.json)). The held-out loss barely moves
(rebuild task 3.205 to 3.202, OmniVoice's own task 4.010 to 4.007), and on the 40 sentences it is not better: no line differs
surely, it is behind on 10 of 17 lines (likeness 0.787 to 0.777, syllable height match 0.595 to 0.566, contour error 2.94 to
3.01) and ahead on 7. On this much speech the model has learned what it can; trial 4 stays. Whether all of Rasa's 45.9 hours
would help more is not shown by anything so far.

**The silence at the edges.** OmniVoice keeps 0.1 s of silence at each end of a clip and then pads another 0.1 s, so the
rebuilt clips start and end with about 0.18 s of silence, where the recordings and v1 have 0.08 to 0.10 s. This is the whole
reason the new voice runs 2 % longer than the recordings: without the padding its length is v1's to within 0.1 %. But with
the edges as short as the recordings', trial 4's clips score surely lower on naturalness (-0.02), clarity (-0.03), melody
match (-0.007) and pitch error (+2.8 cents), and only the length line improves (1.02 to 0.99, not surely). The judges like a
little silence around speech, so the padding stays (`rebuild.py --pad`, default 0.1 s, as in OmniVoice).

## 23. Keeping v1's codes only where there is pitch

The combined voice keeps v1's first layer of audio codes at every frame (section 13). The melody lives only in the voiced
frames (vowels and voiced consonants); the unvoiced ones (other consonants, pauses) carry none. With `rebuild.py
--voiced_dir`, v1's codes are kept only at the frames that Praat finds voiced in v1's speech (63 % of the frames on the 40
sentences; `python -m meiteilon2.omni.voicing`, the scorecard's pitch tracker), and OmniVoice makes the rest. Trial 4's model, the
typical prompts, 16 steps, the 40 sentences:

| | v1 | OmniVoice, same prompts | all frames | voiced frames | voiced, widened by one frame |
|---|---|---|---|---|---|
| clarity (DNSMOS) | 3.26 | 3.28 | 3.24 | **3.28** | 3.27 |
| its speech part, female / male | 3.58 / 3.42 | 3.57 / 3.48 | 3.54 / 3.40 | 3.56 / **3.48** | 3.55 / 3.47 |
| naturalness (UTMOS), female / male | 3.43 / 3.39 | 4.10 / 3.95 | 3.91 / 3.96 | 3.84 / 3.95 | 3.93 / 3.96 |
| melody match, female / male | 0.711 / 0.659 | 0.486 / 0.550 | 0.724 / 0.684 | 0.713 / 0.680 | 0.676 / 0.682 |
| character errors / (STT) | 4.9 / 4.9 % | 3.3 / 3.3 % | 3.3 / 3.8 % | 3.7 / 3.4 % | 3.7 / 3.7 % |
| likeness to the speaker | 0.826 | 0.793 | 0.787 | 0.791 | 0.788 |

* **The male voice's clarity problem was in the unvoiced frames.** With OmniVoice making them, the speech part of its
  clarity goes from 3.40 to 3.48, OmniVoice's level, and its melody match stays (0.680 against 0.684). The background part
  of DNSMOS was never behind (4.13 against OmniVoice's 4.12).
* **The female voice gains nothing** (clarity 3.30 either way) and its naturalness and melody lean lower, so it keeps all
  frames: `--voiced_speakers M`. Widening the voiced stretches keeps only part of the male gain.
* **Where OmniVoice's female voice is more natural.** On the reading sentences the new voice is level or ahead (book 4.12
  against 4.06, Wikipedia 3.99 against 3.95). OmniVoice's lead comes from the emotional and conversational sentences, where
  the real recordings themselves score low (surprise 2.83, disgust 2.85, anger 3.63; OmniVoice 3.92 to 4.17) and where it
  also speaks much faster than the speaker (female sentences 0.81 of the recordings' length). The 300 test sentences have
  no emotional styles (book, conversation, news and Wikipedia only).
* The per-voice setting was chosen on these 40 sentences; the 300 test sentences check it on new ones.

## 24. Changing the pitch of finished speech instead of the plan

v1's decoder blurs a correction made in its pitch plan (section 18). Praat's overlap-add changes the pitch of finished
speech exactly. `meiteilon2/tone/pitch_edit.py` has the tool (`edit_pitch`) and `PitchPlan`, which works out the change from
v1's plan without running the decoder again: part of the way toward the average of 16 other draws of the plan, plus the
corrector's change split into its shape, whole-syllable and tone-push parts. `V1TTS.pitch_editor` applies it after the
vocoder (`v1_onnx --pitch_edit`). In v1's own sound, on the 40 dev sentences:

| | melody match | pitch error, cents | pitch movement | syllable heights | naturalness | clarity |
|---|---|---|---|---|---|---|
| recordings | | | 3.58 | | 3.79 | 3.24 |
| v1, no correction | 0.689 | 248 | 3.00 | 0.562 | 3.39 | 3.28 |
| correction through the plan (in use) | 0.703 | 254 | 3.43 | 0.578 | 3.40 | 3.26 |
| overlap-add, no change | 0.700 | 242 | 2.98 | | | |
| overlap-add: half the correction, half-way to the average draw | **0.719** | **235** | 3.10 | **0.590** | 3.22 | 3.19 |

* Every melody line improves, but the processing costs naturalness (3.39 to 3.22) and clarity.
* Part of the gain is the resynthesis alone. With no change at all, the melody match rises from 0.689 to 0.700, almost all
  of it in 5 clips (4 male) where the pitch tracker misreads v1's voice.

After OmniVoice's rebuild (trial 4; female all frames, male voiced frames):

| | melody match, female / male | pitch error | pitch movement | naturalness | clarity |
|---|---|---|---|---|---|
| from the plan correction (in use) | 0.724 / 0.680 | 251 | 3.41 | 3.93 | 3.28 |
| from the overlap-add speech above | 0.707 / 0.672 | 243 | 3.10 | 3.93 | 3.26 |
| the finished voice through overlap-add, no change | | 251 | 3.36 | 3.82 | 3.24 |

* **The rebuild takes the naturalness cost away, and most of the melody gain with it.** OmniVoice hears v1's original speech
  under the moved pitch (loudness and voice quality still follow the old melody) and partly puts the old melody back:
  0.733 to 0.707 for the female voice, against 0.733 to 0.724 when the change comes out of v1's decoder.
* **Changing the finished voice instead costs 0.11 in naturalness** (3.93 to 3.82) even with no change at all.
* So the melody has to come out of v1's decoder already right. The new voice does not use overlap-add; the tool stays in
  the repo.

**What a better melody could reach.** If each reading is the speaker's usual melody plus chance, a model of the usual melody
comes closer to one reading than a second reading does: up to the square root of the re-reading match (section 10), about
0.86 for both voices together (female 0.93, male 0.74), against 0.70 now. The female voice has the most room.

**Each voice moves its pitch differently.** On the 300 test sentences the female speaker's pitch moves 3.00 semitones and
the male's 3.82; v1 makes 2.73 and 3.21, and the earlier new voice (section 16) 3.22 and 3.80. Its female voice moved too much,
which is part of why its pitch error was larger (218 cents against v1's 200 for the female sentences, 293 against 273 for the
male ones).

## 25. Each voice against its own speaker; how much more data would help the melody

**The gate now compares each voice with its own speaker** on the lines where closest to the recordings is best (pitch
movement, tone gap, tone AUC, speaking rate), then averages the two gaps. Before, a system too lively for one voice and too
flat for the other looked right on average. On the 40 dev sentences, pitch movement in semitones:

| | female (speaker 3.08) | male (speaker 4.09) | old gap, both voices together | gap, each voice to its speaker |
|---|---|---|---|---|
| v1 | 2.71 | 3.24 | 0.61 | 0.61 |
| OmniVoice, same prompts | 3.53 | 3.58 | **0.03** | 0.48 |
| new voice (section 23) | 3.04 | 3.77 | 0.18 | **0.18** |

The new voice against OmniVoice on this line: ahead, not sure (+0.30); against v1: better. No other verdict changes.

**More training sentences for the melody corrector.** 5-fold, one network per fold, on the plan v1 speaks from (its
match with the recordings, per sentence):

| training sentences | both | female | male |
|---|---|---|---|
| none (v1's plan) | 0.611 | 0.640 | 0.582 |
| a quarter (430) | 0.640 | 0.668 | 0.611 |
| half (860) | 0.648 | 0.677 | 0.619 |
| all (1,720) | 0.654 | 0.683 | 0.624 |

Each doubling adds about 0.007. Ten times as many sentences would add about 0.02 to the plan, and less to the speech
(v1's decoder realizes 0.014 of the current 0.043). Rasa's training split is ten times larger, but v1 learned from it, so its
plans there are closer to the recordings than on new text and the corrector would learn too small a change.

## 26. Where the new voice is less natural than OmniVoice

On the first 60 of the 300 test sentences (all female, mostly Wikipedia), the new voice (trial 4, section 23) is surely less
natural than OmniVoice with the same prompts: UTMOS 3.86 against 3.95 (difference -0.09, 95 % interval -0.15 to -0.03),
clarity 3.35 against 3.41. The recordings score 3.89 and v1 3.23. The gap is largest where v1's own clip is fuzzy (v1 under
3.0, 14 sentences: -0.19) and small elsewhere (-0.06).

What did not help, all on the 40 dev sentences:

| tried | result |
|---|---|
| v1's decoder with less randomness (temperature 0.5 instead of 0.8) | v1 less natural: UTMOS 3.40 to 3.22, more bad clips (23 % to 28 %) |
| stronger decoder guidance (2.5 instead of 1.5) | UTMOS 3.40 to 3.36, clarity 3.26 to 3.24 |
| calmer pitch draws (0.4) in the new voice | no line surely different; pitch error 1.5 cents lower, contours 0.08 st worse |
| re-making the first-codebook codes OmniVoice finds unlikely | how likely OmniVoice finds v1's codes does not follow naturalness (correlation 0.02) |
| picking the clearest draw by harmonicity or cepstral peak | neither follows UTMOS in v1's 300 test clips (correlations -0.12 to +0.06) |

v1 has recording-quality classes (its training gave the best class 0.035 more UTMOS), but its exported model only has the
default class built in, and the trained weights for the others are not published.

**The speaker's own recordings, rebuilt the same way** (trial 4, same prompts, all frames kept) score 3.87, below the new
voice (3.93) and OmniVoice (4.02), with a melody match of 0.931. So a melody closer to the speaker's does not make the
rebuilt voice more natural to UTMOS: v1's smoother melody scores higher than the real one. UTMOS also rates OmniVoice above
the real recordings (4.02 against 3.79 on the 40 sentences, 3.95 against 3.89 on the 60 test sentences), so part of
OmniVoice's lead on this line is a lead over real speech.

**OmniVoice's own decoding settings in the rebuild.** `rebuild.py` now takes OmniVoice's other settings (`--t_shift`,
`--layer_penalty`, `--position_temperature`, `--class_temperature`). The 20 female dev sentences, each setting against the
current one (guidance 2.0, step schedule shift 0.1, 16 steps), naturalness (UTMOS), paired:

| setting | naturalness | difference (95 % interval) | clarity |
|---|---|---|---|
| current: guidance 2.0 | 3.91 | | 3.30 |
| guidance 1.5 | 3.99 | +0.08 (+0.03 to +0.13) | 3.27 |
| guidance 1.0 | 3.98 | +0.07 (+0.03 to +0.12) | 3.30 |
| guidance 0.5 | **4.05** | **+0.14 (+0.09 to +0.19)** | 3.31 |
| guidance 0.25 | **4.05** | +0.14 (+0.08 to +0.21) | 3.30 |
| no guidance | 4.02 | +0.12 (+0.06 to +0.17) | 3.32 |
| step schedule shift 0.5 | 4.01 | +0.10 (+0.03 to +0.20) | 3.29 |
| step schedule shift 1.0 (even) | 3.92 | +0.01 (-0.07 to +0.08) | 3.31 |
| shift 0.5 with guidance 1.5 / 1.0 / 0.5 | 4.02 / 3.98 / 4.01 | +0.12 / +0.07 / +0.10 | 3.29 to 3.31 |
| 32 steps | 3.94 | +0.04 (-0.03 to +0.09) | 3.29 |
| fill order without randomness | 3.93 | +0.03 (-0.06 to +0.11) | 3.30 |
| codes drawn at temperature 0.5 | 3.86 | -0.04 (-0.13 to +0.03) | 3.28 |
| OmniVoice on its own | 4.10 | | 3.30 |

* **Less guidance sounds more natural.** Guidance pushes each code toward what the text and prompt predict, against what
  the model would pick from the speech alone. In the rebuild the first codebook already fixes what is said, so the push
  mostly costs smoothness. Section 20 found the same from the other side (guidance 3 was less natural than 2).
* The schedule shift helps on its own but adds nothing to low guidance.
* With no guidance the pass without text and prompt is skipped, so the rebuild takes half the time.

**Guidance 0.5 on all 40 dev sentences** (female all frames kept, male voiced frames, as in section 23):

| | naturalness | clarity | char. errors / (STT) | melody match | pitch error | likeness |
|---|---|---|---|---|---|---|
| OmniVoice, same prompts | 4.10 / 3.95 | 3.30 / 3.25 | 3.3 / 3.0 %, 3.2 / 3.5 % | 0.486 / 0.550 | 318 / 341 | 0.793 |
| new voice, guidance 2.0 | 3.91 / 3.95 | 3.30 / 3.26 | 2.9 / 3.7 %, 4.1 / 3.6 % | 0.724 / 0.680 | 211 / 291 | 0.793 |
| new voice, guidance 0.5 | **4.05 / 4.10** | 3.31 / 3.23 | 3.8 / 4.3 %, 4.1 / 4.3 % | **0.733** / 0.635 | **202** / 323 | **0.798** |

(female / male; characters: female IndicConformer / STT, then male.) Overall the new voice is now ahead of OmniVoice on
naturalness (4.07 against 4.02, not sure), and likeness rises. But both recognizers make more errors (STT 3.6 to 4.3 %,
surely worse), and the male voice, where OmniVoice makes the unvoiced frames, loses melody (0.680 to 0.635). The female
voice keeps all of v1's first codebook, and its melody even improves.

**Guidance per codebook** (`--layer_guidance`, one weight per codebook), all 40 dev sentences:

| guidance, codebooks 0–3 / 4–7 | naturalness, female / male | character errors, IndicConformer / STT | melody match, female / male |
|---|---|---|---|
| 2 / 2 (current) | 3.91 / 3.95 | 76 / 80 | 0.724 / 0.680 |
| 2 / 0.5 | 3.97 / 3.96 | 80 / 81 | 0.716 / 0.644 |
| 0.5 / 2 | 3.92 / 4.04 | 82 / 91 | 0.722 / 0.650 |
| 0.5 / 0.5 | **4.05 / 4.10** | 87 / 94 | **0.733** / 0.635 |
| OmniVoice, same prompts | 4.10 / 3.95 | **72 / 72** | 0.486 / 0.550 |

* The extra errors come from low guidance in the lower codebooks; the female naturalness gain needs low guidance in all
  of them. No split keeps both.
* The male melody loss is one or two frames per short sentence where the pitch jumps up an octave (for example
  ALEXA_00016: pitch error 228 to 436 cents), at frames where v1's speech is unvoiced and OmniVoice makes the code.
* Even at guidance 2 the new voice makes more errors than OmniVoice (76 / 80 against 72 / 72). Most are inherited
  from v1's speech: v1 makes about 90 on its own, and where v1 says a word wrongly the rebuild keeps it (for example
  HAPPY_00201, "ꯃꯃꯤꯔꯣꯏ ꯑꯃ" heard as "ꯃꯃꯤꯔꯣꯛ ꯌꯥꯝ": 6 errors against OmniVoice's 1).

## 27. Re-making the spots where v1 says a word wrongly

Most of the new voice's extra errors against OmniVoice come from v1's first codebook (section 26). **Finding them**: for
each of v1's first-codebook codes, OmniVoice (trial 4) gives its log-probability with the text and prompt and without
them, the code hidden (4 passes, every 4th frame hidden in each). Where the text makes v1's code much less likely (the
difference below -2, 2.5 % of the frames), v1 has probably said something other than the text. These frames, widened by
one frame on each side (7.6 % of the kept frames), are handed to OmniVoice to make, like the unvoiced frames of the male
voice (`rebuild.py --fix_spots -2`; 4 more passes per sentence). At the sentence level the share of such frames follows v1's error rate only
loosely (correlation 0.25).

The 40 dev sentences (female / male):

| | character errors, IndicConformer | (STT) | naturalness | melody match | likeness |
|---|---|---|---|---|---|
| v1 | 50 / 59 | 57 / 52 | 3.43 / 3.39 | 0.711 / 0.659 | 0.826 |
| OmniVoice, same prompts | 38 / 34 | 35 / 37 | 4.10 / 3.95 | 0.486 / 0.550 | 0.793 |
| new voice, guidance 2 | 33 / 43 | 42 / 38 | 3.91 / 3.95 | 0.724 / 0.680 | 0.793 |
| re-made spots, guidance 2 | 37 / 34 | 38 / 36 | 3.97 / 3.96 | 0.701 / 0.653 | 0.792 |
| new voice, guidance 0.5 | 44 / 43 | 49 / 45 | 4.05 / 4.10 | 0.733 / 0.635 | 0.798 |
| re-made spots, guidance 0.5 | 40 / 31 | 45 / 39 | 4.00 / 4.10 | 0.695 / 0.658 | **0.802** |

* **Errors drop to OmniVoice's level** at guidance 2 (71 / 74 against 72 / 72). The clearest case: HAPPY_00201, where v1
  runs "ꯃꯃꯤꯔꯣꯏ ꯑꯃ" together; the spot is found and OmniVoice says it right (6 and 4 errors to none).
* With guidance 0.5 the male voice gains (31 errors, naturalness 4.10), the female voice less.
* **The melody costs are mostly noise.** At the re-made frames the pitch moves by 54 cents on average (7 % of them by
  more than 200). But the kept frames move too, by 34 cents on average (2.2 % by more than 200): any change to what is
  hidden changes the order in which OmniVoice fills the other codebooks, and with it the pitch a little everywhere. On 40
  sentences, melody differences of 0.02 to 0.03 are what a second rebuild with any small change gives.
* The remaining differences on 40 sentences are within this noise, so the setting is checked on the 300 test sentences.

## 28. The pitch error line rewards a slightly narrower melody

The new voice follows the speaker's melody more closely than v1 (higher correlation) but scores a larger pitch error
(section 26). Why:

* **Not octave jumps.** Frames more than 700 cents from the recording are as rare in the new voice as in v1 (1.6 % against
  1.8 %); without them the errors are 206 and 194 cents. The whole curve is a little further off.
* **The melody correction widens the range.** v1's own melody is flatter than the speaker's (pitch movement 2.71 / 3.24
  semitones, female / male, against 3.08 / 4.09); the correction brings it to 3.03 / 3.83. For two curves with
  correlation r, the error is smallest when the predicted curve is r times as wide as the real one
  (error² = a² + b² − 2·r·a·b). With r near 0.7, matching the speaker's full range costs error, though it sounds less flat.
* **v1's own melody varies a lot from draw to draw.** v1 plans its pitch with random draws (temperature 0.8). The same v1
  with other seeds scores 291 instead of 283 cents on the male sentences, and single sentences move by up to 190 cents.
  On 40 sentences a pitch-error difference under about 10 cents is within this.

`V1TTS.plan_range` (`--plan_range`) scales the corrected pitch plan around its mean before v1 speaks. In v1's own sound,
same seeds, the 40 dev sentences (female / male):

| | melody match | pitch error (cents) | pitch movement (st) |
|---|---|---|---|
| recordings | | | 3.08 / 4.09 |
| v1 (the scorecard's draw) | 0.711 / 0.659 | 206 / 283 | 2.71 / 3.24 |
| v1, the same seeds as below | 0.715 / 0.663 | 204 / 291 | 2.66 / 3.33 |
| with the correction | **0.733** / **0.673** | 206 / 303 | 3.03 / 3.83 |
| with the correction, range 0.95 | 0.732 / 0.664 | **201** / 299 | 2.91 / 3.68 |
| with the correction, range 0.90 | 0.720 / 0.663 | 204 / 296 | 2.78 / 3.53 |

At 0.95 the female voice is ahead of v1 on all three lines. The male voice keeps more of its range (closer to the speaker
than v1) at a cost in pitch error that is about the size of v1's draw-to-draw noise. 0.95 is used for the 300 test sentences.

## 29. The melody's slow part and its syllables

The tone features measure each syllable against its phrase's straight line through the syllable means (`tone.features`).
Splitting the pitch of each voice at the syllable level into that line and the syllables' heights around it, on the 300
test sentences in v1's own sound (same seeds; speaker's width in brackets):

| | phrase line width (st) | phrase line match | syllable height width | syllable height match |
|---|---|---|---|---|
| v1, female | 1.56 (1.61) | 0.914 | 1.80 (2.01) | 0.590 |
| with the correction, female | 2.01 (1.61) | 0.915 | 1.96 (2.01) | 0.592 |
| v1, male | 1.43 (1.56) | 0.756 | 2.60 (3.10) | 0.588 |
| with the correction, male | 1.92 (1.56) | 0.787 | 2.90 (3.09) | 0.593 |

* **The phrase line is easy, the syllables are hard.** Both systems follow the speaker's phrase line closely and the
  syllable heights only at 0.59. The correction widens the syllables to almost the speaker's width but does not place them
  better.
* **The correction makes the phrase line 25 to 35 % wider than v1's** without following it better: v1's decoder already
  draws a line of about the right width from its own plan, and the correction adds more (the "spent twice" of section 14).
  On the 40 dev sentences, where the speakers' lines are of another width, it is 17 % (female) and 7 % (male) too wide.
* **Narrowing only the phrase line does not help.** `V1TTS.plan_trend` (`--plan_trend`) scales it and leaves the syllables
  and the tone lines alone. At 0.85 on top of the 0.95 range, dev sentences, v1's sound: pitch error 201.0 to 199.8 cents
  (female) and 298.4 to 299.0 (male), melody match 0.732 to 0.727 and 0.664 to 0.656. The phrase line is the part that
  matches best, so taking width from it lowers the match about as much as it lowers the error. Not used.

The other lines at this stage, 300 sentences (recordings / v1 / with the correction):

| | female | male |
|---|---|---|
| pitch movement (st) | 3.00 / 2.73 / 3.15 | 3.82 / 3.21 / 3.75 |
| tone gap (st) | 1.69 / 1.61 / **1.67** | 2.37 / **2.37** / 2.64 |
| tone AUC | 0.736 / 0.744 / **0.734** | 0.720 / 0.744 / **0.741** |
| syllable contour error (st) | – / **2.31** / 2.37 | – / **3.25** / 3.33 |
| syllable height match | – / 0.590 / **0.592** | – / 0.587 / **0.592** |

The male tone gap overshoots on these sentences (on the dev sentences it was 1.6 % short), and the contour error follows the
wider syllables at the same match.

## 30. Guidance toward the text and toward the speaker separately

OmniVoice guides each step by the difference between its prediction with the text and speaker prompt and without either.
`rebuild.py --text_guidance T --prompt_guidance P` adds a third row with the text but without the prompt (a condition
OmniVoice was trained with) and guides toward each separately; equal weights give the usual guidance (checked to 1e-5).
Lower guidance sounded more natural but made more recognizer errors (section 26). The 40 dev sentences, all with
`--fix_spots -2` (section 27), female / male:

| | UTMOS | lowest tenth | errors, recognizer / STT | clarity | melody match | pitch error |
|---|---|---|---|---|---|---|
| OmniVoice | 4.10 / 3.95 | 3.68 | 72 / 72 | 3.276 | 0.486 / 0.550 | 329 |
| guidance 2 | 3.97 / 3.96 | 3.70 | 71 / 74 | 3.256 | 0.701 / 0.653 | 257 |
| guidance 0.5 | 4.00 / 4.10 | 3.82 | 71 / 84 | 3.258 | 0.695 / 0.658 | 260 |
| **text 2, speaker 0.5** | 4.01 / 4.02 | **3.73** | **67** / 76 | 3.262 | **0.716** / **0.665** | 254 |
| v1 | 3.43 / 3.39 | 2.87 | 109 / 109 | 3.262 | 0.711 / 0.659 | 245 |

Strong guidance toward the text and weak guidance toward the speaker keep the pronunciation of guidance 2 (fewest recognizer
errors of all) and most of the naturalness of guidance 0.5. Its one clip under 3.0 is a surprised reading whose recording
scores 2.83 itself (OmniVoice reads it flat: 3.92). This setting goes to the 300 test sentences.

## 31. The final settings on the 300 test sentences, and where the melody is lost

The settings of sections 27-30 (female range 0.95, male 0.90, `--fix_spots -2`, guidance 2 toward the text and 0.5 toward
the speaker) were rebuilt on the 300 test sentences. The run was stopped at 186 (106 female, 80 male), because the first
109 scored ones already show what holds it back. Against v1 on those 109 (`scorecard gate`):

| line | advantage | 95 % interval | verdict |
|---|---|---|---|
| naturalness (UTMOS) / its lowest tenth | +0.67 / +0.80 | +0.61 to +0.72 / +0.66 to +0.90 | better |
| clarity (DNSMOS) | +0.044 | +0.027 to +0.062 | better |
| CER / WER, recognizer | +0.016 / +0.050 | | better |
| CER / WER, MeiteiLon STT | +0.013 / +0.040 | | better |
| clips under 3.0 | +0.11 | +0.06 to +0.17 | better |
| pitch movement (closer to the speaker) | +0.23 | +0.10 to +0.34 | better |
| melody match / syllable height match | +0.004 / +0.002 | | ahead, not sure |
| tone AUC / tone gap / position error | -0.002 / -0.13 / -0.25 | | behind, not sure |
| **pitch error (cents)** | **-7.7** | -13.5 to -1.0 | **worse** |
| **syllable contour error (st)** | **-0.14** | -0.23 to -0.05 | **worse** |
| **length** | **-0.017** | -0.018 to 0.000 | **worse** |

**Length.** v1's durations do not change from one draw to the next, so the source has v1's exact lengths. The new voice is
longer only by the 0.2 s of padding (section 22): female 1.031 and male 1.005 of the recordings' length, against v1's 1.013
and 0.988 (OmniVoice 0.758 and 0.972).

**The source melody is not the problem.** Scored in v1's own sound, the source (v1 with the correction and the range) is
level with v1 on the tone lines; the rebuild is where they are lost:

| 300 sentences | tone gap, F / M | tone AUC, F / M | contour error, F / M |
|---|---|---|---|
| recordings | 1.685 / 2.374 | 0.736 / 0.720 | |
| v1 | 1.607 / **2.373** | 0.744 / 0.744 | 2.310 / **3.249** |
| source | 1.603 / 2.386 | **0.733** / **0.739** | **2.307** / 3.296 |

| the 109 scored | tone gap, F / M | contour error, F / M |
|---|---|---|
| recordings | 1.525 / 2.037 | |
| v1 | 1.499 / 2.015 | 2.306 / 3.449 |
| source | 1.493 / 2.012 | 2.320 / 3.482 |
| new voice | 1.411 / 2.228 | 2.379 / 3.659 |

**Where the rebuild loses it.** The new voice has a 100 ms lead-in; with that taken out, its pitch follows the source closely
inside voiced stretches (median 0.2 st away; female 65 cents, male 84 cents RMS), and half of what differs is within 30 ms
of the edge of a voiced stretch. The new voice also voices frames the source leaves unvoiced (female 2.9 %, male 5.7 % of
all frames), 72-88 % of them within 20 ms of a voiced stretch, and 7 % of those read an octave off. In the male voice some
are loud sound in pauses (-16 dB where the source is at -40 dB), where OmniVoice makes the first codebook itself. These
frames are the extra pitch error. Compared only where the source is voiced, the new voice has its source's error:

| pitch error (cents) | female (67) | male (49) |
|---|---|---|
| source | 194.2 | 299.5 |
| new voice, as scored | 202.8 | 302.3 |
| new voice, only where the source is voiced | 195.7 | 288.6 |

The extra voicing is not chance. `rebuild.py --repair N` re-makes the frames where the new voice leaves the source's pitch
(voiced where the source is not, or more than 2 st away) with new randomness and keeps a stretch only if it gets closer.
On two dev sentences two passes reduce such frames from 22 to 21 and from 23 to 19: the extra voicing comes back each time.

**The fill model guesses the fine pitch.** Rebuilt the same way from their own first codebook, the speaker's real
recordings (dev, section 26) have a pitch error of 111 cents and a syllable contour error of 2.18 st against themselves. The
first codebook holds most of the melody but not its detail or where the voicing ends (section 13), so trial 4 fills them
in with what is typical. So the next step is a fill model that is told the pitch and voicing of its source frame by frame.

**The extra voicing is not chance** (6 dev sentences, 3 seeds each): about half of the codec frames that leave the source do
so at every seed, and picking the seed whose speech leaves its source least does not lower the pitch error against the
recordings (source 245.9 cents; the three seeds 252.1, 246.2 and 248.6; the seed chosen that way 249.6).

## 32. Telling the fill model the pitch (CPU trial 6)

`omni/pitch.py` gives the fill model each frame's pitch as one more input: an embedding of the pitch in each 10 ms step
of the 40 ms frame (semitones above 55 Hz, a row per third of a semitone, one row for unvoiced and one for "not given"),
added to the frame's codebook embeddings. It starts at zero, so the model first speaks exactly as before. Trial 6 trains it
from trial 4 for 280 steps on the same 4.1 hours of Rasa (`train.py --pitch`; `omni/pitch_data.py` adds each clip's
pitch to the training data): three quarters of the samples are the rebuild task, a third of those also with the first
codebook hidden where the clip is unvoiced (`--voiced_fill`), a third at a few random spots (`--spot_fill`); the new table
learns at 1e-3. 56 minutes on 4 CPUs.

**The real recordings rebuilt from their own first codebook and pitch** (40 dev sentences), against trial 4 rebuilt the
same way:

| | trial 4 | trial 6 | trial 6 against trial 4 (95 % interval) |
|---|---|---|---|
| pitch error against the recordings (cents) | 111.5 | 111.0 | +0.5 (-16.8 to +17.5), not sure |
| syllable contour error (st) | 2.18 | 2.24 | -0.06, not sure |
| naturalness (UTMOS) | 3.87 | 3.81 | **-0.05 (-0.10 to -0.01), worse** |
| voicing added / dropped, female (same timeline) | 2.55 / 1.83 % | 2.77 / 1.65 % | |
| voicing added / dropped, male | 4.00 / 2.49 % | 3.81 / 2.41 % | |
| pitch gap where both voiced, female / male (cents) | 113 / 171 | 116 / 152 | |

**Guidance toward the given pitch** (`rebuild.py --pitch_guidance G`: one more row, the first without the pitch, and the
difference added G times), 6 dev sentences with the final settings, same timeline against the source:

| | trial 4 | trial 6 | trial 6, G = 3 |
|---|---|---|---|
| voicing added, female / male | 2.19 / 4.77 % | 1.60 / 4.20 % | 1.88 / 4.03 % |
| pitch gap where both voiced, female / male (cents) | 63 / 61 | 71 / 58 | 60 / 58 |

The model learns to use the pitch only weakly: with the first codebook visible, the pitch adds little that the loss can
see in 280 steps, and guidance cannot make much of a small difference. Trial 4 stays; the code stays for a longer run.

## 33. Edges, speaking rate and the most typical melody (dev sentences)

**Two settings that move the pitch error but cost elsewhere** (40 dev sentences, against the final settings `t4tp_vm`):

| | pitch error (cents) | naturalness (UTMOS) | other lines |
|---|---|---|---|
| final settings, 16 steps | 254 | 4.01 | |
| 32 steps | 248 | 4.03 | flatter: pitch movement 3.29 st (3.43), tone gap 1.71 (1.94), **syllable height match -0.058, worse** |
| frames that leave the source given v1's own codes (all eight codebooks) | 244 | **3.82, worse** | **recognizer errors worse**, height match worse |

Neither is used: the pitch error follows the source again only where the clip goes back to sounding like v1.

**Where the length goes.** Silence before and after the speech (energy within 35 dB of the clip's loudest frame), and
the length against the recordings':

| | female: lead / trail (s) | female: whole clip / speech only | male: lead / trail (s) | male: whole clip / speech only |
|---|---|---|---|---|
| recordings | 0.09 / 0.10 | 1.000 / 1.000 | 0.07 / 0.17 | 1.000 / 1.000 |
| v1 | 0.10 / 0.11 | 1.020 / 1.019 | 0.07 / 0.09 | 0.992 / 1.005 |
| source melody (v1 with the corrections) | 0.09 / 0.10 | 1.007 / 1.007 | 0.07 / 0.09 | 0.978 / 0.990 |
| final settings | 0.19 / 0.20 | 1.031 / 1.005 | 0.18 / 0.18 | 1.008 / 0.988 |
| OmniVoice, same prompts | 0.30 / 0.16 | 0.773 / 0.731 | 0.26 / 0.17 | 0.945 / 0.911 |

The new voice speaks exactly as long as its source; the extra length is OmniVoice's 0.1 s pad of silence on each side
(exact zeros, so it can be cut back exactly). Cutting it, against the same clips with it:

| pad cut | naturalness (UTMOS) | word errors (Whisper) | length line |
|---|---|---|---|
| both sides | **-0.024, worse** | **-0.010, worse** | +0.005 |
| before the speech | **-0.017, worse** | **-0.010, worse** | +0.006 |
| after the speech | -0.003 | 0 | +0.006 |

The naturalness predictor and the recognizer want the silence before the speech, not the one after it.
`rebuild.py --trail_pad 0` cuts only the pad after the speech.

**v1's speaking rate.** `baselines/v1_rate.py` sets the time v1's duration model gives each text, from its first syllable
to its last, against the same span in the recording (the forced-alignment syllable spans of the melody features), on the
2,147 Rasa clips v1 was not trained on, per speaker and style group (`assets/v1_rate.json`):

| v1 against the speaker | female, read-aloud styles | female, other styles | male, read-aloud styles | male, other styles |
|---|---|---|---|---|
| speech only | 1.005 | 0.990 | 0.985 | 0.990 |
| whole clip | 0.991 | 0.974 | 0.968 | 0.985 |
| clips | 614 | 500 | 615 | 418 |

v1 speaks within 1.5 % of the speakers' rate; most of what it lacks in whole-clip length is silence at the edges.
`V1TTS.rate` divides v1's durations by these ratios, so the source speaks at the speakers' measured rate.

**The bundle: the most typical of 8 melody draws, the speakers' rate, no pad after the speech** (`t4tp_vm_d8r`,
otherwise the final settings), 40 dev sentences:

| line | v1 | OmniVoice, same prompts | final settings | the bundle |
|---|---|---|---|---|
| naturalness (UTMOS) | 3.41 | 4.02 | 4.01 | 4.02 |
| clips below 3.0 | 0.17 | 0.00 | 0.03 | 0.00 |
| clarity (DNSMOS) | 3.26 | 3.28 | 3.26 | 3.27 |
| character errors (MeiteiLon STT) | 0.049 | 0.033 | 0.034 | 0.032 |
| pitch error (cents) | 245 | 329 | 254 | 244 |
| syllable contour error (st) | 3.00 | 3.65 | 3.02 | 2.89 |
| length against the recordings | 1.01 | 0.85 | 1.02 | 1.01 |

Against v1 the bundle is ahead on every line but the tone gap (-0.13 st, not sure): the male voice's tone gap falls from
the source's 2.25 st to 1.76 in the rebuild (the speaker's 2.29; v1's 2.14). Against OmniVoice with the same prompts it is
ahead or level on every line but naturalness (-0.006), clarity (-0.001) and recognizer word errors (-0.002), none sure.

## 34. The most typical melody and the male tones

Which part of the bundle lowers the male voice's tone gap? The male dev sentences rebuilt from four sources (same settings;
the typical-of-8 source with the speakers' rate three times, with three seeds):

| male, 20 dev sentences | source tone gap | rebuilt | change | pitch error, source / rebuilt (cents) |
|---|---|---|---|---|
| one draw (the final settings) | 2.22 | 2.07 | -0.15 | 296.7 / 298.8 |
| one draw, speakers' rate | 2.09 | 2.03 | -0.06 | 301.4 / 297.6 |
| typical of 8 | 2.15 | 1.69 | -0.46 | 285.5 / 307.5 |
| typical of 8, speakers' rate | 2.25 | 1.76 / 1.56 / 1.55 | -0.49 to -0.70 | 284.7 / 290.1, 295.3, 288.7 |

(Speaker: 2.29; v1: 2.14 and 283.8 cents.) The rate is harmless; the typical-of-8 choice is what the rebuild flattens.
The loss is in the 8 sentences that are not read aloud (emotions, names, assistant commands: speaker 1.49, typical of 8
with the rate 2.34 before the rebuild, 0.99 to 1.44 after). On the 12 read-aloud ones (speaker 2.90) it is 2.19 before and
1.94 to 2.02 after, against 2.25 and 2.26 for one draw and 2.04 and 1.88 for one draw at the speakers' rate. The 300 test
sentences are all read aloud. The rebuilt male pitch error moves by up to 20 cents between similar sources and by about 3
between seeds, so these 20 sentences cannot separate the sources on it.

## 35. v1's silence kept in the male pauses

With the male voice, only v1's voiced frames are kept (section 23), so OmniVoice makes every other frame, pauses included,
and now and then it voices one of them. `--keep_quiet 35` also keeps v1's first-codebook codes where its clip is more than
35 dB below its loudest frame (a quarter of the male frames; 59 % are voiced). The 20 male dev sentences, against the bundle
of section 33:

| male, 20 dev sentences | naturalness | clarity | pitch error | contour error | tone gap | position error | voicing added |
|---|---|---|---|---|---|---|---|
| speaker | 3.76 | 3.24 | | | 2.29 | | |
| v1 | 3.39 | 3.21 | 283 | 3.54 | 2.14 | 0.47 | |
| OmniVoice, same prompts | 3.95 | 3.25 | 341 | 3.85 | 1.45 | 0.66 | |
| the bundle | **4.04** | 3.24 | 291 | 3.34 | 1.76 | **0.35** | 5.9 % |
| v1's silence kept | 3.99 | 3.21 | **282** | **3.27** | 1.91 | 0.47 | 4.3 % |

("Voicing added": frames voiced in the rebuild but not in its source.) The melody lines move the right way, none surely, but
naturalness falls surely (-0.05; interval -0.10 to -0.005), and naturalness is the closest line against OmniVoice. Not
used.

## 36. What the audio codec alone keeps of the speaker

The new voice is less like the real speaker than v1 (on the 40 dev sentences 0.794 against 0.826; female 0.819 against
0.837, male 0.768 against 0.815). To see how much of that is the codec that turns OmniVoice's codes into sound, the 40
real recordings went through it and back with nothing generated ([meiteilon2/omni/roundtrip.py](../meiteilon2/omni/roundtrip.py):
8 codebooks, 25 frames a second; the output lines up with the input, waveform correlation 0.87):

| 40 dev sentences | likeness | female | male |
|---|---|---|---|
| recordings | 0.819 | 0.833 | 0.804 |
| v1 | **0.826** | **0.837** | **0.815** |
| recordings through the codec and back | 0.738 | 0.764 | 0.712 |
| the same, raised to the rebuild's input loudness first | 0.728 | 0.760 | 0.696 |
| OmniVoice on its own, same prompts | 0.793 | 0.811 | 0.776 |
| the new voice (section 33's bundle) | 0.794 | 0.819 | 0.768 |

The codec alone takes away more of the speaker (-0.081) than the whole rebuild does (-0.025 from the recordings): codes the
model generates come out more like the speaker than a real recording's own codes. So the round trip is not a fixed ceiling,
but it shows that the decoder is where most of a real voice is lost, and v1 has no codec in its path (section 20 found that
the prompts are not the limit). Likeness is not a line of the release rule's scorecard; a decoder that keeps more of the
speaker, such as the codec's decoder trained on these two speakers, is the most direct way to close it.

## 37. Several decoder draws of the same melody

On the 300 test sentences the new voice's clarity follows v1's sentence by sentence (DNSMOS, rank correlation 0.52; signal
part 0.48), while OmniVoice's does not follow the recordings' (0.02), and its lead over the new voice is largest where v1 is
least clear (0.38). So a clearer source should give a clearer new voice. v1 draws its mel with noise (temperature 0.8):
`V1TTS.decoder_draws` decodes several draws of the same plan (the first is exactly a single draw's, for every sentence; the
others come from random streams jumped ahead) and `pick_draw` keeps one. The pick must not use the scorecard's own judges,
so the candidates were judges it does not use: torchaudio's SQUIM (estimated PESQ and STOI) and DNSMOS P.808 (Microsoft's
other network, trained on other ratings). On v1's 300 test clips SQUIM follows UTMOS (rank correlation 0.36 to 0.40) and
P.808 follows DNSMOS P.835 (0.32), each not the other. Four draws of each of the 40 dev sentences, v1's sound (before the
rebuild), against draw 0 (95 % intervals in brackets):

| picked by | naturalness | clarity (DNSMOS) | its signal part |
|---|---|---|---|
| draw 0 (the bundle's source) | 3.454 | 3.292 | 3.513 |
| SQUIM PESQ | 3.503 (+0.05, -0.03 to +0.13) | 3.270 (-0.02, -0.05 to +0.01) | 3.496 |
| SQUIM STOI | 3.457 | 3.269 | 3.500 |
| DNSMOS P.808 | 3.481 | 3.273 (-0.02, -0.04 to +0.00) | 3.501 |
| P.808 and PESQ together | 3.486 | 3.281 (-0.01, -0.03 to +0.01) | 3.507 |
| the draw closest to the mean mel | 3.431 | 3.267 (-0.03, -0.05 to -0.00) | 3.495 |
| (the best by DNSMOS P.835 itself, for scale) | 3.469 | 3.338 (+0.05) | 3.554 |

Draws of the same melody differ little in clarity (the best of four is only 0.05 above draw 0), and none of the other judges
finds the clearer one. So more draws are not used.

## 38. Where the new voice is less clear than OmniVoice

The 116 test sentences of section 31's run (the settings are still chosen on the dev sentences; this only looks at why).

**A small shift almost everywhere, not a few bad clips.** The new voice is below OmniVoice's clarity (DNSMOS) in 65 of
the 116 sentences, by 0.021 at the median (0.018 with the top and bottom tenth left out).

**It follows v1's clarity, sentence style by sentence style** (DNSMOS; OmniVoice is about level across styles):

| voice, style (sentences) | recordings | v1 | OmniVoice | new voice |
|---|---|---|---|---|
| female, book (8) | 3.45 | 3.48 | 3.37 | **3.49** |
| female, conversation (8) | 3.43 | 3.36 | 3.36 | 3.37 |
| female, news (10) | 3.34 | 3.30 | **3.41** | 3.31 |
| female, Wikipedia (41) | 3.39 | 3.34 | **3.44** | 3.40 |
| male, book (6) | 3.39 | 3.37 | 3.38 | **3.40** |
| male, conversation (3) | 3.33 | 3.33 | 3.37 | **3.42** |
| male, news (6) | 3.41 | 3.33 | **3.39** | 3.30 |
| male, Wikipedia (34) | 3.39 | 3.32 | **3.40** | 3.37 |

Where v1 is clear, so is the new voice; on the news sentences, which the speakers and v1 read fastest (9.4 and 9.8
characters a second), it gains nothing over v1.

* **Not a duller sound.** Its long-term spectrum is within 1 dB of OmniVoice's in each band up to 6 kHz (both lose the
  same 2 to 4 dB above it), and its voice quality (cepstral peak in the voiced frames) is OmniVoice's.
* **Partly chance.** The 10 sentences furthest behind, rebuilt with two other seeds: clarity 3.235 becomes 3.349 and 3.283
  (OmniVoice 3.477). One sentence's clarity moves by 0.08 from seed to seed, but these sentences stay behind.
* **No judge outside the scorecard hears the difference between seeds.** Across the seeds of each sentence, clarity's
  correlation with SQUIM's PESQ is -0.03, with its STOI -0.16, with DNSMOS P.808 -0.08 and with how likely OmniVoice finds
  the clip given its text and speaker (its codes hidden a quarter at a time) +0.11. Picking the seed by any of them gives 3.27 to 3.31, against
  3.29 for any one seed. So the rebuild does not pick among seeds.

**The extra recognition errors are v1's.** Of the characters the new voice gets wrong and OmniVoice gets right, 25 of 27
(IndicConformer) and 39 of 39 (MeiteiLon STT) are in sentences where v1 also errs: v1's way of saying a word that the
rebuild keeps (section 27's spots catch only some). For example ꯃꯊꯛꯇ said without its ꯊ (in two sentences),
ꯍꯦꯂꯤꯑꯣꯗꯣꯔꯁ with ꯤꯑꯣ run together, and ꯚ said as ꯕ.


## 39. The final settings on all 300 test sentences

The bundle (most typical of 8 melody draws, trial 4, female all frames, male voiced frames, spots at -2, guidance 2 text /
0.5 speaker, no trailing pad) on the 300 test sentences, all scored (`bench/r300_final.json`):

| | recordings | v1 | new voice | OmniVoice |
|---|---|---|---|---|
| CER / WER | 0.033 / 0.176 | 0.038 / 0.183 | 0.023 / 0.139 | **0.022 / 0.128** |
| CER / WER (STT) | 0.035 / 0.181 | 0.039 / 0.188 | 0.026 / 0.150 | **0.024 / 0.144** |
| UTMOS / low tenth | 3.96 / 3.62 | 3.45 / 3.05 | **4.03** / 3.73 | 4.02 / **3.77** |
| bad clips | 0 | 7 % | 0 | 0 |
| DNSMOS | 3.35 | 3.30 | **3.33** | 3.31 |
| pitch correlation / error (cents) | | **0.694 / 237** | 0.690 / 250 | 0.533 / 320 |
| syllable height corr. / contour error (st) | 1 / 0 | **0.587 / 2.83** | 0.561 / 3.05 | 0.386 / 3.68 |
| tone AUC / gap (st) | 0.725 / 2.04 | 0.743 / 2.00 | 0.727 / 1.99 | 0.680 / 1.77 |
| pitch movement (st) | 3.41 | 2.97 | **3.33** | 3.58 |
| length against the recording | 1.00 | 0.98 | **1.00** | 0.86 |
| likeness to the speaker (not a line) | 0.844 | 0.843 | 0.822 | 0.812 |

* **Against v1: better on 10 lines, worse on 3.** Better: naturalness and its low tenth, bad clips, clarity, all four
  error rates, pitch movement and length. Worse: pitch error (-13.9 cents, -19.8 to -7.9), syllable height (-0.027) and
  syllable contour (-0.22 st). Level: pitch correlation, tone, melody by position.
* **Against OmniVoice: better on 8 lines, worse on 1.** Better: clarity and every melody and tone line, pitch movement,
  length. Worse: MeiteiLon STT's character errors (-0.0027, -0.0050 to -0.0005). Level: the other error rates, naturalness
  and its low tenth, melody by position.
* **So the goal is not reached.** What is left is a tug-of-war: the melody lines want more of v1, and the recognizers want
  more of OmniVoice (the extra errors are v1's, section 38).
* **The melody is lost in the rebuild, not in the source.** On the 186 sentences scored first, the source's pitch error
  is v1's (242.9 against 242.1 cents), and the new voice's is 255.4, in both voices (female 196 to 209, male 283 to 295).
  Without the frames more than 600 cents off, the three are within 7 cents (186.8, 191.7, 193.6); the new voice has more
  such frames (2.36 % against 2.06 %). Its own track also jumps more: frames more than 600 cents from their neighbours,
  per 1000 voiced, male 7.4 against 3.0 for its source (the recordings 6.5), female 4.9 against 4.0 (5.2).

## 40. Two dev tests that trade one line for another

* **Looser spots** (`--fix_spots -1.25`, 6.3 % of the frames re-made instead of 2.5 %): fewer recognizer errors (CER 0.029
  against 0.031, STT 0.029 against 0.032, WER STT 0.163 against 0.182; ahead, not sure) and clarity +0.02, but pitch error
  254 against 244 cents and syllable contour 3.05 against 2.89 st, and one clip under 3.0. Where OmniVoice re-makes a spot,
  it also makes that spot's melody.
* **Turning down the extra voicing in the audio** (-15 dB on the 10 ms frames voiced in the new voice but not in its
  source, 4.3 % of them, with short fades): pitch error 241 against 244 cents, but naturalness -0.23 (worse) and clarity
  -0.05 (worse). At -30 dB the voicing goes (0.9 % left instead of 4.3 %), but one sentence's pitch error doubles because
  the alignment to the recording changes. Not used: the fix has to be made in the codes, not in the sound.

## 41. Where the pitch error against v1 is lost

**A few sentences carry it.** On the 300, the new voice's pitch error is 11.1 cents above its source's (251.1 against
240.0; v1 236.5), but the median sentence loses only 5.2. The 30 sentences that lose most carry 93 % of the loss; over the
other 270 it is +0.9. In those 30 the new voice follows its source closely (its pitch against the source's: correlation
0.93 to 0.96) and the alignment to the recording is the same (the two warps never differ by more than 150 ms). What
differs is a few frames an octave or more off: in one sentence 4.6 % of the compared frames, which alone take its error
from 217 to 421 cents.

**These frames are mostly the pitch tracker's octave errors**, on short stretches that are not really voiced (pYIN, a
second tracker, calls them unvoiced). Frames more than 13 semitones above the clip's median, per 1000 voiced frames:

| | female | male |
|---|---|---|
| recordings | 6.1 | 9.8 |
| v1 | 5.7 | 5.9 |
| source (v1 with the melody correction) | 5.0 | 5.6 |
| new voice | 5.9 | 8.7 |
| OmniVoice | 10.7 | 8.6 |

The rebuild adds them. Of the new voice's such frames, 38 % (female) and 54 % (male) fall where its source is unvoiced,
14 % and 21 % at the edge of a voiced stretch, and only 39 % and 18 % where the source has one too. **Made unvoiced wherever
its source is unvoiced**, the new voice's pitch error would be 238.9 instead of 251.1 (female 204.1, male 273.7; v1 199.6 and
273.4): at its source's level, still 2.4 behind v1.

**Two things that did not work:**
* **Putting v1's own codes back** (`rebuild.py --put_back ST`, all codebooks, where the new voice leaves its source's pitch;
  the re-made spots excluded): at 3.6 % of the frames (voiced where the source is not) the pitch error drops 2 cents (242.2
  against 244.2 on dev) and naturalness drops 0.09 (3.92 against 4.01); at 3.9 % (also more than 6 st off) 2.4 cents and
  0.12. OmniVoice's codes and v1's do not join well.
* **The average of 8 melody draws** (`v1_onnx plan_combine="mean"`, its spread scaled back to the draws'): pitch error
  251.0 against 248.6 for the most typical draw (v1's own sound, dev). Draw-to-draw noise is not what is left.

## 42. The extra voicing, in the codes

**Where v1's lead on pitch error comes from.** On the 300 test sentences' aligned frames (the pitch error's own frames),
pitch correlation and width per voice (the speaker's width in brackets):

| | female corr | female width | male corr | male width |
|---|---|---|---|---|
| v1 | 0.730 | 2.59 (2.86) | 0.655 | 3.05 (3.58) |
| source (v1 with the melody correction) | **0.748** | 2.89 | **0.666** | 3.31 |
| new voice | 0.727 | 2.92 | 0.648 | 3.37 |
| new voice, made unvoiced where its source is | 0.744 | 2.86 | 0.664 | 3.25 |

The source places the melody better than v1 but moves it more, and with a correlation of about 0.7 the error rewards
moving less (it is lowest at about 0.7 of the speaker's width). v1 wins the line by being flat, not by being right. The
rebuild costs correlation; without its extra voicing most of it comes back, and with 5 % less movement on top the error
would be 233.9 cents against v1's 237.4 (as it is: 238.9).

**Telling the filling which codes are unvoiced does not help.** From half of the training clips (116,621 frames): which
codes real speech uses in unvoiced frames. The first codebook tells voicing 92.5 % of the time, the second and third 76 %
and 73 %, the others hardly better than chance (59 % of frames are voiced). `rebuild.py --unvoiced_bias 1` adds
log P(unvoiced | code) to every code's score where the source is unvoiced: pitch error 248.6 against 244.2 cents (dev),
correlation 0.684 against 0.696. The codes chosen there were already mostly unvoiced ones (first codebook: 8 % voiced codes,
4 % with the bias); the extra voicing is not in those choices.

**Where it is.** The extra voiced 10 ms steps are loud (median 16 dB below the clip's loudest) and sit at the edges of the
voiced stretches. Of the male voice's, 32 % are in the edge of a voiced code frame, 56 % in the unvoiced frame next to one
and 12 % deeper; of the female voice's, 50 %, 49 % and 2 %. The codec alone (v1 through all 8 codebooks and back) adds
1.8 % (female) and 3.0 % (male) extra voiced steps, the combined voice 4.6 % and 9.8 %. The male voice has more because its
unvoiced frames are made entirely by OmniVoice (section 23).

**Two dev tests:**
* **Male: keep v1's first codebook one frame beyond each voiced stretch** (`--voiced_grow 1`). Extra voicing 9.8 % to 6.4 %;
  pitch error 240 against 244 cents (male 281 against 290; its source 285, v1 284), correlation 0.707 against 0.696,
  syllable height 0.587 against 0.579, contour 2.85 against 2.89 st, tone gap 1.87 against 1.79 (recordings 2.02); all
  ahead, not sure. But naturalness is surely lower: 3.99 against 4.02 (male 3.99 against 4.04; OmniVoice's male 3.95).
* **Female: v1's whole codes at the unvoiced frames, given to the filling as context** (`--unvoiced_all F`; unlike putting
  them back afterwards, section 40, the filling fits around them). Extra voicing 4.6 % to 3.3 %, octave-high frames 4.1 to
  1.8 per 1000, but pitch error 205 against 198 cents and naturalness -0.02. Not used.

On the dev sentences the female voice's pitch error is already below v1's (198 against 206), on the 300 above it (213 against
199). The two sets differ in style (the dev set has the emotional ones). Section 44 makes a larger dev set in the test set's
styles.

## 43. Calmer voice prompts

The two voice prompts (section 15: the training clips most typical of each speaker) are among the squeakiest clips: frames
more than 13 semitones above the clip's median, per 1000 voiced, male 24 (more than 88 % of his training clips; median 0),
female 11 (more than 80 %; median 1.7). OmniVoice copies a prompt's habits, so the 16 ranked candidates of each voice were
measured, and the most typical one with no such frames and no pitch jumps over 6 semitones was taken: female
MNI_F_CONV_02485 (rank 4 of 16, 6.9 s), male MNI_M_WIKI_02366 (rank 7, the only clean one, 11.5 s). The 40 dev sentences,
bundle settings otherwise:

| | naturalness, female / male | clarity | pitch error | syllable height / contour | tone gap | pitch movement |
|---|---|---|---|---|---|---|
| typical prompts | 3.99 / **4.04** | 3.27 | **244** | **0.579 / 2.89** | 1.79 | 3.12 |
| calm prompts | **4.01** / 3.97 | 3.28 | 247 | 0.551 / 3.07 | 1.94 | 3.23 |
| recordings | | 3.24 | | | 2.02 | 3.58 |

Female octave-high frames drop (4.0 to 2.3 per 1000) and the tone gap and movement come closer to the speakers', but the
syllable contour is surely worse and the long male prompt costs naturalness. Not used.

## 44. A dev set in the test sentences' styles

The 40 dev sentences disagree with the 300 test sentences on the pitch decisions (section 42): they include the emotional
styles, and their speakers move their pitch differently. Rasa's other test sentences trained the melody correction, so
151 of its 2,147 training clips were held out instead (`benchmark/dev150.json`: half of the 300's count per voice and
style, female WIKI 31, CONV 21, NEWS 14, BOOK 9, male WIKI 25, CONV 25, NEWS 15, BOOK 11; 2 to 15 s; no benchmark text;
seeded), and a dev copy of the correction was trained on the other 1,996 with the same settings
(`python -m meiteilon2.tone.melody train ...`). The dev copy speaks only the dev set; the shipped correction
(`assets/melody.pt`) is unchanged. Recordings: `python scripts/fetch_rasa_test.py --from_items benchmark/dev150.json
--audio data/dev150`.

The dev copy on the held-out sentences, planned against real pitch (as in section 14):

| | female clip r | female height r | male clip r | male height r |
|---|---|---|---|---|
| v1's plan | 0.645 | 0.684 | 0.606 | 0.652 |
| corrected | 0.694 | 0.743 | 0.640 | 0.675 |

**In v1's sound** (the source: most typical of 8 draws, range 0.95 female / 0.90 male, the speakers' rate), against v1:

| | v1 | source | recordings |
|---|---|---|---|
| pitch error (cents), female / male | **197.1** / **258.0** | 197.8 / 270.2 | |
| pitch correlation, female / male | 0.734 / 0.682 | **0.752** / 0.683 | |
| syllable height corr., female / male | 0.562 / 0.599 | **0.597** / **0.610** | |
| syllable contour error (st), female / male | 2.30 / **3.06** | **2.27** / 3.08 | |
| tone gap (st), female / male | 1.68 / 2.31 | 1.63 / 2.44 | 1.88 / 2.37 |
| pitch movement (st), female / male | 2.59 / 3.27 | 2.86 / 3.52 | 3.02 / 3.71 |

The dev set looks like the 300: the source is behind v1 on pitch error (234.0 against 227.6 cents) while ahead on
correlation and syllable height. In the female voice the correction places the melody better and the error is lowest at
about 0.75 to 0.8 of the source's movement (186 cents with the movement scaled, against v1's 197). In the male voice it does
not reach the speech: correlation 0.683 against 0.682, so the wider movement only costs error (about 0.9 of it is
needed just to match v1).

## 45. A pitch encoder shared by all pitches, with masks that hide where the voicing is (CPU trial 7)

Trial 6's pitch table learned weakly (section 32). Two reasons are likely. A table row per third of a semitone sees few
examples per row in 4 hours of speech. And in its voiced-fill samples the hidden frames were exactly the unvoiced ones, so
the mask itself told the model where the voicing stopped and started; the pitch input had nothing left to add there.

Trial 7 changes both. The pitch goes through a small network shared by all pitches (`omni/pitch.py`, kind `mlp`): for each
10 ms step a given flag, a voiced flag, the height in semitones above 55 Hz and its sine and cosine at periods of 2, 4, 8, 16
and 32 semitones, so 52 numbers per 40 ms frame, then 52 → 256 → 1024 with the last layer starting at zero (the model first
speaks exactly as trial 4). In the voiced-fill samples, now half of the rebuild samples (`--voiced_fill 0.5`), the hidden
stretches of the first codebook are the unvoiced frames widened by 0, 1 or 2 frames on each side, drawn per sample
(`--voiced_fill_grow 2`), so the mask no longer shows where the voicing is: the model has to take that from the pitch. A
quarter are at a few random spots (`--spot_fill 0.25`). From trial 4, 280 steps on the same 4.1 hours of Rasa, the new
network at 1e-3, the rest at 2e-5. 72 minutes on 4 CPUs.

The first run was cut at step 255 by a restart of the machine, with nothing saved; its memory had crept from 8.5 to 12.9 GB
(trials 4 and 6 crept the same way). The second run used jemalloc as the memory allocator and stayed between 7.0 and 9.4 GB.

**Against trial 4** with everything else the same (the bundle's options, the dev source `d8r`), on 47 dev150 sentences (a
quarter of the set plus the 12 the trial 4 run had already made; 21 female, 26 male):

| | trial 4 | trial 7 | trial 7 against trial 4 (95 % interval) | source | v1 |
|---|---|---|---|---|---|
| pitch error (cents) | 237.9 | 236.5 | +1.5 (-8.3 to +12.6), not sure | 225.0 | 224.0 |
| female / male | 189.0 / 277.4 | 192.8 / 271.7 | | 184.5 / 257.7 | 186.0 / 254.8 |
| melody match | 0.693 | 0.712 | +0.019 (-0.005 to +0.044), not sure | 0.737 | 0.714 |
| syllable height match | 0.600 | 0.628 | +0.027 (-0.002 to +0.058), not sure | 0.630 | 0.611 |
| syllable contour error (st) | 2.80 | 2.79 | +0.01, not sure | 2.68 | 2.68 |
| naturalness (UTMOS) | 4.037 | 4.044 | +0.006, not sure | 3.372 | 3.359 |
| naturalness, worst tenth | 3.83 | 3.92 | +0.09, not sure | 2.99 | 2.94 |
| clarity (DNSMOS) | 3.314 | 3.317 | +0.003, not sure | 3.294 | 3.290 |
| recognizer error (CER, STT) | 0.018 | 0.019 | -0.001, not sure | 0.026 | 0.024 |
| voiced where the source is not, female / male | 5.4 / 8.1 % | 5.0 / 7.1 % | | | |
| frames 13+ st above the clip's median, per 1000 voiced, female / male | 3.4 / 5.5 | 3.8 / 6.3 | | | |

* **Trial 7 learns more than trial 6, but not much.** The melody match rises to v1's level and the syllable height match
  above it, the extra voicing drops by about a tenth, and naturalness holds; none of it is sure on 47 sentences.
* **The pitch error hardly moves** (female 3.8 cents worse, male 5.7 better) and stays 12 cents behind v1, surely: the
  frames an octave away are not fewer. Section 31 found that the new voice has its source's error where the source is
  voiced, so this error is in the frames voiced where the source is not, and a tenth fewer of them is too few.
* **The source alone is level with v1 on the pitch error** (225.0 against 224.0) with a better melody match (0.737
  against 0.714), because it moves more (3.13 against 2.88 st). Even a rebuild that lost nothing would only tie v1 there.

## 46. Where the rebuild loses pitch: the codec or the fill model

The scorecard's pitch match (`benchmark.pitch_match`) aligns a clip with its recording, compares the pitch where both are
voiced and takes the root mean square in cents. Split into frames off by more than 600 cents (mostly octave slips) and the
rest, on the 47 dev150 sentences of section 45 (`gross_split.py`), with the melody source also passed through OmniVoice's
codec alone, all eight codebooks kept (`omni/roundtrip.py`):

| 47 dev150 sentences | pitch error, female / male / both | without frames off by 600+ cents | frames off by 600+ cents (their share of the squared error) | voiced where the source is not, female / male |
|---|---|---|---|---|
| v1 | 186.0 / 254.8 / 224.0 | 189.3 | 1.6 % (24.5 %) | |
| source (`d8r`) | 184.5 / 257.7 / 225.0 | 191.1 | 1.6 % (24.3 %) | |
| source through the codec alone | 189.1 / 254.7 / 225.4 | 192.4 | 1.5 % (24.3 %) | 5.0 / 5.2 % |
| rebuilt by trial 4 | 189.0 / 277.4 / 237.9 | 192.0 | 1.8 % (29.1 %) | 5.4 / 8.1 % |
| rebuilt by trial 7 | 192.8 / 271.7 / 236.5 | 191.6 | 1.9 % (29.3 %) | 5.0 / 7.1 % |

* **Without the frames off by more than 600 cents, all five are within 3.1 cents** (189.3 to 192.4). The pitch error line
  is decided by the 1.5 to 1.9 % of frames that slip far.
* **The codec alone adds no pitch error overall** (225.4 against the source's 225.0; female +4.6, male −3.0). It voices
  about 5 % of the frames the source leaves unvoiced, but carries the source's pitch on into them.
* **The male voice loses only in the frames that slip far.** Without them trial 7's male error is 210.4, below the
  source's 213.1 and near v1's 209.3; with them 271.7. The extra slips sit where the source is unvoiced: 2.51 % of the
  compared frames slip where the source is voiced (the source itself: 2.53 %) and 0.40 % where it is unvoiced. There the
  male voice's first codebook is made anew (`--voiced_speakers M`), and trial 7 voices 7.1 % of those frames against the
  codec's 5.2 %. Both directions slip alike (trial 7: 1.37 % of compared frames above the recording, 1.54 % below; v1 1.20
  and 1.38 %).
* **The female voice loses 8.3 cents, spread over all frames**: 4.6 with the codec itself and 3.7 with the fill, not in the
  slips (0.71 % of its frames against the source's 0.69 %).

So the male voice's whole loss against its source is where its first codebook is made anew. A fill model that keeps those
frames unvoiced, or carries the source's pitch on into them as the codec does, would bring the male voice to its source's
pitch error, which is still 2.9 cents behind v1's: beating v1 needs a better source as well.

## 47. A narrower female melody with more of the tone push

In the female voice the source moves more than v1 (pitch movement 2.86 against 2.59 st, recordings 3.02 on the 75 female
dev150 sentences), and section 44 found its error lowest at about 0.75 to 0.8 of that movement. A narrower line also has a
smaller tone gap, which the tone fix's push can give back. Two female sources on all 75 female dev150 sentences, otherwise
as `d8r` (the dev copy of the correction, most typical of 8 draws, the speakers' rate): range 0.80 instead of 0.95, with
the tone fix at 0.65 as before or at 0.30 (0.70 of the network's average push per tone class instead of 0.35):

| female, 75 sentences, v1's own sound | pitch error | melody match | tone gap (recordings 1.88) | tone AUC (0.755) | pitch movement (3.02) | syllable height | syllable contour | UTMOS |
|---|---|---|---|---|---|---|---|---|
| v1 | 196.9 | 0.735 | 1.68 | 0.769 | 2.59 | 0.562 | 2.30 | 3.43 |
| range 0.95, tone fix 0.65 (`d8r`) | 197.4 | 0.754 | 1.63 | 0.748 | 2.86 | 0.597 | 2.27 | 3.52 |
| range 0.80, tone fix 0.65 | 187.6 | 0.755 | 1.40 | 0.746 | 2.47 | 0.589 | 2.21 | 3.45 |
| range 0.80, tone fix 0.30 | **187.3** | **0.757** | 1.53 | 0.769 | 2.49 | **0.595** | **2.20** | 3.48 |

Narrowing takes 10 cents off the pitch error at the same melody match. More of the push gives back half of the tone gap the
narrowing lost and helps every other line a little, except that the tone AUC moves from just under the recordings' value
to v1's, just over it. Rebuilt by trial 7, on the 21 female sentences of section 45:

| female, 21 sentences | pitch error | melody match | syllable height | syllable contour | gap to the recordings: tone gap / AUC / movement | UTMOS | DNSMOS | CER (STT) |
|---|---|---|---|---|---|---|---|---|
| v1 | 186.0 | 0.764 | 0.603 | 2.20 | 0.514 / 0.010 / 0.404 | 3.48 | 3.288 | 0.021 |
| trial 7 from `d8r` | 192.8 | 0.771 | 0.643 | 2.15 | 0.425 / 0.011 / 0.135 | 4.03 | 3.318 | 0.017 |
| trial 7 from range 0.80, tone fix 0.30 | **183.9** | **0.773** | **0.654** | **1.97** | 0.500 / 0.009 / 0.481 | 4.00 | 3.302 | 0.018 |

* **The rebuilt female voice now beats v1 on every melody line**: pitch error by 2.1 cents (it was 6.8 behind), melody
  match, syllable height, and syllable contour by 0.23 st. Its tone gap and AUC stay as close to the recordings as v1's.
* **It costs pitch movement and a little sound**: the female movement gap grows from 0.14 to 0.48 (v1 0.40), UTMOS drops by
  0.03 and DNSMOS by 0.016 (21 sentences, not sure).
* The movement line is the mean over both voices. On these sentences it is 0.42 with the male voice's 0.35, against v1's
  0.48. On the 300 it was 0.13 for the new voice (female 0.05, male 0.22) against v1's 0.44 and OmniVoice's 0.42.
* With the male voice still 16.9 cents behind v1 (section 46), the pitch error over all 47 sentences is 232.5 against v1's
  224.0.

## 48. Finding the male voice's octave slips without the recording

Section 46 puts the male voice's whole loss against its source in the frames its first codebook is made anew. Which of
them slip can be told without the recording: carry the source's pitch line across each unvoiced gap (its log-pitch joined
straight from one voiced frame to the next) and look for frames where the new voice is voiced, the source is not, and the
new pitch is far from that line. On trial 7's 47 dev150 sentences (`far_sim.py`), the scored pitch error with such frames
taken out of the new voice's pitch track (what a fix that made them unvoiced would give):

| trial 7, 47 dev150 sentences | female | male | both |
|---|---|---|---|
| as scored | 192.8 | 271.7 | 236.5 |
| unvoiced wherever the source is unvoiced (3.2 / 4.2 % of frames) | 186.3 | 255.2 | 224.4 |
| only frames more than 4 st from the line (0.22 / 0.39 %) | 191.0 | 260.4 | 229.4 |
| only frames more than 6 st from the line (0.17 / 0.24 %) | 191.1 | 261.0 | 229.7 |
| only frames more than 9 st from the line (0.15 / 0.21 %) | 191.1 | 261.0 | 229.8 |
| v1 | 186.0 | 254.8 | 224.0 |

A quarter of a percent of the male frames, all more than 6 semitones off, carry two thirds of the male voice's loss (10.7
of 16.5 cents). `rebuild.py --fix_far 6` puts the source's first-codebook code back at those frames (one frame wider on each
side, only where OmniVoice made the first codebook and outside the spots re-made for the text), fills codebooks 1-7 again
there, and keeps a stretch only if it then has fewer such frames. The source's own code carries its pitch on, as the codec
does (section 46).

On the 26 male sentences, rebuilt with trial 7 and the same first pass (a sentence with no such frames comes out
bit-identical):

| 26 male dev150 sentences | pitch error | frames off by 600+ cents (share of the squared error) | syllable height | syllable contour | movement gap | UTMOS | DNSMOS | CER (STT) |
|---|---|---|---|---|---|---|---|---|
| v1 | 254.8 | 2.3 % (29.7 %) | 0.613 | 2.96 | 0.56 | 3.263 | 3.292 | 0.026 |
| trial 7 | 271.7 | 2.9 % (36.8 %) | 0.623 | 3.16 | 0.35 | 4.054 | 3.316 | 0.020 |
| trial 7, `--fix_far 6` | 269.2 | 2.8 % (35.5 %) | 0.635 | 3.03 | 0.47 | 4.052 | 3.316 | 0.020 |

Against trial 7: pitch error +2.5 cents (not sure), syllable contour +0.12 st (sure), naturalness, clarity and errors the
same. The fix found such frames in 15 of the 26 sentences and mended them in 8; it costs no naturalness or clarity. It falls
short of the 10.7 cents the simulation promised because most slips sit in frames where the source's first codebook was
kept: the voicing mask that decides which first-codebook codes to keep calls them voiced, while the pitch tracker calls the
source unvoiced at those 10 ms steps. Looking at the four sentences that carry most of the simulated gain, two kinds of slip
show:

* **A short squeak at a voicing edge**: a 280 or 364 Hz blip for two or three 10 ms steps beside a stretch at about 100 Hz,
  where the source has nothing.
* **The source's own tracker slip, moved**: where the source itself has an octave-off blip next to a gap (55-61 Hz after
  130 Hz, or 374-386 Hz after 100 Hz), the new voice has one too, a step or two earlier or later, so that it falls where the
  source is unvoiced.

The movement gap grows (by 0.12, sure): the slips had been widening the measured pitch movement toward the recordings'
wider one. It stays ahead of v1's (0.56).

**Second form.** `--fix_far_codes` looks again at the frames where the source's first codebook was kept: there it fills
codebooks 1-7 again too, and a stretch the refill does not mend gets the source's own codes in all codebooks, if those mend
it. On the same 26 male sentences (the 15 with such frames rebuilt, the other 11 bit-identical to trial 7's):

| 26 male dev150 sentences | pitch error | frames off by 600+ cents (share of the squared error) | syllable height | syllable contour | movement gap | UTMOS | DNSMOS | CER (STT) |
|---|---|---|---|---|---|---|---|---|
| v1 | 254.8 | 2.3 % (29.7 %) | 0.613 | 2.96 | 0.56 | 3.263 | 3.292 | 0.026 |
| trial 7 | 271.7 | 2.9 % (36.8 %) | 0.623 | 3.16 | 0.35 | 4.054 | 3.316 | 0.020 |
| trial 7, `--fix_far 6` | 269.2 | 2.8 % (35.5 %) | 0.635 | 3.03 | 0.47 | 4.052 | 3.316 | 0.020 |
| trial 7, `--fix_far 6 --fix_far_codes` | **264.1** | 2.8 % (33.5 %) | 0.631 | 3.03 | 0.48 | 4.050 | 3.317 | 0.020 |

Against trial 7: pitch error 7.6 cents better (sure), syllable contour 0.13 st better (sure), UTMOS 0.004 lower (sure, but
small), the movement gap 0.13 wider (sure; still ahead of v1). Against
the first form: pitch error 5.1 cents better (sure), every other line within noise. The refill mended 10 of the 15
sentences, the source's own codes 4 more; one (NEWS_00480) was not mended.

**What is left: short blips the rebuild adds.** Blips found on the new voice alone (10 ms steps whose log-pitch is more than
6 semitones from its own running median over 50 ms on each side), and the pitch error with them taken out of its track:

| 26 male dev150 sentences | pitch error | without its own blips |
|---|---|---|
| v1 | 254.8 | 254.8 |
| source | 257.7 | 255.1 |
| trial 7, second form | 264.1 | 255.8 |

Taking v1's blips out changes nothing (they sit where the recording agrees or is unvoiced); the new voice's cost it 8.3 cents, about its whole remaining
gap to v1. Split by where they sit against the source (shares of all 10 ms steps):

| the second form's blips | share | pitch error without them |
|---|---|---|
| where the source is unvoiced (what `--fix_far` looks for) | 0.017 % | 261.8 |
| where the source is voiced and blips too | 0.052 % | 263.4 |
| where the source is voiced and on its line | 0.035 % | **259.8** |

Most of the cost sits where the source is voiced and fine: the rebuild throws the pitch off where its source was right. In the female voice (21 sentences, trial 7 from the narrower source, no slip fix
yet) the blips cost 3.5 cents (183.9 to 180.4), most of it (3.0) where the source is unvoiced. `--fix_far_voiced` now looks
where the source is voiced too, against the source's line smoothed by a running median over 50 ms on each side, so that
a blip in the source itself is not taken for its line.

**The voiced form does not pay off.** Trial 7 with `--fix_far 6 --fix_far_codes --fix_far_voiced` on the 47 sentences (the
male from the usual source, the female from the narrower one of section 47). It found such frames in 21 of the 26 male
sentences and 13 of the 21 female:

| 47 dev150 sentences | pitch error | melody match | syllable height | syllable contour | movement gap | UTMOS | DNSMOS | CER (STT) |
|---|---|---|---|---|---|---|---|---|
| male, v1 | 254.8 | 0.674 | 0.613 | 2.96 | 0.56 | 3.263 | 3.292 | 0.026 |
| male, second form | 264.1 | 0.674 | 0.631 | 3.03 | 0.48 | 4.050 | 3.317 | 0.020 |
| male, voiced form | 263.0 | 0.675 | 0.625 | 3.06 | 0.47 | 4.042 | 3.317 | 0.020 |
| female, v1 | 186.0 | 0.764 | 0.603 | 2.20 | 0.40 | 3.479 | 3.288 | 0.021 |
| female, no slip fix | 183.9 | 0.773 | 0.654 | 1.97 | 0.48 | 4.003 | 3.302 | 0.018 |
| female, voiced form | 185.7 | 0.769 | 0.657 | 1.99 | 0.55 | 3.973 | 3.302 | 0.018 |

In the male voice every line is within noise of the second form (pitch error 1.1 cents better); in the female voice the
pitch error is 1.9 cents worse, UTMOS 0.03 lower and its low tenth 0.14 lower, none of it sure but all on the wrong side.
The simulation takes a blip out of the track and nothing else; the fix changes the codes of three frames (120 ms) around
it, and keeps the change whenever that stretch has fewer far frames, even if its pitch moves further from the source
elsewhere. So the slip fix stays in its second form, for the male voice only (`--fix_far_speakers M`).

## 49. New speech against the same speech again (CPU trial 9)

More steps on the same 4.1 hours did not help (trial 5 after trial 4, trial 8 after trial 7). Trial 9 asks whether new
speech does: exactly trial 8 (280 more steps of trial 7's recipe from trial 7, seed 43), but on a fresh 4.2 hours of Rasa
(`configs/omni/train_cpu_trial9.json`): 2,261 clips from 13 blocks no earlier trial used, the same number of clips and the
same balance of voices, with the test and dev150 sentences left out. The rarer female styles (the assistant, digital and
some emotion styles) are not in the unused blocks; other female clips take their places. 78 minutes on 4 CPUs. The 47
dev150 sentences, rebuilt from the same source with the same options:

| 47 dev150 sentences | pitch error F / M / both | melody match | syllable height | syllable contour | UTMOS F / M | DNSMOS | CER (STT) | voiced where the source is not, F / M |
|---|---|---|---|---|---|---|---|---|
| v1 | 186.0 / 254.8 / 224.0 | 0.714 | | | 3.479 / 3.263 | 3.290 | | |
| trial 7 | 192.8 / 271.7 / 236.5 | 0.712 | 0.628 | 2.79 | 4.031 / 4.054 | 3.317 | 0.019 | 5.0 / 7.1 % |
| trial 8: 280 more steps, the same 4.1 h | 190.8 / 265.6 / 232.2 | 0.714 | 0.609 | 2.83 | 3.943 / 4.066 | 3.321 | 0.019 | 4.6 / 6.9 % |
| trial 9: 280 more steps, a fresh 4.2 h | 190.7 / 264.9 / 231.8 | 0.717 | 0.625 | 2.75 | 3.912 / 4.079 | 3.314 | 0.018 | 5.5 / 6.7 % |

* **Trial 9 against trial 8: every line within noise** (pitch error 0.4 cents better, syllable contour 0.07 st better,
  UTMOS 0.006 lower).
* **Trial 9 against trial 7**: UTMOS 0.039 lower (sure; the female voice 0.12), every other line within noise.
* **So new speech does what the same speech seen again does**: a few cents of pitch error, not sure, for a sure loss of
  the female voice's naturalness. At this size the fill model is not short of speech, and these trials give no grounds
  for training it on all 46 hours. Trial 7 stays.

## 50. Where the position line is lost: the male voice's phrase ends

The position line (how far each kind of syllable, by its place in the word and the phrase, is from the recordings' shape for
that place: height, slope, curvature and local height, averaged) is the one line where the 300-sentence run is behind both
v1 and OmniVoice: 0.427 against 0.207 and 0.378. Scored on its own, the 300 sentences' melody source (v1 speaking the
corrected melody, before the rebuild) gives **0.195, ahead of v1**. So the melody corrector does not lose it; the rebuild does.

| 300 test sentences: sum over the four syllable features of the bias against the recordings | before a comma | before a full stop | word-final | word-initial | word-medial | position error |
|---|---|---|---|---|---|---|
| v1 | 2.00 | 0.76 | 0.95 | 0.33 | 0.10 | 0.207 |
| melody source (v1 speaking the corrected melody) | 1.16 | 0.58 | 0.13 | 1.09 | 0.96 | 0.195 |
| new voice (the source rebuilt) | 3.07 | 2.83 | 0.78 | 0.80 | 1.06 | 0.427 |
| OmniVoice | 3.50 | 1.58 | 1.00 | 1.04 | 0.44 | 0.378 |

* **The phrase ends carry the loss**, and only in the male voice. Over the rhyme of a syllable before a comma or a full
  stop (four quarters, semitones about its mean), the male recordings fall (+0.51, +0.27, −0.23, −0.55), and so does the
  source (+0.39, +0.31, −0.13, −0.58); the new voice ends level and turns up (+0.04, −0.06, −0.16, +0.18), as OmniVoice
  does (+0.12, −0.11, −0.20, +0.18). The female voice keeps its source's shape (change −0.04, −0.05, +0.01, +0.07).
* **Not timing**: the new voice's rhyme starts and ends where the source's does (start +0 ms, end +6 ms on average), and
  measured over the source's own rhyme its last quarter is still 0.48 st higher (median 0.31).
* **The pitch tracks show two faults in the last 20–40 ms before the pause**: a two-octave jump (a squeak: about 480 Hz
  straight after 120 Hz), and, more often, a rise of 2–4 semitones where the source falls into a low creak (source
  81, 77, 70, 64 Hz; new voice 82, 91, 92, 94 Hz). The male voice keeps v1's first codebook only where v1 is voiced, and
  the fill model makes everything else; at a phrase end it follows OmniVoice's own habit of ending the male voice on a rise.
* **Holding v1's own codes there mends the pitch but costs naturalness** (`rebuild.py --final_codes N`: all of v1's
  codes on the last N voiced frames before each pause of 4 or more frames, and on the frame after; 26 male dev150
  sentences against the current male voice, trial 7 with the slip fix). With N = 2 (13.2 % of the male frames): pitch
  error 256.7 against 264.1 cents, syllable height 0.662 against 0.631, syllable contour 2.90 against 3.03 st, none sure;
  UTMOS 3.958 against 4.050 and its low tenth 3.745 against 3.924, both surely worse. With N = 1 (8.9 %): UTMOS 3.974,
  surely worse. As in section 41, OmniVoice's codes and v1's do not join well. Not used.
* **A source that falls more at phrase ends does mend it.** The rebuild follows its source's syllable-end shape on a
  straight line with an upward offset (300 test sentences, male, last quarter of the rhyme: rebuild = 0.69 × source
  + 0.28 st), so the melody corrector now adds a fall across each syllable before a comma or a full stop
  (`MelodyCorrector(tilt_pos=...)`: a straight fall of A semitones from the syllable's first point to its last). With
  A = 2 for the male voice (26 male dev150 sentences): v1 speaks 0.88 st of it into the last quarter (−0.69 → −1.57),
  and the rebuild keeps 0.56 of that (−0.20 → −0.76), as the line predicts. Against the recordings, the rebuilt phrase-end
  rhyme moves from (−0.84, −0.27, 0.00, +1.10) to (−0.19, −0.24, −0.08, +0.52), about where v1 is (−0.20, −0.27, 0.00,
  +0.47). The slope bias before a full stop drops from +3.6 to +1.6 (standard errors 1.5 and 2.2). The male pitch error
  drops from 264.1 to 253.5 cents, now below v1's 254.8 (not sure); UTMOS 4.035 against 4.050, DNSMOS 3.330 against
  3.317, both not sure. The low tenth of UTMOS reads 0.05 lower (sure by the bootstrap), but a different source means a
  different fill: the clip-to-clip change has an SD of 0.12 (mean −0.015, standard error 0.023), and three clips make the
  low tenth. On 26 sentences there are only 12 syllables before a comma and 22 before a full stop, and their position
  features have standard errors of 1 to 7, so the dev position error (0.391 against 0.488) cannot judge this; the 300 can.
  Kept for the male voice (`TILT_POS="before comma:2;before full stop:2"`).
* **The rest is the melody corrector's own bend at word-initial and word-medial syllables.** On the 300 its source
  curves them down against the recordings (curvature: male −1.03 and −0.71, female −0.46 and −0.58, standard errors about
  0.3; v1 −0.07 and −0.01, +0.49 and +0.12). With the corrector's change inside the syllable switched off at those two
  places (`shape_pos={"word-initial": 0, "word-medial": 0}`; the whole-syllable moves and the tone push stay), on the 47
  dev150 sentences at the candidate's settings, in v1's own sound: male word-initial −1.03 → −0.26 (v1 −0.24),
  word-medial −1.49 → −0.96 (v1 −0.36), standard errors about 0.5; the female does not move (−1.50 → −1.58 and
  −0.00 → +0.20) and shows no word-medial bend on dev. It costs the male 2.0 cents of pitch error (257.7 → 259.7) and
  0.03 st of syllable contour. Kept for the male voice only.

**The next 300-sentence check** therefore runs: female source at range 0.80 with tone fix 0.30 (section 47); male source
as `d8r` with the phrase-end fall of 2 st and no change inside word-initial and word-medial syllables; both rebuilt by
trial 7, the male with the slip fix (section 48).

**On the dev sentences against OmniVoice** (OmniVoice on the 47 dev150 sentences, same prompts, 32 steps; the candidate
before these two changes, female trial 7 from the narrower source, male trial 7 with the slip fix):

| 47 dev150 sentences | CER (STT) | WER (STT) | UTMOS | UTMOS low tenth | DNSMOS | melody match | pitch error | syllable height | syllable contour |
|---|---|---|---|---|---|---|---|---|---|
| recordings | 0.031 | 0.159 | 3.90 | 3.62 | 3.35 | | | | |
| v1 | 0.024 | 0.141 | 3.36 | 2.94 | 3.29 | 0.714 | 224 | 0.610 | 2.68 |
| OmniVoice | 0.019 | 0.117 | 3.96 | 3.73 | 3.31 | 0.553 | 311 | 0.411 | 3.44 |
| candidate | 0.019 | 0.125 | 4.03 | 3.84 | 3.31 | 0.718 | 228 | 0.635 | 2.65 |

The candidate is ahead of OmniVoice on naturalness and every melody line, level on CER and clarity, and behind on WER
(0.008). Against v1 it is behind on pitch error (by 4 cents, all of it the male voice) and on the position line. The
closer lines need more sentences than this: on these 21 female sentences OmniVoice's tone gap is nearly the recordings',
but on the 300 it is the furthest off (0.27 per voice, against 0.07 for the new voice and 0.04 for v1).

## 51. The newest version on all 300 test sentences

The candidate of section 50, on all 300 test sentences (`bench/r300_cand.json`):

- the female source at range 0.80 with the tone fix at 0.30;
- the male source with the phrase-end fall of 2 st and no change inside word-initial and word-medial syllables;
- both sources the most typical of 8 draws, at the speakers' rate;
- rebuilt by trial 7 with the bundle's options, the male voice with the slip fix (`--fix_far 6 --fix_far_codes`).

| | recordings | v1 | previous (section 39) | newest | OmniVoice |
|---|---|---|---|---|---|
| CER / WER | 0.033 / 0.176 | 0.038 / 0.183 | 0.023 / 0.139 | 0.025 / 0.143 | 0.022 / 0.128 |
| CER / WER (STT) | 0.035 / 0.181 | 0.039 / 0.188 | 0.026 / 0.150 | 0.027 / 0.152 | 0.024 / 0.144 |
| UTMOS / low tenth | 3.96 / 3.62 | 3.45 / 3.05 | 4.03 / 3.73 | 4.04 / 3.80 | 4.02 / 3.77 |
| bad clips | 0 | 7 % | 0 | 1 clip (0.3 %) | 0 |
| DNSMOS | 3.35 | 3.30 | 3.33 | 3.32 | 3.31 |
| pitch correlation / error (cents) | | 0.694 / 237 | 0.690 / 250 | 0.697 / 236 | 0.533 / 320 |
| syllable height corr. / contour error (st) | | 0.587 / 2.83 | 0.561 / 3.05 | 0.579 / 2.85 | 0.386 / 3.68 |
| tone AUC / gap (st) | 0.725 / 2.04 | 0.743 / 2.00 | 0.727 / 1.99 | 0.745 / 1.93 | 0.680 / 1.77 |
| pitch movement (st) | 3.41 | 2.97 | 3.33 | 3.03 | 3.58 |
| position error (both voices pooled) | | 0.207 | 0.427 | 0.307 | 0.378 |
| length against the recording | 1.00 | 0.98 | 1.00 | 1.00 | 0.86 |
| likeness to the speaker (not a line) | 0.844 | 0.843 | 0.822 | 0.816 | 0.812 |

* **Against v1: better on 10 lines, worse on none** (section 39: worse on 3).
  - Better: naturalness and its low tenth, bad clips, clarity, all four error rates, pitch movement and length.
  - Level: pitch correlation (+0.002), pitch error (+0.1 cents, −5.4 to +5.6), syllable height (−0.008), syllable contour (−0.02 st), position, tone AUC and tone gap.
* **Against OmniVoice: better on 6 lines, worse on 2.**
  - Better: pitch correlation and error, syllable height and contour, tone AUC, length.
  - Worse: IndicConformer's word errors (−0.015, −0.028 to −0.002) and MeiteiLon STT's character errors (−0.0033, −0.0058 to −0.0008).
  - Level: naturalness and its low tenth, clarity, the other two error rates, position, tone gap and pitch movement.
  - Also level: bad clips. One clip of the 300 is under 3.0 (MNI_F_CONV_02413, at 2.94).
* **Against the previous version** (paired, on the same 300 sentences):
  - Sure gains: pitch error 14.0 cents better (8.6 to 19.1) and syllable contour 0.20 st better.
  - Sure losses: pitch movement further from the recordings (−0.25 per voice) and clarity −0.017.
  - The other lines are within noise. The error rates read slightly higher (CER STT +0.0006, WER +0.0044), but this is not sure.
* **By voice.**
  - Pitch error (v1 / previous / newest): female 199.6 / 211.6 / 204.1, male 273.4 / 289.3 / 268.8. The male voice now beats v1's pitch error by 4.6 cents. The female is 4.5 cents behind, though on 21 dev sentences it was 2.1 ahead.
  - Position error: female 0.380 (v1 0.328, previous 0.255), male 0.370 (v1 0.470, previous 0.732). Pooled over both voices, opposite biases cancel: 0.307 against v1's 0.207 and OmniVoice's 0.378.
* **The pitch movement narrowed in both voices.** The gap to the recordings, per voice:
  - female 0.30 (previous 0.05, v1 0.28): this comes from the narrower source (section 47);
  - male 0.47 (previous 0.22, v1 0.61): the slips it no longer makes had been widening the measured movement (section 48).

**By the release check, the newest version passes 12 of 17 lines against each; the previous version passed 11 against each.** The check counts a line as passing when the new voice is ahead on it, and it must be surely worse on none.

* Against v1, the five lines that fail are all slightly behind, none surely: syllable height, syllable contour, position, tone AUC and tone gap.
* Against OmniVoice, they are the four error rates (two surely worse) and bad clips (the one clip under 3.0).
* Against OmniVoice, clarity and pitch movement went from sure gains to gains that are not sure. They still pass.


## 52. Where the remaining gaps come from

**The recognizer gap against OmniVoice, by voice** (the 300 test sentences of section 51; analysis only, nothing chosen
on them). Character errors:

| | female (8366 characters) | male (9346 characters) |
|---|---|---|
| IndicConformer: v1 / OmniVoice / newest | 284 / 182 / 208 | 384 / 205 / 229 |
| MeiteiLon STT: v1 / OmniVoice / newest | 302 / 200 / 229 | 381 / 220 / 249 |
| errors above both v1 and OmniVoice in the same sentence (IndicConformer / STT) | 14 / 11 | 15 / 8 |

* Both voices are behind OmniVoice by about the same amount (24 to 29 characters per recognizer each).
* About half of the excess is made in the rebuild itself, the rest is v1's way of saying a word (section 38). Examples
  made in the rebuild: ꯅꯨꯄꯤ ꯑꯃ ꯑꯣꯏꯅ is heard with ꯑꯃ twice by both recognizers, and in ꯚꯒꯚꯗ꯭ꯔ the ꯚ becomes ꯕ.
* One sentence, a run of Greek names (MNI_M_WIKI_01092), carries 21 of the 108 extra characters.

**On the 47 dev sentences the two are level** (IndicConformer 50 against 50 character errors, STT 62 against 62). A 10 %
difference is 5 errors there, so the dev subset is too small to choose a recognizer setting.

**Looser spots with pitch guidance** (`--fix_spots -1.25 --pitch_guidance 1`, 47 dev sentences, against the same
settings without them): MeiteiLon STT's word errors 0.111 against 0.124 (ahead, not sure), IndicConformer's 0.114 against
0.111 (behind, not sure). The melody holds (pitch error 221.8 against 222.4 cents, syllable contour 2.65 against 2.69 st):
the guidance keeps what section 40's looser spots lost. Not used, because the two recognizers disagree.

**A pronunciation judge outside the scorecard does not work.** OmniVoice's likelihood of a take given its text (trial 4,
codes hidden a quarter at a time, with and without the text and prompt, as in section 38) was asked which of two takes of
each dev sentence is said better. In the 22 sentences where the two takes' recognizer errors differ, the take it ranked
higher had fewer errors only 7 to 10 times out of 22, whichever score was used (codebook 0 or all codebooks, with the text
or the text's effect). Picking by it gives 112 to 117 character errors against 110.5 for either take. Not used.

**The take that follows its own source more closely.** The rebuild's pitch is 86 cents (RMS) from its own source's, against
222 cents from the recording's (scorecard pitch match against the source clip, `src_fidelity.py`, no recording used). Of the two takes above, the one closer to its source is also closer to the recording in 30 of the 47 sentences.
Picking it gives pitch error 217.9 cents against 222.4 and 221.8, with the other lines within noise. The fair test is two
takes made with the same settings (next section).

**The position line pools both voices.** v1's 0.207 is helped by its female and male biases cancelling before a full stop:
the curvature of the last syllable is +2.34 st (female) and -1.93 st (male) against the recordings, +0.42 pooled. The
newest version's do not cancel (+2.18 and +0.63, so +1.51 pooled). Per voice it is close to v1 (female 0.380 against
0.328, male 0.370 against 0.470). Every version, the melody source included, gives the female voice's last syllable before
a full stop about 2 st more curvature than the speaker gives it. That comes from v1's melody.

**One 4-thread process instead of four 1-thread workers** rebuilds each sentence 3.5 times faster, but the total is the
same (about 75 to 100 s per sentence either way), so the rebuild keeps `--jobs 4`.


## 53. Two takes, the first codebook made anew, and how noisy the position line is

**Two takes with the same settings** (47 dev sentences; the second take differs only in its seed, `rebuild.py --seed 1`).
The seed alone moves the lines about as much as most settings tried so far:

| 47 dev sentences | pitch error | syllable height | syllable contour | CER IndicConformer / STT | WER IndicConformer / STT | UTMOS |
|---|---|---|---|---|---|---|
| first take | 222.4 | 0.642 | 2.69 | 0.0155 / 0.019 | 0.111 / 0.124 | 4.02 |
| second take | 227.5 | 0.614 | 2.67 | 0.0186 / 0.019 | 0.122 / 0.117 | 4.05 |
| the take closer to its own source | 223.0 | 0.625 | 2.68 | 0.0152 / 0.019 | 0.108 / 0.122 | 4.04 |

* The second take's IndicConformer errors are surely higher by the bootstrap; nothing else differs surely.
* Keeping, per sentence, the take whose pitch is closer to its own source (no recording used; 27 from the first take, 20
  from the second) brings the pitch to 77.8 cents from the source, against 86.1 and 92.1, but against the recordings it
  lands between the two takes, and no line beats the first take with any confidence. Not used: it doubles the time.

**The first codebook made anew from the text and the source's pitch** (`rebuild.py --keep 0`, trial 7, six dev
sentences, three female and three male, against the current settings on the same sentences):

| six dev sentences | pitch from its own source | pitch error | syllable height | syllable contour | CER IndicConformer / STT | UTMOS |
|---|---|---|---|---|---|---|
| current (v1's first codebook kept) | 77 | 186 | 0.725 | 2.49 | 0.029 / 0.031 | 4.05 |
| keep 0, pitch guidance 0 | 142 | 230 | 0.358 | 3.16 | 0.028 / 0.026 | 4.11 |
| keep 0, pitch guidance 2 | 120 | 224 | 0.622 | 2.60 | 0.022 / 0.027 | 4.03 |
| keep 0, no pitch | 282 | 321 | 0.289 | 3.38 | 0.031 / 0.026 | 4.08 |

Without v1's first codebook the fill model says the words more as OmniVoice does (fewer errors on both recognizers), and
the pitch input does steer the melody (282 cents from the source without it, 142 with it, 120 with pitch guidance 2), but
far less closely than v1's own codes do. Trial 7 met the pitch input mostly in samples where the first codebook was
visible, so it leans on the codes. Trial 10 practises this case: `train.py --blank_fill 0.5` hides codebook 0 all
through in half of the rebuild samples, and codebooks 1-7 at a share drawn from 0.5 to 1.

**The position line is close to its noise floor on 300 sentences.** It is the mean of 20 absolute gaps (five positions
times four syllable features), and each gap is a difference of means with its own standard error. For a voice with no
bias at all, the expected value is about 0.8 times the mean standard error: about 0.21 on these 300 sentences. v1's
0.207 sits at that floor. Most of the noise is in the curvature of the syllables before a comma and before a full stop:
standard errors 1.5 to 1.9 st and 0.8 st, and the system's curvature there correlates with the recording's at only 0.1,
syllable by syllable. Of the newest version's 0.10 deficit, about 0.07 is in those two curvature cells; the rest is small
but real word-medial biases (the male syllables 0.27 st high, which comes from the melody source).

**The female sentence-end curvature does not repeat on the dev sentences.** On all 75 female dev sentences the source's
last syllable before a full stop is 1.6 ± 1.3 st less curved than the speaker's (v1: +0.5 ± 1.9), against 2.2 st more on
the 300 (section 52). A correction chosen on dev would go the other way, so none is made. (`MelodyCorrector(bend_pos=...)`
adds a bend at named positions; written for this, not used.)
