# Findings, step 1 onwards

A running log of what was measured, on what, and what it changed. Everything here ran on a CPU
with real data. Newest sections at the bottom.

## 1. The scorecard, checked against v1's own numbers

The 40 listening-test sentences (`benchmark/rasa40.json`, Rasa test recordings, 20 female and 20
male), as the listening-test clips (`scripts/site_clips.py`):

| system | CER | WER | CER (STT) | WER (STT) | UTMOS | DNSMOS | pitch corr | pitch RMSE | time / rec. |
|---|---|---|---|---|---|---|---|---|---|
| recordings | 0.050 | 0.247 | 0.046 | 0.228 | 3.79 | 3.24 | | | 1.00 |
| v1 | 0.051 | 0.235 | 0.050 | 0.252 | 3.41 | 3.26 | 0.685 | 245 | 1.01 |
| OmniVoice | 0.060 | 0.213 | 0.032 | 0.180 | 3.91 | 3.41 | 0.448 | 335 | 0.87 |
| Parler | 0.181 | 0.439 | 0.176 | 0.398 | 2.87 | 3.21 | 0.311 | 343 | 1.13 |
| FastPitch | 0.071 | 0.261 | 0.077 | 0.281 | 2.36 | 3.08 | 0.358 | 327 | 1.09 |

The recordings match v1's published scores (CER 0.049, WER 0.240, UTMOS 3.81, DNSMOS 3.25).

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

On the same 12 sentences, with v1's plan recorded:

* The decoder follows the planned pitch: correlation 0.87 between the planned and the produced
  pitch. The rendering is not the main problem.
* The tone choice is. For syllables the tone lexicon knows, v1 picks the lexicon's class for only
  64.5 % (155 syllables); chance is about 50 %. The tone head guesses tone from text, and it
  overfit early in v1's training.

Next: v1 with its own tones against v1 with the lexicon's tones (a copy of the prosody graph that
takes tones as input), same seed, on the 40 sentences, both scored against the real speaker.

## 5. Fuzzy audio (in progress)

Most v1 clips sound clean, but some sound as if recorded through a poor microphone.

* It is a tail, not the average: 7 of 40 v1 clips score UTMOS below 3.0 (recordings 3, OmniVoice
  0), and the worst sit up to 1.3 below their own recording.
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
