# MeiteiLon TTS v2

Natural, expressive speech for Manipuri written in Meitei Mayek: the successor to [MeiteiLon TTS](https://github.com/chingkheinganba231005/Manipuri-TTS) (v1).

> **Work in progress.** There is no v2 voice to download yet. This repo has the tools, test sets, measurements and training code that v2 is being built with. The working model today is v1.

## The goal

Manipuri speech that sounds like a real person in every way people speak: chatting, telling a story, explaining, giving instructions, reading the news.

- natural rhythm and correct tone
- conversational and storytelling styles, not only reading
- emotion you can control: happy, sad, angry, surprised and more
- fluent paragraphs
- later, voice cloning

**The rule: better than v1 AND Omnivoice at everything.** A v2 that sounds more natural but is harder to understand is not finished. v2 is released only when it beats v1 and Omnivoice on every line of the scorecard, on all five test sets, and native listeners rate it higher. One command checks this (see [Check a system against v1](#check-a-system-against-v1)).

## How close we are

v2 is not finished yet. None of the conditions below is met yet, but the first two are close on the one test set checked so far.

| the goal needs | where it stands |
|---|---|
| better than v1 on all 17 scorecard lines | **10 of 17** on the 300 test sentences |
| better than OmniVoice on all 17 lines | **9 of 17** on the same sentences (8 better, and neither has bad clips, which counts as a pass) |
| both of the above on all five test sets | 1 of 5 checked so far (the 300 Rasa sentences) |
| native listeners rate it higher | a native speaker found the new voice "very good" and the one fault they heard is fixed; the blind listening test is built but not online yet |
| the phone version is no slower than v1 | not started |

### The 300 test sentences, line by line

This is the last full check of v2, made before the changes listed under [Since that check](#since-that-check). "Better" and "worse" are sure (95 % interval). "Level" means too close to call, and a level line does not pass.

| line | recordings | v1 | OmniVoice | v2 so far | v2 against v1 | v2 against OmniVoice |
|---|---|---|---|---|---|---|
| naturalness (UTMOS, 1–5) ↑ | 3.96 | 3.45 | 4.02 | 4.03 | better | level |
| naturalness of the worst tenth ↑ | 3.62 | 3.05 | 3.77 | 3.73 | better | level |
| bad clips (UTMOS below 3) ↓ | 0 % | 7 % | 0 % | 0 % | better | pass (both 0) |
| audio quality (DNSMOS, 1–5) ↑ | 3.35 | 3.30 | 3.31 | 3.33 | better | better |
| character errors, IndicConformer ↓ | 3.3 % | 3.8 % | 2.2 % | 2.3 % | better | level |
| word errors, IndicConformer ↓ | 17.6 % | 18.3 % | 12.8 % | 13.9 % | better | level |
| character errors, MeiteiLon STT ↓ | 3.5 % | 3.9 % | 2.4 % | 2.6 % | better | **worse** |
| word errors, MeiteiLon STT ↓ | 18.1 % | 18.8 % | 14.4 % | 15.0 % | better | level |
| melody match with the recording ↑ | | 0.694 | 0.533 | 0.690 | level | better |
| pitch error, cents ↓ | | 237 | 320 | 250 | **worse** | better |
| syllable height match ↑ | | 0.587 | 0.386 | 0.561 | **worse** | better |
| syllable shape error, semitones ↓ | | 2.83 | 3.68 | 3.05 | **worse** | better |
| melody by place in the word and phrase, error ↓ | | 0.21 | 0.38 | 0.43 | level | level |
| tone separation (AUC), closest to the recordings | 0.725 | 0.743 | 0.680 | 0.727 | level | better |
| tone gap, semitones, closest to the recordings | 2.04 | 2.00 | 1.77 | 1.99 | level | level |
| pitch movement, semitones, closest to the recordings | 3.41 | 2.97 | 3.58 | 3.33 | better | better |
| speaking time against the recording, closest to 1 | 1.00 | 0.98 | 0.86 | 1.00 | better | better |

For the "closest" lines, each voice is compared with its own speaker.

What this says:

- **Against v1**, v2 is clearer and more natural, and it has no bad clips. It keeps a little less of the melody. When OmniVoice rebuilds v1's speech, a few frames slip an octave, mostly in the male voice, and the male voice ends its phrases on a rise.
- **Against OmniVoice**, v2 has much better melody and tone and the same naturalness. MeiteiLon STT makes slightly more character errors on it. These errors come from v1's pronunciation, which v2 keeps.

### Since that check

These changes were chosen on 151 separate dev sentences, never on the test sentences. A check of this newest version on the 300 test sentences is running, and this page will be updated with its result.

- **A better fill model** (CPU trial 7), which is given the pitch. On the dev sentences its melody match reaches v1's and its syllable height match goes above v1's, though neither is sure on 47 sentences.
- **A narrower female melody.** On 21 female dev sentences the female voice now beats v1 on every melody line:
  - pitch error 183.9 against 186.0 cents;
  - melody match 0.773 against 0.764;
  - syllable height 0.654 against 0.603;
  - syllable shape 1.97 against 2.20 semitones.
- **The male octave slips repaired.** They are found without the recording and made again. Male pitch error drops by 7.6 cents (sure).
- **A fall at the male voice's phrase ends**, as the real speaker makes. Male pitch error drops from 264.1 to 253.5 cents, just below v1's 254.8 (not yet sure on 26 sentences).
- **No downward bend inside the first and middle syllables of male words.** The first syllable's shape now matches v1's.

On 47 dev sentences, before the last two changes:

| 47 dev sentences | v1 | OmniVoice | v2 now |
|---|---|---|---|
| character errors (MeiteiLon STT) ↓ | 2.4 % | **1.9 %** | **1.9 %** |
| word errors (MeiteiLon STT) ↓ | 14.1 % | **11.7 %** | 12.5 % |
| naturalness (UTMOS) ↑ | 3.36 | 3.96 | **4.03** |
| naturalness of the worst tenth ↑ | 2.94 | 3.73 | **3.84** |
| audio quality (DNSMOS) ↑ | 3.29 | **3.31** | **3.31** |
| melody match ↑ | 0.714 | 0.553 | **0.718** |
| pitch error, cents ↓ | **224** | 311 | 228 |
| syllable height match ↑ | 0.610 | 0.411 | **0.635** |
| syllable shape error, semitones ↓ | 2.68 | 3.44 | **2.65** |

### What is left

1. The 300-sentence check of the newest version (running now).
2. The other four test sets: the 40 listening-test sentences, FLORES, conversation and paragraphs.
3. The listening test with native speakers.
4. A phone version that is at least as fast as v1.

## How the v2 voice is made

v2 joins v1's melody to OmniVoice's sound. No model is trained from scratch.

```
Meitei Mayek text
  → v1 speaks it, with a corrected melody plan                      (tone and melody)
  → OmniVoice's audio codec turns that speech into 8 layers of codes
  → the first layer, which holds most of the melody, is kept
  → OmniVoice, fine-tuned on Rasa, fills in the other 7 layers      (natural sound, the real speaker's voice)
  → speech
```

Two repairs run inside the rebuild:

- OmniVoice finds the words that v1 says wrongly and makes them again.
- In the male voice, rare octave slips are found and made again.

## Important things done so far

- **A scorecard and a release check.** The scorecard has 17 lines:
  - character and word errors from two speech recognizers (IndicConformer and MeiteiLon STT);
  - predicted naturalness (UTMOS) and audio quality (DNSMOS);
  - melody, tone and timing against the real recording.

  One command compares two systems sentence by sentence and says better, worse or not sure for every line.
- **A tone score that works on any system.** It finds the syllables in the audio itself, so v1, v2 and other systems are measured the same way. Its syllable starts are within 19 ms of the true position (median).
- **Test sets kept apart.** Five test sets are kept out of training. Settings are chosen on 151 other Rasa sentences, so the test sentences are used only for checking.
- **The data survey.** It found about 72 clean hours from 4 voices. The larger IndicVoices sets are mostly noisy.
- **The combined voice** described above. So far it has needed no paid training.
- **A corrected melody plan for v1.** A small network learned how v1's planned pitch differs from a real speaker's. It learned this from 2,147 recordings that v1 never trained on. The plan is better for both voices on all test sets, and the speech is no longer flat.
- **Nine training trials of OmniVoice on a CPU.** Trial 7 is the one in use. Trials 8 and 9 trained longer, on the same speech and on 4 hours of new speech, and gained nothing sure. So there is no case yet for a paid GPU run on all the data.
- **Fuzzy clips.** The causes were found, and none of v2's 300 test clips is poor (see [What v2 must fix](#what-v2-must-fix)).
- **Faults a native listener heard, fixed.**
  - A voice that changed into another inside one clip, fixed with a more typical voice prompt.
  - ꯄꯤꯖꯖꯥ (pizza), which was read as written and is now read as ꯄꯤꯖꯥ.

  The new voice is still a little less like the real speaker than v1 (0.822 against 0.843 on the 300; OmniVoice 0.812). Most of this is lost in OmniVoice's audio codec. Likeness is not a scorecard line.
- **Sentence length.** A small model is built on the Manipuri syllable parser and fitted on 23,401 real clips. Its average error on 300 held-out sentences is 8.2 %, against 9.4 % for v1 and 11.8 % for OmniVoice's rule.
- **What a real person scores on melody.**
  - A second speaker reading the same sentence matches the recording at 0.51.
  - The same speaker reading it twice matches at 0.74.
  - v1 is at 0.70, so it is already close to how a speaker repeats their own melody.
- **A check that each clip says its text.** It found 3 of 2,291 training clips whose text was wrong, and it drops such clips in the data preparation.
- **Fairer clarity scores.** One recognizer drops the first words of clips that start with silence, so every clip is now trimmed the same way.

Every measurement, with its method, is in [docs/FINDINGS.md](docs/FINDINGS.md).

## Starting point

These scores were taken before any v2 work, on 40 held-out sentences, with every system scored by the same code. OmniVoice is an open multilingual model, scored here as released, without any extra Manipuri training from us.

| | recordings | v1 | OmniVoice | Indic-TTS FastPitch | Indic Parler-TTS |
|---|---|---|---|---|---|
| Character errors ↓ (IndicConformer) | 4.7 % | 4.9 % | **3.9 %** | 7.3 % | 18.4 % |
| Character errors ↓ (MeiteiLon STT) | 4.5 % | 4.9 % | **3.1 %** | 7.5 % | 18.0 % |
| Word errors ↓ (IndicConformer) | 23.3 % | 22.8 % | **18.9 %** | 26.4 % | 43.6 % |
| Word errors ↓ (MeiteiLon STT) | 23.3 % | 24.2 % | **16.5 %** | 27.8 % | 41.2 % |
| Predicted naturalness ↑ (UTMOS, 1–5) | 3.79 | 3.41 | **3.91** | 2.36 | 2.87 |
| Poor clips ↓ (UTMOS below 3) | 7 % | 17 % | **0 %** | 95 % | 57 % |
| Audio quality ↑ (DNSMOS, 1–5) | 3.24 | 3.26 | **3.41** | 3.08 | 3.21 |
| Melody match with the real speaker ↑ | | **0.69** | 0.45 | 0.36 | 0.31 |
| Syllable height match with the real speaker ↑ | | **0.56** | 0.35 | 0.25 | 0.18 |
| Pitch movement, semitones (closest to 3.58) | 3.58 | 2.97 | **3.43** | 2.11 | 2.63 |
| Speaking time against the recording (closest to 1) | 1.00 | **1.01** | 0.87 | 1.09 | 1.13 |

Recognizers make mistakes too, so the recordings' own error is not zero. UTMOS and DNSMOS are predictions by a model, not votes by listeners; the listening test with native speakers is still to come.

What this says:

- **v1** has the best tone and melody, but its melody is flatter than a real person's and about one clip in six sounds poor.
- **OmniVoice** is clearer and more natural, but it speaks too fast and does not follow the Manipuri melody well.
- **v2 has to do both.** OmniVoice does not pass the release rule: it is better than v1 on 7 of 17 lines, worse on 5 and too close to call on 5.

## What v2 must fix

**1. Tone that sounds off.** v1 raises and lowers the right syllables about as much as the real speaker does. What is wrong is the shape:

- the last syllable of a word is almost flat, where a real speaker's rises and falls;
- the voice drops before a comma, where a real speaker keeps it up;
- all pitch movement is smaller than in real speech.

Correcting the tone labels or adding randomness does not help. The flat melody was learned in training, so it needs a better model and not a new setting.

**Now:** a small network corrects v1's melody plan. On the 300 test sentences v2's pitch movement is 3.33 semitones, against 2.97 for v1 and 3.41 in the recordings, and its tone separation is as close to the recordings as v1's. Its pitch error and syllable shape are still a little behind v1's.

**2. Fuzzy clips, as if spoken through a poor microphone.** These come from v1 itself: all 300 real recordings checked are clean, and so is the vocoder. Three causes were found:

- dotted abbreviations such as ꯑꯥꯏ.ꯗꯤ. were read as many tiny sentences (already fixed in this repo's text frontend);
- English loanwords, which the training data hardly covers;
- chance: the same sentence can come out better or worse each time.

**Now:** none of v2's 300 test clips is below 3.0 on predicted naturalness (v1: 7 %), and its worst tenth scores 3.73 against v1's 3.05 (recordings 3.62). The listening test has to confirm this.

## Speech data

Measured on 50 to 60 random clips from each source:

| source | hours | voices | UTMOS | clips below 3 | bandwidth | use in v2 |
|---|---|---|---|---|---|---|
| Rasa | 51 | 2 | 3.73 | 18 % (all emotional speech) | 20 kHz | clean target, styles and emotions |
| IndicTTS Manipuri | 21 | 2 | 4.17 | 0 % | 17 kHz | clean target |
| IndicVoices-R | 24 | 127 | 2.43 | 95 % | 20 kHz | only with a recording-quality label |
| IndicVoices | 406 | many | 2.11 | 90 % | 8 kHz | only with a recording-quality label |

So there are about 72 clean hours from 4 voices. The IndicVoices sets have the many speakers and the real conversation, but training on them as they are would teach the model the "poor microphone" sound. v2 tells the model which recordings are clean and always speaks with the clean label.

## Plan

| step | what | status |
|---|---|---|
| 1 | Scorecard and listening test | scorecard done; listening test built, not online yet |
| 2 | Data: survey, cleaning, quality labels | survey done; clips that do not say their text are dropped |
| 3 | Base model: OmniVoice, F5-TTS or CosyVoice | building on OmniVoice: nine CPU trials, and the combined voice is the best so far |
| 4 | Main training: all data, tone, emotion, paragraphs | waits until a CPU trial shows that more training helps |
| 5 | Phone version that runs offline | |
| 6 | Voice cloning, with consent and a watermark | |

**CPU first.** A paid GPU run starts only after the whole pipeline has run on a CPU with real data, and the small run has shown that more training gives a better result. Details are in [docs/PLAN.md](docs/PLAN.md).

## Use it

### Install

```bash
git clone https://github.com/chingkheinganba231005/MeiteiLon-TTS-v2
cd MeiteiLon-TTS-v2
pip install -e .[dev,eval]
pytest
```

### Make v1 speak the test sentences

```bash
python -m meiteilon2.baselines.v1_onnx --items benchmark/rasa40.json --out bench/v1
```

### Score a system

Put one `<id>.wav` per sentence in a folder. The ids are in the test set's file.

```bash
python scripts/site_clips.py        # the recordings and the four systems above, into bench/site/
python -m meiteilon2.eval.scorecard score --items benchmark/rasa40.json \
    --ref_dir bench/site/recordings --out bench/scores.json \
    recordings=bench/site/recordings v1=bench/site/meiteilon mine=path/to/wavs
python -m meiteilon2.eval.scorecard table bench/scores.json
```

### Check a system against v1

```bash
python -m meiteilon2.eval.scorecard gate bench/scores.json v1 mine --items benchmark/rasa40.json
```

It compares the two sentence by sentence and prints better, worse or not sure for every line, then whether the system passes.

### Fine-tune OmniVoice

This needs its own environment, with torch 2.11, torchaudio and `pip install omnivoice`. The steps are:

1. `python -m meiteilon2.omni.prepare_rasa` prepares the clips and leaves out every test sentence.
2. `python -m omnivoice.scripts.extract_audio_tokens` turns the audio into tokens. On a CPU, set `OMP_NUM_THREADS=1`.
3. `python -m meiteilon2.omni.train` trains. [configs/omni/train_cpu_trial.json](configs/omni/train_cpu_trial.json) is the CPU trial's configuration.
4. `python -m meiteilon2.omni.dev_loss` compares the loss of several checkpoints on held-out clips. With `--labels given plain wrong_style wrong_voice` it also shows whether the model uses its style and voice labels.
5. `python -m meiteilon2.omni.generate` speaks a test set, ready for the scorecard. `--length_model assets/length_model.json` uses the Manipuri sentence lengths.

6. `python -m meiteilon2.omni.rebuild` gives v1's speech OmniVoice's sound (`--keep 1`), from a folder of v1's clips.

Each command lists its options with `--help`.

## Test sets

These sentences are kept out of v2's training data.

| file | sentences | what |
|---|---|---|
| `benchmark/rasa40.json` | 40 | the listening test's sentences, with real recordings |
| `benchmark/rasa300.json` | 300 | more Rasa test sentences, with real recordings (`scripts/fetch_rasa_test.py`) |
| `benchmark/flores60.json` | 60 | FLORES+, written by human translators |
| `benchmark/conv40.json` | 40 | everyday conversation (IN22) |
| `benchmark/para12.json` | 12 | paragraphs from FLORES+ |

## What is here

| path | what |
|---|---|
| `meiteilon2/frontend/` | Meitei Mayek text: normalizer, number reading, syllable parser, tokens |
| `meiteilon2/tone/`, `assets/tone_lexicon.json` | the tone lexicon discovered in v1: 4,900 words, level or falling |
| `meiteilon2/tone/melody.py`, `assets/melody.pt` | the melody correction for v1's pitch plan |
| `meiteilon2/eval/` | the scorecard, the tone score and the release check |
| `meiteilon2/data/`, `benchmark/survey/` | the data survey and its result for every clip |
| `meiteilon2/omni/`, `configs/omni/` | OmniVoice: data preparation, training, speaking, sentence lengths, rebuilding v1's speech |
| `meiteilon2/baselines/` | v1 from its released ONNX files |
| `meiteilon2/beng/` | Bengali script to Meitei Mayek, for the IndicTTS transcripts |
| `benchmark/` | test sets and scores |
| `listening_test/` | the blind listening test for native speakers |

## Documents

| | |
|---|---|
| [docs/PLAN.md](docs/PLAN.md) | the plan, the release rule and the rule for GPU runs |
| [docs/FINDINGS.md](docs/FINDINGS.md) | everything measured so far |
| [docs/V1_REVIEW.md](docs/V1_REVIEW.md) | v1, part by part: what works and what limits it |
| [docs/v1/ARCHITECTURE.md](docs/v1/ARCHITECTURE.md), [docs/v1/DETAILS.md](docs/v1/DETAILS.md) | v1's full design |
| [listening_test/README.md](listening_test/README.md) | how the listening test works |

## Licence

The code is MIT; `meiteilon2/beng/` comes from the MeiteiLon LLM project (Apache-2.0). Speech data keeps its own licence: Rasa, IndicVoices and IndicVoices-R are CC BY 4.0.

OmniVoice's code is Apache-2.0, but its model is CC BY-NC 4.0. If v2 is built on it, the v2 model will be for non-commercial use only.
