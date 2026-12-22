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

## Where things stand

40 held-out sentences, every system scored by the same code. OmniVoice is an open multilingual model, scored here as released, without any extra Manipuri training from us. It is the first candidate to build v2 on.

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

**2. Fuzzy clips, as if spoken through a poor microphone.** These come from v1 itself: all 300 real recordings checked are clean, and so is the vocoder. Three causes were found:

- dotted abbreviations such as ꯑꯥꯏ.ꯗꯤ. were read as many tiny sentences (already fixed in this repo's text frontend);
- English loanwords, which the training data hardly covers;
- chance: the same sentence can come out better or worse each time.

## Speech data

Measured on 50 to 60 random clips from each source:

| source | hours | voices | UTMOS | clips below 3 | bandwidth | use in v2 |
|---|---|---|---|---|---|---|
| Rasa | 51 | 2 | 3.73 | 18 % (all emotional speech) | 20 kHz | clean target, styles and emotions |
| IndicTTS Manipuri | 21 | 2 | 4.17 | 0 % | 17 kHz | clean target |
| IndicVoices-R | 24 | 127 | 2.43 | 95 % | 20 kHz | only with a recording-quality label |
| IndicVoices | 406 | many | 2.11 | 90 % | 8 kHz | only with a recording-quality label |

So there are about 72 clean hours from 4 voices. The IndicVoices sets have the many speakers and the real conversation, but training on them as they are would teach the model the "poor microphone" sound. v2 tells the model which recordings are clean and always speaks with the clean label.

## Results so far

- **v1's melody with OmniVoice's sound.** The best voice so far, and it needed no new training. OmniVoice writes speech in 8 layers of codes, and the first layer holds most of the melody. v1 speaks the sentence, its first layer is kept, and OmniVoice fills in the other seven in the real speaker's voice. On 40 test sentences:

  | | v1 | OmniVoice | combined | combined, newest |
  |---|---|---|---|---|
  | naturalness (UTMOS) | 3.41 | 3.91 | 3.92 | 3.87 |
  | melody match with the recording | 0.69 | 0.45 | 0.67 | 0.69 |
  | pitch movement, semitones (closest to 3.58) | 2.97 | 3.43 | 2.99 | 3.42 |
  | character errors | 4.9 % | 3.9 % | 3.4 % | 3.6 % |
  | bad clips | 17 % | 0 % | 0 % | 3 % |
  | clarity (DNSMOS) | 3.26 | 3.41 | 3.24 | 3.25 |
  | likeness to the real speaker's voice | 0.83 | 0.72 | 0.70 | 0.78 |

  The newest version has a corrected melody and a more typical voice prompt. It is surely better than v1 on 7 of the 17 lines and surely worse on none. Against OmniVoice it is better on 5 and worse on 1 (clarity). The other lines are too close to call on 40 sentences, so the goal is not reached yet.

  On 300 sentences the newest version is surely better than v1 on 8 lines: naturalness (3.97 against 3.45), its worst clips, all four error lines (3.0 % character errors against 3.8 %), bad clips (0 % against 7 %) and pitch movement. It is surely worse on 4 tone lines because it overdoes the tones: falling and level syllables differ by 2.58 semitones, against 2.04 in the recordings and 2.00 in v1. The melody correction causes this, and a fix is being tested. It is also less like the real speaker (0.81 against 0.84).
- **A corrected melody plan.** A small network learned from 2,147 recordings v1 never trained on how v1's planned pitch differs from a real speaker's. The plan gets better for both voices on all test sets, and the speech is no longer flat. Only part of the gain in the plan reaches the speech so far, and in the female voice the syllable melody is not better yet.
- **A fault only a listener noticed.** A native speaker heard the new voice change into another voice inside one clip. A new check that recognizes speakers confirms it, and shows the new voice is less like the real speaker (0.69) than v1 is (0.83). Part of this comes from OmniVoice's audio codec, and part from a voice prompt that was not typical of the male speaker. A more typical prompt brings it back to 0.78, and that clip no longer changes voice at the start. It is still behind v1.
- **Sentence length.** OmniVoice decides how long a sentence lasts with a fixed rule, and it is usually too short. A small model built on the Manipuri syllable parser and fitted on 23,401 real clips is closer. Average error on 300 held-out sentences: **8.2 %**, against 9.4 % for v1 and 11.8 % for OmniVoice's rule. It has to know the speaking style; without it the error is 10.5 %.
- **Training trials of OmniVoice on a CPU.** Trial 1 (34 minutes of speech) lowered the loss on unheard clips from 4.16 to 4.01 but made the melody flatter. Trial 2 (4 hours, all emotions) reached 3.99 and brought most of the pitch movement back. It is clearer and more natural than v1, and it learned which way Manipuri pitch moves inside a word, which the original model gets wrong. On the four lines that compare melody with the recording it is still surely behind v1, so there is no GPU run yet. Trial 3 learned five times faster and got worse on both the loss and the speech, but moved the melody inside words the right way again.
- **What a real person scores on melody.** For 46 test sentences a second person's recording was put in the place of a system. It matches the first recording less closely than v1 does (pitch correlation 0.51 against 0.70). The same person reading a sentence twice (23 sentences) matches at 0.74. So v1 is already close to how a speaker repeats their own melody, and OmniVoice (0.38 to 0.45) still has a long way to go.
- **A tone score that works on any system.** It finds the syllables in the audio itself, so v1, v2 and other systems can be compared. Its syllable starts are within 19 ms of the true position (median).
- **Fairer clarity scores.** One recognizer drops the first words of clips that start with silence, which had made other systems look worse than they are in v1's benchmark. Every clip is now trimmed the same way.

Every measurement, with its method, is in [docs/FINDINGS.md](docs/FINDINGS.md).

## Plan

| step | what | status |
|---|---|---|
| 1 | Scorecard and listening test | scorecard works; listening test built, not online yet |
| 2 | Data: survey, cleaning, quality labels | survey done |
| 3 | Choose the base model: OmniVoice, F5-TTS or CosyVoice | OmniVoice: three CPU trials done; combined with v1's melody it is the best voice so far |
| 4 | Main training: all data, tone, emotion, paragraphs | |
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
