# MeiteiLon TTS v2: the plan

**Goal:** Manipuri speech that sounds like a real person in every way people speak: chatting, telling a
story, explaining, giving instructions, reading the news, and with feeling (happy, sad, angry, surprised...).
First natural sound, emotion and fluency; then voice cloning.

The data has all of these. IndicVoices Manipuri is mostly unscripted (one shard: 48 % free talk on a
topic, 38 % conversation, 14 % reading), and Rasa adds conversation, commands and six emotions.

**The rule for v2: better than v1 and Omnivoice at everything.** A v2 that sounds more natural or has better
tone but is harder to understand is not done. v2 ships only when, against v1 and Omnivoice on the same
sentences, on every test set (rasa40, rasa300, flores60, conv40, para12):
- every line of the scorecard is better than v1's and Omnivoice's: CER and WER from both recognizers,
  naturalness (mean, low tail and share of bad clips), audio quality, melody against the real
  speaker, tone, pitch movement, melody by position, speaking rate;
- no line is worse by the paired test (`python -m meiteilon2.eval.scorecard gate`); a tie is
  accepted only where both are already at the best value, such as no bad clips;
- native listeners rate it higher in the listening test;
- the phone version is no slower than v1 for the same text.

Where the target is the real speaker rather than "more" (tone gap, pitch movement, speaking rate,
melody by position), better means closer to the real recordings. Until all of this holds, the work goes on.

**Two problems heard in v1 that v2 must fix:**
- **Tone.** v1 is understandable, but the melody of some syllables sounds off.
- **Fuzzy clips.** Most v1 clips sound clean, but some sound as if recorded through a poor microphone.

Both are measured on the scorecard (tone and melody measures; the low tail of per-clip naturalness),
and what is known so far is in [FINDINGS.md](FINDINGS.md).

**Starting point:** MeiteiLon TTS v1 is as clear as real recordings and the best at following a speaker's melody. It is not the most natural-sounding (UTMOS 3.36 against 3.81 for real recordings), and with fairer scoring OmniVoice is clearer (FINDINGS 1 and 2). Why, part by part, is in [V1_REVIEW.md](V1_REVIEW.md).

**Constraints:**
- No new recordings.
- Training on Google Colab or RunPod only, never paid without approval.
- Any open model or data may be used; non-commercial licences are fine, but then the result is non-commercial too.
- No Llama.
- No YouTube.

## The rule for GPU runs

All work that can run on a CPU runs on a CPU first. A GPU run is proposed only when all three hold:

1. **The whole pipeline has run end to end on CPU** on a small slice of real data, with the same code the GPU run will use: data preparation → training → synthesis → scorecard.
2. **The small run shows that more compute will pay off.** On held-out sentences the scorecard gets better as training goes on, *and* a scaling check (two data sizes, or two training lengths) shows the larger setting is better and still improving. If the small run is flat, or the larger setting is no better, the problem is fixed on CPU first. A bigger run would not fix it.
3. **The run is written down before it starts:**
   - GPU type and hours
   - cost
   - what is saved
   - when to stop
   - which scorecard numbers would count as success

No one can guarantee a result in advance. These checks are the evidence that a full run is worth its cost.

## Steps

| # | step | where | status |
|---|---|---|---|
| 1 | **Scorecard and listening test.** One automatic scorecard for every system and a blind listening test with native speakers, so v2 has a real target. | CPU | scorecard works; listening test not online yet |
| 2 | **Data.** Rasa (51 h, 2 speakers), IndicTTS Manipuri (about 21 h, 2 speakers), IndicVoices-R Manipuri (24 h, 127 speakers), filtered IndicVoices Manipuri (406 h of mixed quality), and emotional speech in other languages. New cleaning for non-studio audio: loudness, quality filter, transcript check with MeiteiLon STT, pauses by voice activity. The survey (FINDINGS 6) shows only Rasa and IndicTTS are studio quality (about 72 h, 4 voices); the IndicVoices sets are used with a recording-quality label, never as clean targets. | CPU | survey done |
| 3 | **Bake-off.** Three pretrained bases (OmniVoice, F5-TTS, CosyVoice), each run zero-shot and with a short fine-tune. CPU pilot first (a tiny fine-tune on a few minutes of speech that must lower the loss and the CER), then 10–20 GPU-hours to pick one. | CPU, then GPU | three OmniVoice CPU trials done (FINDINGS 8, 9 and 11): loss better, melody not yet. v1's melody with OmniVoice's sound (FINDINGS 13) is the best voice so far |
| 4 | **Main training** on the chosen base: all data, tone lexicon as a soft hint, MeiteiLon-2B text understanding, emotion with intensity, paragraph reading, vocoder adaptation. | GPU | |
| 5 | **Phone version**: distil to fewer steps and a smaller vocoder, export to ONNX, check against the full model. | CPU / GPU | |
| 6 | **Voice cloning**, with consent and a watermark. | GPU | |

## Step 1 in detail

**Scorecard** (`meiteilon2/eval`): every system is scored by the same code on the same sentences.
- **Intelligibility:** CER and WER from two independent recognizers: AI4Bharat IndicConformer (as in v1) and MeiteiLon STT (fine-tuned on IndicVoices, never on Rasa).
- **Predicted naturalness:** UTMOS; **audio quality:** DNSMOS.
- **Melody:** pitch correlation and RMSE against the real speaker.
- **Tone:** syllables found by forced alignment with MeiteiLon STT, so it works on any system; whether syllables the tone lexicon calls FALL sound higher than its LEVEL ones, and syllable-by-syllable agreement with the real speaker.
- **Speaking rate:** speaking time against the recording.
- **Test sets:**
  - the 40 v1 benchmark sentences, so v2 compares directly with v1
  - 300 more Rasa test sentences (`rasa300`, real recordings)
  - text that is not from Rasa at all (FLORES Meitei Mayek, written by human translators)
  - paragraphs

**Listening test** (`listening_test/`): built in v1 but never run.
- Native listeners rate naturalness and pronunciation (tone included), 1–5.
- Systems: recordings, v1, OmniVoice, Indic Parler-TTS and Indic-TTS FastPitch.
- Each listener rates 20 sentences in about 10 minutes, with an attention check.
- Scored with confidence intervals and paired tests.
- The v2 candidates are added to the same test later, so all results sit on one scale.

**Done when:**
- the scorecard reproduces v1's published numbers on CPU (done, FINDINGS 1);
- the test is online and collecting answers.
