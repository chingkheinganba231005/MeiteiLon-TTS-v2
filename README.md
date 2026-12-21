# MeiteiLon TTS v2

Natural, expressive speech for Manipuri written in Meitei Mayek: the successor to [MeiteiLon TTS](https://github.com/chingkheinganba231005/Manipuri-TTS).

v1 is the clearest Manipuri text-to-speech system and the best at following a native speaker's melody, but it does not yet sound fully natural. v2 aims at speech that sounds like a real person in every way people speak, from chatting and storytelling to the news:
- natural rhythm
- conversational and storytelling styles, not only reading
- emotion you can control
- fluent paragraphs
- later, voice cloning

| | |
|---|---|
| Plan | [docs/PLAN.md](docs/PLAN.md) |
| What v1 does well and where it falls short | [docs/V1_REVIEW.md](docs/V1_REVIEW.md) |
| v1's design, in full | [docs/v1/ARCHITECTURE.md](docs/v1/ARCHITECTURE.md), [docs/v1/DETAILS.md](docs/v1/DETAILS.md) |

## What is here

| path | what |
|---|---|
| `meiteilon2/frontend/` | Meitei Mayek text frontend from v1: normalizer, number reading, syllable parser, tokens |
| `meiteilon2/tone/`, `assets/tone_lexicon.json` | the tone lexicon discovered in v1 (4,900 words, LEVEL / FALL) and its report |
| `meiteilon2/eval/` | the scorecard: intelligibility, predicted naturalness, audio quality, melody, speaking rate |
| `benchmark/` | the 40 benchmark sentences and v1's results for every system |
| `listening_test/`, `scripts/listening_test.py` | the blind listening test for native speakers and its scoring |

## Status

Step 1 (scorecard and listening test) is in progress. See [docs/PLAN.md](docs/PLAN.md).

## Tests

```bash
pip install -e .[dev]
pytest
```

## Licence

MIT. Speech data keeps its own licence. Rasa, IndicVoices and IndicVoices-R are CC BY 4.0.
