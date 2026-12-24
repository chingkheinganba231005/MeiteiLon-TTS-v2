"""v1's speaking rate against its two speakers, measured on Rasa clips v1 was not trained on.

    python -m meiteilon2.baselines.v1_rate V1_DIR ITEMS_JSON FEAT_DIR OUT_JSON

For each clip the time v1's duration model gives the text's speech, from the start of its first syllable to the end of its
last (its parts and pauses joined as V1TTS joins them), is set against the same span in the recording, from the syllable
spans the melody features hold (FEAT_DIR/<id>.npz, `span`, forced alignment). Silence before and after the speech is
left out on both sides: it is not speaking rate. The ratio for a speaker and style group is the sum of v1's times over
the sum of the speaker's; `V1TTS.rate` then speaks that group with durations divided by it, so that v1 speaks as fast as
the speaker. ITEMS_JSON is a list of {"id", "text", "speaker", "style", "dur"}: the melody corrector's 2,147 held-out
clips (Rasa's test split without the benchmark clips and texts). The whole-clip ratio is written as well.
"""
from __future__ import annotations

import argparse
import collections
import json

READING = ("BOOK", "NEWS", "WIKI", "CONV")


def group(style: str) -> str:
    """Rasa's read-aloud text styles, and the rest (emotions, names, assistant commands)."""
    return "reading" if style.upper() in READING else "other"


def v1_length(tts, it: dict) -> tuple[float, float]:
    """Seconds v1's duration model gives the item's text: (whole clip, first syllable's start to last syllable's end)."""
    import numpy as np
    from .v1_onnx import split_sentences
    from ..frontend.normalize import normalize_text
    styles = {s.upper() for s in tts.meta["styles"]}
    spk = tts._index(tts.meta["speakers"], it["speaker"])
    sty = tts._index(tts.meta["styles"], it["style"] if it["style"].upper() in styles else "NEWS")
    step = tts.meta["hop_length"] / tts.sample_rate
    sents = split_sentences(normalize_text(it["text"]))
    t, start, end = 0.0, None, None
    for k, (sent, pause) in enumerate(sents):
        ts = tts.tok(sent)
        text, _ = tts.read(ts, spk, sty)
        dur = np.rint(text["durations"].reshape(-1)[:len(ts)]).astype(np.int64)
        edge = np.concatenate([[0], np.cumsum(dur)]) * step + t
        syl = np.flatnonzero(ts.syl_idx >= 0)
        if len(syl):
            start = edge[syl[0]] if start is None else start
            end = edge[syl[-1] + 1]
        t = edge[-1] + (pause if k < len(sents) - 1 else 0.0)
    return t, (end - start if start is not None else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("v1_dir")
    ap.add_argument("items")
    ap.add_argument("feat_dir")
    ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    import os
    import numpy as np
    from .v1_onnx import V1TTS
    tts = V1TTS(a.v1_dir, threads=a.threads)
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0])  # v1 speech, speaker speech, v1 clip, speaker clip, n
    by_style = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for it in json.load(open(a.items, encoding="utf-8")):
        feat = os.path.join(a.feat_dir, it["id"] + ".npz")
        if not os.path.exists(feat):
            continue
        span = np.load(feat)["span"]
        try:
            clip, speech = v1_length(tts, it)
        except ValueError:  # no Meitei Mayek words
            continue
        ref = float(span[-1, 1] - span[0, 0])
        if speech <= 0 or ref <= 0:
            continue
        a_ = acc[(it["speaker"], group(it["style"]))]
        for j, v in enumerate((speech, ref, clip, it["dur"], 1)):
            a_[j] += v
        b_ = by_style[(it["speaker"], it["style"])]
        b_[0] += speech
        b_[1] += ref
        b_[2] += 1
    keys = sorted(acc)
    out = {"measured_on": a.items.split("/")[-1], "groups": {"reading": list(READING), "other": "every other style"},
           "ratio": {f"{s} {g}": round(acc[(s, g)][0] / acc[(s, g)][1], 4) for s, g in keys},
           "whole_clip_ratio": {f"{s} {g}": round(acc[(s, g)][2] / acc[(s, g)][3], 4) for s, g in keys},
           "clips": {f"{s} {g}": acc[(s, g)][4] for s, g in keys},
           "by_style": {f"{s} {st}": [round(v / r, 3), n] for (s, st), (v, r, n) in sorted(by_style.items())}}
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("speech", json.dumps(out["ratio"]), "\nwhole clip", json.dumps(out["whole_clip_ratio"]), json.dumps(out["clips"]))


if __name__ == "__main__":
    main()
