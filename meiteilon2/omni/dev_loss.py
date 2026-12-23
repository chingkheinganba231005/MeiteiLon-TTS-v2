"""Held-out loss of an OmniVoice model with fixed masks, so two models can be compared fairly.

OmniVoice's own evaluation draws new random masks every time. Here every dev clip is scored at
mask ratios 0.3, 0.6 and 0.9 with a mask seeded by the clip and the ratio, with its text,
language and instruct, and without a voice prompt; the loss is the trainer's (codebook-weighted
cross-entropy on the masked tokens).

  python -m meiteilon2.omni.dev_loss MODEL [MODEL2 ...] DATA/tok_dev/data.lst
  python -m meiteilon2.omni.dev_loss MODEL [MODEL2 ...] DATA/tok_dev/data.lst --labels given plain wrong_style wrong_voice --out loss.json

--labels scores the same clips and masks again with the style removed ("female"), with another
style ("female, angry" for a conversation) or with the other voice: a model that uses its label
must get worse with the wrong one.

--fill scores the rebuild task instead (omni/rebuild.py, train.py --fill_ratio): the first codebook
all visible, and the mask ratio applied to the other seven only.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import zlib


def dev_samples(manifest: str):
    from omnivoice.data.dataset import WebDatasetReader, webdataset_manifest_reader
    return list(WebDatasetReader(webdataset_manifest_reader(manifest), evaluation=True))


# A style that is spoken very differently, for --labels wrong_style.
FAR_STYLE = {"conversation": "news", "reading": "surprised", "command": "sad", "story": "angry",
             "names": "happy", "news": "conversation", "happy": "sad", "sad": "happy", "angry": "sad",
             "afraid": "news", "disgusted": "news", "surprised": "reading"}
LABELS = ("given", "plain", "wrong_style", "wrong_voice")


def relabel(instruct: str, how: str) -> str:
    who, _, style = instruct.partition(", ")
    if how == "plain":
        return who
    if how == "wrong_style":
        return f"{who}, {FAR_STYLE[style]}" if style else who
    if how == "wrong_voice":
        other = "male" if who == "female" else "female"
        return f"{other}, {style}" if style else other
    return instruct


def model_loss(model_dir: str, samples, ratios=(0.3, 0.6, 0.9), threads: int = 4, labels=("given",)) -> dict:
    """{label choice: {clip id: {mask ratio: loss}}}"""
    import torch
    from omnivoice.data.collator import PaddingDataCollator
    from omnivoice.data.processor import OmniVoiceSampleProcessor
    from omnivoice.models.omnivoice import OmniVoice
    from transformers import AutoTokenizer
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = OmniVoice.from_pretrained(model_dir, attn_implementation="sdpa", dtype=torch.float32, train=True)
    model.eval()
    out = {how: {} for how in labels}
    for r in ratios:
        proc = OmniVoiceSampleProcessor(tok, model.config.num_audio_codebook, model.config.audio_mask_id,
                                        prompt_ratio_range=(0.0, 0.0), mask_ratio_range=(r, r),
                                        drop_cond_ratio=0.0, language_ratio=1.0, use_pinyin_ratio=0.0,
                                        instruct_ratio=1.0, only_instruct_ratio=0.0)
        coll = PaddingDataCollator(proc, 10 ** 9)
        for s in samples:
            clip = s["label"]["id"]
            for how in labels:
                t = copy.deepcopy(s)
                t["label"]["instruct"] = relabel(t["label"]["instruct"], how)
                seed = zlib.crc32(f"{clip}:{r}".encode())
                random.seed(seed)
                torch.manual_seed(seed)
                batch = coll([proc(t)])
                with torch.inference_mode():
                    out[how].setdefault(clip, {})[r] = float(model(**batch).loss)
    return out


def summary(clips: dict) -> dict:
    ratios = list(next(iter(clips.values())))
    res = {r: sum(c[r] for c in clips.values()) / len(clips) for r in ratios}
    res["mean"] = sum(res[r] for r in ratios) / len(ratios)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="model folders, then the dev data.lst last")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--labels", nargs="+", choices=LABELS, default=["given"])
    ap.add_argument("--out", help="write every clip's loss to this JSON file")
    ap.add_argument("--fill", action="store_true", help="score the rebuild task")
    a = ap.parse_args()
    if a.fill:
        from .train import fill_practice
        fill_practice(1.0)
    *models, manifest = a.models
    samples = dev_samples(manifest)
    every = {}
    for m in models:
        every[m] = model_loss(m, samples, threads=a.threads, labels=a.labels)
        for how in a.labels:
            print(m, how, " ".join(f"{k}: {v:.4f}" for k, v in summary(every[m][how]).items()), flush=True)
        if a.out:
            json.dump(every, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
