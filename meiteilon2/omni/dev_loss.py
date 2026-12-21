"""Held-out loss of an OmniVoice model with fixed masks, so two models can be compared fairly.

OmniVoice's own evaluation draws new random masks every time. Here every dev clip is scored at
mask ratios 0.3, 0.6 and 0.9 with a mask seeded by the clip and the ratio, with its text,
language and instruct, and without a voice prompt; the loss is the trainer's (codebook-weighted
cross-entropy on the masked tokens).

  python -m meiteilon2.omni.dev_loss MODEL DATA/tok_dev/data.lst [MODEL2 ...]
"""
from __future__ import annotations

import argparse
import random
import zlib


def dev_samples(manifest: str):
    from omnivoice.data.dataset import WebDatasetReader, webdataset_manifest_reader
    return list(WebDatasetReader(webdataset_manifest_reader(manifest), evaluation=True))


def model_loss(model_dir: str, samples, ratios=(0.3, 0.6, 0.9), threads: int = 4) -> dict:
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
    out = {}
    for r in ratios:
        proc = OmniVoiceSampleProcessor(tok, model.config.num_audio_codebook, model.config.audio_mask_id,
                                        prompt_ratio_range=(0.0, 0.0), mask_ratio_range=(r, r),
                                        drop_cond_ratio=0.0, language_ratio=1.0, use_pinyin_ratio=0.0,
                                        instruct_ratio=1.0, only_instruct_ratio=0.0)
        coll = PaddingDataCollator(proc, 10 ** 9)
        losses = []
        for s in samples:
            seed = zlib.crc32(f"{s['label']['id']}:{r}".encode())
            random.seed(seed)
            torch.manual_seed(seed)
            batch = coll([proc(s)])
            with torch.inference_mode():
                losses.append(float(model(**batch).loss))
        out[r] = sum(losses) / len(losses)
    out["mean"] = sum(out[r] for r in ratios) / len(ratios)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="model folders, then the dev data.lst last")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    *models, manifest = a.models
    samples = dev_samples(manifest)
    for m in models:
        res = model_loss(m, samples, threads=a.threads)
        print(m, " ".join(f"{k}: {v:.4f}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
