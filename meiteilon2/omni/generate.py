"""Speak benchmark sentences with OmniVoice (the base model or a fine-tuned checkpoint).

Each Rasa speaker is cloned from its reference recording (refs/refs.json, written by
prepare_rasa). The text goes through the v2 frontend, as in training. Every sentence gets its own
fixed seed, so two models compared on the same sentences get the same random draws.

  python -m meiteilon2.omni.generate MODEL benchmark/rasa40.json REFS_DIR OUT \
      [--audio_tokenizer BASE/audio_tokenizer] [--max N] [--num_step 32] [--guidance 2.0]
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path


def main() -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice

    from .prepare_rasa import frontend_text

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("items")
    ap.add_argument("refs_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--audio_tokenizer", help="a fine-tuned checkpoint has none: the base model's folder")
    ap.add_argument("--max", type=int, default=10 ** 9)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--num_step", type=int, default=32)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    model_dir = Path(a.model)
    tok_dir = model_dir / "audio_tokenizer"
    if not tok_dir.exists() and a.audio_tokenizer:
        tok_dir.symlink_to(Path(a.audio_tokenizer).resolve(), target_is_directory=True)
    model = OmniVoice.from_pretrained(str(model_dir), device_map="cpu", dtype=torch.float32)
    model.eval()
    refs = json.loads((a.refs_dir / "refs.json").read_text(encoding="utf-8"))
    prompts = {spk: model.create_voice_clone_prompt(ref_audio=str(a.refs_dir / r["wav"]), ref_text=r["text"])
               for spk, r in refs.items()}
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))
    if a.ids:
        items = [it for it in items if it["id"] in set(a.ids)]
    a.out.mkdir(parents=True, exist_ok=True)
    for it in items[: a.max]:
        path = a.out / f"{it['id']}.wav"
        if path.exists():
            continue
        torch.manual_seed(a.seed + zlib.crc32(it["id"].encode()))
        t0 = time.time()
        with torch.inference_mode():
            wav = model.generate(text=frontend_text(it["text"]), language="mni",
                                 voice_clone_prompt=prompts[it["speaker"]],
                                 num_step=a.num_step, guidance_scale=a.guidance)[0]
        sf.write(path, np.asarray(wav, np.float32), model.sampling_rate)
        print(f"{it['id']} {len(wav) / model.sampling_rate:.1f} s in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
