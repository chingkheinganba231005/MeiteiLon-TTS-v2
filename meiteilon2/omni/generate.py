"""Speak benchmark sentences with OmniVoice (the base model or a fine-tuned checkpoint).

Each Rasa speaker is cloned from its reference recording (refs/refs.json, written by
prepare_rasa). The text goes through the v2 frontend, as in training. Every sentence gets its own
fixed seed, so two models compared on the same sentences get the same random draws.

  python -m meiteilon2.omni.generate MODEL benchmark/rasa40.json REFS_DIR OUT \
      [--audio_tokenizer BASE/audio_tokenizer] [--max N] [--num_step 32] [--guidance 2.0] [--jobs 4] \
      [--length_model assets/length_model.json] [--bf16]

With `--length_model` each sentence gets the length `length.py` predicts for its speaker and style;
without it, OmniVoice's own rule.

On a CPU, `--jobs N` loads the model once and forks N single-thread workers that share its weights
(4 workers on 4 cores need little more memory than one). Finished sentences are skipped, so an
interrupted run continues where it stopped.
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

    from .labels import allow_free_labels, label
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
    ap.add_argument("--jobs", type=int, default=1, help="parallel CPU workers, one thread each")
    ap.add_argument("--num_step", type=int, default=32)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--class_temperature", type=float, default=0.0,
                    help="0 (OmniVoice's default) always takes the likeliest token; above 0 draws from the likeliest 10 %%")
    ap.add_argument("--length_model", help="assets/length_model.json; default: OmniVoice's own rule")
    ap.add_argument("--style_labels", action="store_true", help="tell the model the speaker and style (omni/labels.py)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bf16", action="store_true", help="half precision, about twice as fast on a CPU with AMX")
    a = ap.parse_args()

    # Workers are forked: the parent must not have started an OpenMP thread pool before that.
    torch.set_num_threads(1 if a.jobs > 1 else a.threads)
    model_dir = Path(a.model)
    tok_dir = model_dir / "audio_tokenizer"
    if not tok_dir.exists() and a.audio_tokenizer:
        tok_dir.symlink_to(Path(a.audio_tokenizer).resolve(), target_is_directory=True)
    model = OmniVoice.from_pretrained(str(model_dir), device_map="cpu", dtype=torch.float32)
    model.eval()
    if a.style_labels:
        allow_free_labels()
    refs = json.loads((a.refs_dir / "refs.json").read_text(encoding="utf-8"))
    prompts = {spk: model.create_voice_clone_prompt(ref_audio=str(a.refs_dir / r["wav"]), ref_text=r["text"])
               for spk, r in refs.items()}
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))
    if a.ids:
        items = [it for it in items if it["id"] in set(a.ids)]
    length = None
    if a.length_model:
        from .length import LengthModel
        length = LengthModel.load(a.length_model)
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [it for it in items[: a.max] if not (a.out / f"{it['id']}.wav").exists()]

    import contextlib
    half = (lambda: torch.autocast("cpu", dtype=torch.bfloat16)) if a.bf16 else contextlib.nullcontext
    if a.bf16:  # turning codes into sound stays in full precision, as in rebuild.py
        decode = model._decode_and_post_process

        def full_precision_decode(*args, **kwargs):
            with torch.autocast("cpu", enabled=False):
                return decode(*args, **kwargs)
        model._decode_and_post_process = full_precision_decode

    def speak(part: list[dict]) -> None:
        for it in part:
            path = a.out / f"{it['id']}.wav"
            torch.manual_seed(a.seed + zlib.crc32(it["id"].encode()))
            t0 = time.time()
            with torch.inference_mode(), half():
                wav = model.generate(text=frontend_text(it["text"]), language="mni",
                                     voice_clone_prompt=prompts[it["speaker"]],
                                     instruct=label(it["speaker"], it.get("style")) if a.style_labels else None,
                                     duration=length(it["text"], it["speaker"], it.get("style", "")) if length else None,
                                     num_step=a.num_step, guidance_scale=a.guidance,
                                     class_temperature=a.class_temperature)[0]
            tmp = path.with_name(path.stem + ".part.wav")
            sf.write(tmp, np.asarray(wav, np.float32), model.sampling_rate)
            tmp.replace(path)
            print(f"{it['id']} {len(wav) / model.sampling_rate:.1f} s in {time.time() - t0:.1f} s", flush=True)

    if a.jobs <= 1:
        speak(todo)
        return
    import multiprocessing as mp
    todo.sort(key=lambda it: -len(it["text"]))  # deal long and short sentences evenly
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=speak, args=(todo[k:: a.jobs],)) for k in range(a.jobs)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise SystemExit(f"a worker failed: exit codes {[p.exitcode for p in procs]}")


if __name__ == "__main__":
    main()
