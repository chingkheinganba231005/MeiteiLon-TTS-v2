"""Speech through OmniVoice's audio codec and back, with nothing generated (FINDINGS section 36).

    python -m meiteilon2.omni.roundtrip IN_DIR OUT_DIR [--codec BASE/audio_tokenizer] [--norm]

Each clip in IN_DIR is encoded into the codec's 8 codebooks (25 frames a second, 24 kHz) and decoded again into
OUT_DIR/<id>.wav. `--norm` first raises quiet clips to the loudness the rebuild gives its input (RMS 0.1). It shows what the
codec alone keeps of a speaker, the ceiling for anything decoded by it.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import HiggsAudioV2TokenizerModel
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("in_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--codec", default="/home/user/models/omnivoice/audio_tokenizer")
    ap.add_argument("--norm", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    tok = HiggsAudioV2TokenizerModel.from_pretrained(a.codec).eval()
    for p in sorted(a.in_dir.iterdir()):
        if p.suffix not in (".wav", ".mp3", ".flac") or (a.out_dir / f"{p.stem}.wav").exists():
            continue
        x, _ = librosa.load(str(p), sr=24000)
        rms = float(np.sqrt(np.mean(x ** 2)))
        if a.norm and 0 < rms < 0.1:
            x = x * 0.1 / rms
        with torch.inference_mode():
            y = tok.decode(tok.encode(torch.from_numpy(x)[None, None]).audio_codes).audio_values[0, 0].float().numpy()
        sf.write(a.out_dir / f"{p.stem}.wav", y, 24000)


if __name__ == "__main__":
    main()
