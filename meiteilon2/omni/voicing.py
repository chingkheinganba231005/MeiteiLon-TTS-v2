"""Which audio-code frames of a clip are voiced, for `rebuild.py --voiced_dir`.

    python -m meiteilon2.omni.voicing ITEMS SRC_DIR OUT_DIR

For each sentence in ITEMS with a clip SRC_DIR/<id>.wav: OUT_DIR/<id>.npy, one bool per 40 ms frame (OmniVoice's audio codes,
25 a second), true where at least half of the frame is voiced. Pitch comes from Praat with the speaker's range, the
scorecard's tracker (10 ms steps).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FRAME_S = 0.04  # one audio-code frame: 960 samples at 24 kHz


def voiced_frames(wav16: np.ndarray, n_frames: int, speaker: str | None) -> np.ndarray:
    from ..audio import _praat_f0, f0_range
    lo, hi = f0_range(speaker)
    f0, t = _praat_f0(np.asarray(wav16, np.float64), 16000, 0.01, lo, hi)
    out = np.zeros(n_frames, bool)
    for i in range(n_frames):
        m = (t >= FRAME_S * i) & (t < FRAME_S * (i + 1))
        out[i] = bool(m.any()) and (f0[m] > 0).mean() >= 0.5
    return out


def main() -> None:
    import librosa
    import soundfile as sf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items")
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    share = []
    for it in json.loads(Path(a.items).read_text(encoding="utf-8")):
        p = a.src / f"{it['id']}.wav"
        if not p.exists():
            continue
        info = sf.info(p)
        n = int(info.frames * 24000 / info.samplerate) // 960  # the frame count rebuild.py encodes
        x, _ = librosa.load(p, sr=16000)
        v = voiced_frames(x, n, it.get("speaker"))
        np.save(a.out / f"{it['id']}.npy", v)
        share.append(v.mean())
    print(f"{len(share)} sentences; voiced share of frames: mean {np.mean(share):.2f}, "
          f"range {np.min(share):.2f} to {np.max(share):.2f}")


if __name__ == "__main__":
    main()
