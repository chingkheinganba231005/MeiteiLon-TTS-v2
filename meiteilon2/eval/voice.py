"""Does a clip stay in one voice, and is it the right one?

A speaker-recognition network (WeSpeaker ResNet34, CC-BY-4.0) turns every 1.2 s of a clip into a vector
that says whose voice it is. Two numbers per clip:

  voice       how close the whole clip is to real clips of that speaker (cosine, 1 = same)
  voice_low   the same for the 1.2 s that fits worst: low when the voice changes part of the way

  python -m meiteilon2.eval.voice --items benchmark/rasa40.json --real data/rasa300 -- NAME=DIR [NAME=DIR ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO, FILE = "Wespeaker/wespeaker-voxceleb-resnet34-LM", "voxceleb_resnet34_LM.onnx"
SR, WIN, HOP, N_FFT, N_MEL = 16000, 400, 160, 512, 80
SPAN, STEP = 120, 20  # frames of 10 ms: windows of 1.2 s, every 0.2 s


def _mel_bank() -> np.ndarray:
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)  # noqa: E731
    lo, hi = mel(20.0), mel(SR / 2)
    edges = lo + (hi - lo) * np.arange(N_MEL + 2) / (N_MEL + 1)
    m = mel(np.arange(N_FFT // 2) * SR / N_FFT)
    up = (m - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - m) / (edges[2:] - edges[1:-1])[:, None]
    return np.pad(np.maximum(0, np.minimum(up, down)), ((0, 0), (0, 1)))


_BANK = _mel_bank()


def fbank(x: np.ndarray) -> np.ndarray:
    """Kaldi's log mel filterbank, as the network was trained on (16 kHz, 80 bands, Hamming, no dither)."""
    n = 1 + (len(x) - WIN) // HOP
    f = np.lib.stride_tricks.sliding_window_view(x.astype(np.float64) * 32768, WIN)[:: HOP][:n].copy()
    f -= f.mean(1, keepdims=True)
    f = np.concatenate([f[:, :1] * (1 - 0.97), f[:, 1:] - 0.97 * f[:, :-1]], 1) * np.hamming(WIN)
    p = np.abs(np.fft.rfft(f, N_FFT)) ** 2
    return np.log(np.maximum(p @ _BANK.T, np.finfo(np.float32).eps)).astype(np.float32)


class VoiceID:
    def __init__(self, threads: int = 1):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.net = ort.InferenceSession(hf_hub_download(REPO, FILE), o, providers=["CPUExecutionProvider"])
        self.inp = self.net.get_inputs()[0].name

    def vectors(self, f: np.ndarray) -> np.ndarray:
        """[B, T, 80] -> unit vectors."""
        v = self.net.run(None, {self.inp: (f - f.mean(1, keepdims=True)).astype(np.float32)})[0]
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def clip(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(vector of the clip, vectors of its windows) for 16 kHz audio with the silent ends cut."""
        f = fbank(x)
        a = range(0, max(1, len(f) - SPAN + 1), STEP)
        return self.vectors(f[None])[0], self.vectors(np.stack([f[i:i + SPAN] for i in a]))


def main() -> None:
    from .scorecard import asr_input, find_audio, read16
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--real", type=Path, nargs="+", required=True, help="folders of real clips named *_F_* and *_M_*; test clips are left out")
    ap.add_argument("--n_real", type=int, default=20)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    items = json.loads(a.items.read_text(encoding="utf-8"))
    test, vid, home = {i["id"] for i in items}, VoiceID(a.threads), {}
    load = lambda p: asr_input(read16(p))  # noqa: E731
    for g in "FM":
        real = [p for d in a.real for p in sorted(d.iterdir()) if f"_{g}_" in p.name and p.stem not in test]
        if not real:
            ap.error(f"no real clips of speaker {g} outside the test set in --real")
        v = np.stack([vid.clip(load(p))[0] for p in real[:: max(1, len(real) // a.n_real)][: a.n_real]]).mean(0)
        home[g] = v / np.linalg.norm(v)
    res = {}
    for s in a.systems:
        name, d = s.split("=", 1)
        res[name] = {}
        for it in items:
            p = find_audio(Path(d), it["id"])
            if p is None:
                continue
            c, w = vid.clip(load(p))
            sim = w @ home[it["speaker"]]
            res[name][it["id"]] = {"voice": float(c @ home[it["speaker"]]), "voice_low": float(sim.min()),
                                   "low_at": float(sim.argmin() * STEP / 100), "windows": np.round(sim, 3).tolist()}
        r = list(res[name].values())
        print(f"{name:14s} n={len(r)} voice {np.mean([q['voice'] for q in r]):.3f}  worst 1.2 s: mean "
              f"{np.mean([q['voice_low'] for q in r]):.3f}, lowest tenth {np.percentile([q['voice_low'] for q in r], 10):.3f}", flush=True)
    if a.out:
        a.out.write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    main()
