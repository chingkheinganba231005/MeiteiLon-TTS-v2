"""MeiteiLon STT as a second, independent intelligibility judge.

The recognizer is `Chingkheinganba/meiteilon-stt`: Omnilingual ASR CTC 1B fine-tuned on 406.5 h of
IndicVoices Manipuri (never on Rasa), int8 ONNX. Its output is Meitei Mayek characters.

Scoring uses greedy CTC decoding on purpose, with no language model. A language model repairs
mispronounced words from context, which would hide exactly the errors a TTS scorecard should catch.

Signal handling is the same as in the apps (deploy/web/stt/signal.js of the LLM repository):
- each piece is scaled to zero mean and unit variance;
- audio over 28 s is cut into pieces of up to 20 s at the quietest point of each piece's last 8 s.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

STT_REPO = "Chingkheinganba/meiteilon-stt"
RATE = 16000
CHUNK, MAX_ONE = 20 * RATE, 28 * RATE


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


def chunk_bounds(x: np.ndarray) -> list[tuple[int, int]]:
    if len(x) <= MAX_ONE:
        return [(0, len(x))]
    win, bounds, start = RATE // 20, [], 0
    while len(x) - start > MAX_ONE:
        lo, hi = start + CHUNK - 8 * RATE, start + CHUNK
        best, best_e = hi, np.inf
        for p in range(lo, hi - win + 1, win):
            e = float(np.sum(np.square(x[p:p + win], dtype=np.float64)))
            if e < best_e:
                best_e, best = e, p + win // 2
        bounds.append((start, best))
        start = best
    bounds.append((start, len(x)))
    return bounds


def greedy(logp: np.ndarray, tokens: list[str]) -> str:
    best = logp.argmax(-1)
    out, prev = [], -1
    for b in best:
        if b != prev and b != 0:
            out.append(tokens[b])
        prev = b
    return " ".join("".join(out).split())


class MeiteiLonSTT:
    def __init__(self, source: str = STT_REPO, threads: int | None = None):
        import onnxruntime as ort
        folder = Path(source)
        if not folder.is_dir():
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(source, allow_patterns=["onnx/model.int8.onnx", "onnx/meta.json"])) / "onnx"
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.tokens = meta["tokens"]
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder / "model.int8.onnx"), so, providers=["CPUExecutionProvider"])
        self.source = source

    def logprobs(self, wav: np.ndarray, sample_rate: int) -> np.ndarray:
        """Per-frame log-probabilities [T, V], one frame per 20 ms (320 samples at 16 kHz)."""
        from .asr import resample
        x = resample(wav, sample_rate, RATE)
        parts = []
        for a, b in chunk_bounds(x):
            piece = normalize(x[a:b])
            parts.append(self.session.run(["logp"], {"audio": piece[None]})[0][0])
        return np.concatenate(parts, 0)

    def transcribe(self, wav: np.ndarray, sample_rate: int) -> str:
        return greedy(self.logprobs(wav, sample_rate), self.tokens)
