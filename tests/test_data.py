import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from meiteilon2.data.survey import acoustics, bandwidth_khz

ROOT = Path(__file__).resolve().parents[1]


def _noise(sr=24000, s=2.0, seed=0):
    return (np.random.default_rng(seed).standard_normal(int(sr * s)) * 0.1).astype(np.float32)


def test_bandwidth_full_and_cut():
    sr = 24000
    x = _noise(sr)
    assert acoustics(x, sr)["bw_khz"] > 11.0
    y = sosfilt(butter(16, 4000, fs=sr, output="sos"), x).astype(np.float32)
    assert 3.5 < acoustics(y, sr)["bw_khz"] < 6.5  # 16th order: 60 dB down about 0.6 octave past 4 kHz


def test_bandwidth_khz_flat_spectrum():
    p = np.ones((513, 10))
    assert abs(bandwidth_khz(p, 16000) - 8.0) < 0.3


def test_clipping_and_silence():
    sr = 16000
    x = np.zeros(sr * 2, np.float32)
    x[sr // 2: sr] = np.sign(np.sin(np.arange(sr // 2) * 0.3)).astype(np.float32)
    a = acoustics(x, sr)
    assert a["clip_frac"] > 0.2 and a["peak"] >= 0.999
    assert 0.4 < a["lead_s"] < 0.6 and 0.9 < a["trail_s"] < 1.1


def test_style_labels():
    from meiteilon2.omni.labels import STYLES, label
    assert label("Female", "CONV") == "female, conversation"
    assert label("M", "ANGER") == "male, angry"
    assert label("F") == label("F", "") == label("F", "NOT A STYLE") == "female"
    items = json.loads((ROOT / "benchmark" / "rasa300.json").read_text(encoding="utf-8"))
    assert {i["style"] for i in items} <= set(STYLES)
