import numpy as np

from meiteilon2.audio import _praat_f0
from meiteilon2.tone.pitch_edit import edit_pitch

SR = 24000


def voice(f0_hz: np.ndarray) -> np.ndarray:
    """A buzzy vowel-like sound with the given pitch per sample."""
    phase = 2 * np.pi * np.cumsum(f0_hz) / SR
    x = sum(np.sin(k * phase) / k for k in range(1, 30))
    return (0.3 * x / np.abs(x).max()).astype(np.float32)


def median_st(x: np.ndarray) -> float:
    f0, _ = _praat_f0(np.asarray(x, np.float64), SR, 0.01, 75, 400)
    return float(np.median(12 * np.log2(f0[f0 > 0])))


def test_shift_moves_pitch_by_the_asked_amount():
    x = voice(np.full(SR, 150.0))
    y = edit_pitch(x, SR, np.array([0.0, 1.0]), np.array([2.0, 2.0]), speaker="M")
    assert len(y) == len(x)
    assert abs(median_st(y) - median_st(x) - 2.0) < 0.15


def test_no_change_keeps_pitch():
    x = voice(np.full(SR, 200.0))
    y = edit_pitch(x, SR, speaker="F")
    assert abs(median_st(y) - median_st(x)) < 0.1


def test_expand_widens_the_pitch_range():
    x = voice(np.linspace(120, 180, SR))
    f = lambda z: _praat_f0(np.asarray(z, np.float64), SR, 0.01, 75, 400)[0]  # noqa: E731
    a = f(x)
    b = f(edit_pitch(x, SR, speaker="M", expand=1.5))
    sd = lambda v: float(np.std(12 * np.log2(v[v > 0])))  # noqa: E731
    assert 1.35 < sd(b) / sd(a) < 1.65
