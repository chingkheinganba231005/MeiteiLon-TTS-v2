import numpy as np

from meiteilon2.eval import voice as V


def test_filterbank_shape_and_place_of_a_tone():
    t = np.arange(V.SR) / V.SR
    f = V.fbank(0.3 * np.sin(2 * np.pi * 1000 * t))
    assert f.shape == (98, V.N_MEL)
    centre = 1127 * np.log(1 + 1000 / 700)
    lo, hi = 1127 * np.log(1 + 20 / 700), 1127 * np.log(1 + 8000 / 700)
    assert abs(f.mean(0).argmax() - ((centre - lo) / (hi - lo) * (V.N_MEL + 1) - 1)) <= 1


def test_windows_find_the_part_with_another_voice():
    class Fake(V.VoiceID):
        def __init__(self):
            pass

        def vectors(self, f):  # "voice" = which half of the bands is louder
            v = np.stack([f[..., :40].mean((1, 2)), f[..., 40:].mean((1, 2))], 1)
            v = v - v.min(1, keepdims=True) + 1e-3
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    t = np.arange(3 * V.SR) / V.SR
    x = np.where(t < 1.5, np.sin(2 * np.pi * 300 * t), np.sin(2 * np.pi * 5000 * t)) * 0.3
    _, w = Fake().clip(x)
    assert w[0].argmax() == 0 and w[-1].argmax() == 1
