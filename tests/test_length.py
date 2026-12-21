from pathlib import Path

import numpy as np

from meiteilon2.omni.length import LengthModel, features, fit

MODEL = Path(__file__).resolve().parents[1] / "assets" / "length_model.json"
A, B = "ꯑꯩ ꯆꯥꯛ ꯆꯥꯔꯦ ꯫", "ꯑꯩ ꯆꯥꯛ ꯆꯥꯔꯦ , ꯑꯗꯨꯒ ꯊꯕꯛ ꯆꯠꯂꯦ ꯫"


def test_features_count_words_and_pauses():
    f = features(B)
    assert f["word"] == 6 and f["pause:minor"] == 1 and f["end:major"] == 1


def test_longer_text_takes_longer_and_lengths_are_sane():
    m = LengthModel.load(MODEL)
    for spk in "FM":
        assert 0.4 < m(A, spk, "CONV") < m(B, spk, "CONV") < 8
    assert m(A, "F", "a style it never saw") > 0.4


def test_fit_recovers_speaker_speed():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(400):
        f = features(" ".join(["ꯆꯥꯛ", "ꯊꯕꯛ", "ꯑꯩ"][j] for j in rng.integers(0, 3, rng.integers(3, 12))))
        spk = "FM"[i % 2]
        rows.append((f, (0.3 + 0.2 * f["syllable"]) * (1.2 if spk == "M" else 1.0), spk, "CONV"))
    m = fit(rows)
    assert abs(m.speeds["M:CONV"] / m.speeds["F:CONV"] - 1.2) < 0.02
