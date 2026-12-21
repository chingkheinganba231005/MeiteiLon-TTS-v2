import numpy as np

from meiteilon2.eval.scorecard import asr_input
from meiteilon2.eval.tone import _auc, _rhyme_contour, ctc_forced_align


def _logp(path, V=5, sharp=8.0):
    """Log-probabilities whose best path is `path` (one token id per frame)."""
    x = np.full((len(path), V), -sharp)
    x[np.arange(len(path)), path] = 0.0
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def test_forced_alignment_finds_each_token():
    # blank=0; tokens 3, 3, 2 (the repeat needs a blank between)
    path = [0, 0, 3, 3, 0, 3, 0, 0, 2, 2, 2, 0]
    first, last, score = ctc_forced_align(_logp(path), [3, 3, 2])
    assert first.tolist() == [2, 5, 8]
    assert last.tolist() == [3, 5, 10]
    assert score > -0.1


def test_forced_alignment_follows_the_text_not_the_best_guess():
    # the audio "says" 4 where the text has 2: the alignment still places 2 there
    path = [0, 3, 3, 0, 4, 4, 0]
    first, last, _ = ctc_forced_align(_logp(path), [3, 2])
    assert first[0] == 1 and first[1] >= 3


def test_rhyme_contour_drops_unvoiced_edges():
    st = np.array([0, 0, 1, 2, 3, 4, 0, 0], float)
    voiced = np.array([0, 0, 1, 1, 1, 1, 0, 0], bool)
    c, vr, a, b, n = _rhyme_contour(st, voiced, 0, 8)
    assert (a, b, n) == (2, 6, 4) and vr == 1.0
    assert np.allclose(c, [1, 2, 3, 4])


def test_auc():
    assert _auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert _auc(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.5


def test_asr_input_cuts_silence_and_keeps_a_margin():
    sr = 16000
    tone = 0.3 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)
    x = np.concatenate([np.zeros(sr), tone, np.zeros(sr)]).astype(np.float32)
    y = asr_input(x)
    assert 1.05 * sr <= len(y) <= 1.15 * sr
