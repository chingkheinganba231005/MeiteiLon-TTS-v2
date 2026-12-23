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


def _rows(cer_err, utmos, n=12):
    return [{"id": f"s{i}", "chars": 100, "words": 20, "char_errors": cer_err, "word_errors": cer_err // 5,
             "utmos": utmos + 0.01 * i, "ovrl": utmos - 0.5} for i in range(n)]


def test_gate_passes_only_when_better_everywhere():
    from meiteilon2.eval.scorecard import gate
    items = [{"id": f"s{i}", "text": "ꯃꯤꯌꯥꯝ"} for i in range(12)]
    res = {"v1": {"rows": _rows(6, 3.4)}, "good": {"rows": _rows(3, 3.9)}, "mixed": {"rows": _rows(9, 3.9)}}
    assert gate(res, "v1", "good", items, n_boot=200)["pass"]
    g = gate(res, "v1", "mixed", items, n_boot=200)
    assert not g["pass"] and g["lines"]["cer"]["verdict"] == "worse" and g["lines"]["utmos"]["verdict"] == "better"


def test_gate_compares_each_voice_with_its_own_speaker():
    """Too lively for one voice and too flat for the other is not right on average."""
    from meiteilon2.eval.scorecard import gate
    items = [{"id": f"s{i}", "text": "ꯃꯤꯌꯥꯝ"} for i in range(12)]

    def rows(f_sd, m_sd):
        return [{**r, "speaker": "FM"[i % 2], "tone": {"f0_sd_st": (f_sd, m_sd)[i % 2] + 0.01 * i}}
                for i, r in enumerate(_rows(6, 3.4))]
    res = {"recordings": {"rows": rows(3.0, 4.0)}, "opposite": {"rows": rows(3.5, 3.5)}, "close": {"rows": rows(3.2, 3.8)}}
    g = gate(res, "opposite", "close", items, n_boot=200)
    assert abs(g["lines"]["f0_sd_st"]["advantage"] - 0.3) < 1e-6 and g["lines"]["f0_sd_st"]["verdict"] == "better"


def test_word_tilt_finds_the_direction_inside_words():
    from meiteilon2.eval.tone import FEATURE_NAMES, syllable_positions, word_tilt
    items = [{"id": str(i), "text": "ꯃꯅꯤꯄꯨꯔ ꯃꯅꯤꯄꯨꯔ ꯃꯅꯤꯄꯨꯔ ꯫"} for i in range(4)]
    pos = syllable_positions(items[0]["text"])
    assert "word-initial" in pos and "word-final" in pos

    def rows(first, last):
        feat = [[0.0] * len(FEATURE_NAMES) for _ in pos]
        for f, p in zip(feat, pos):
            f[FEATURE_NAMES.index("local_height")] = {"word-initial": first, "word-final": last}.get(p, 0.0)
        return [{"id": it["id"], "tone": {"aligned": True, "feat": feat, "valid": [1] * len(pos)}} for it in items]
    res = word_tilt(items, {"real": rows(-1.0, 0.5), "other": rows(1.0, 0.0)}, "real")
    assert res["real"]["tilt"] == -1.5 and res["other"]["tilt"] == 1.0
    assert res["other"]["ci95_from_ref"] == [2.5, 2.5] and res["other"]["sentences"] == 4
