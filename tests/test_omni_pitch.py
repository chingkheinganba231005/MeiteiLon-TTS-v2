import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_frame_pitch_of_a_steady_tone():
    from meiteilon2.omni.pitch import frame_pitch
    sr = 16000
    t = np.arange(sr) / sr
    x = 0.3 * np.sin(2 * np.pi * 200.0 * t)
    p = frame_pitch(x, 25, "F")
    assert p.shape == (25, 4)
    inner = p[2:-2].reshape(-1)
    assert (inner >= 0).all()
    assert abs(float(np.median(inner)) - 12 * math.log2(200 / 55)) < 0.1
    silent = frame_pitch(np.zeros(sr), 25, "F")
    assert (silent == -1).all()


def test_pitch_embedding_starts_at_zero_and_mixes_neighbouring_rows():
    from meiteilon2.omni.pitch import PER_ST, pitch_module
    m = pitch_module(8)
    p = torch.tensor([[[float("nan")] * 4, [-1.0] * 4, [10.0, 10.0, 10.5, 30.0]]])
    assert torch.equal(m(p), torch.zeros(1, 3, 8))
    with torch.no_grad():
        m.table.copy_(torch.arange(m.table.numel(), dtype=torch.float32).view_as(m.table))
    e = m(torch.tensor([[[10.0 + 0.5 / PER_ST, -1.0, -1.0, -1.0]]]))
    row = 2 + 10 * PER_ST
    want = 0.5 * (m.table[0, row] + m.table[0, row + 1]) + m.table[1, 1] + m.table[2, 1] + m.table[3, 1]
    assert torch.allclose(e[0, 0], want)


def test_rows_pitch_follows_the_rebuild_rows():
    from meiteilon2.omni.pitch import rows_pitch
    prompt = np.full((3, 4), 5.0, np.float32)
    target = np.full((2, 4), 7.0, np.float32)
    am = torch.zeros(3, 9, dtype=torch.bool)
    am[0, 4:9] = True   # text, then prompt (3) and target (2)
    am[1, 6:8] = True   # text, then target
    am[2, 0:2] = True   # target alone
    p = rows_pitch(am, (prompt, target))
    assert torch.isnan(p[0, :4]).all() and (p[0, 4:7] == 5).all() and (p[0, 7:9] == 7).all()
    assert (p[1, 6:8] == 7).all() and torch.isnan(p[1, :6]).all() and torch.isnan(p[1, 8:]).all()
    assert (p[2, :2] == 7).all() and torch.isnan(p[2, 2:]).all()
    assert torch.isnan(rows_pitch(am, None)).all()


def test_rows_pitch_leaves_listed_rows_without_pitch():
    from meiteilon2.omni.pitch import rows_pitch
    target = np.full((2, 4), 7.0, np.float32)
    am = torch.zeros(2, 4, dtype=torch.bool)
    am[:, 0:2] = True
    p = rows_pitch(am, (None, target, {1}))
    assert (p[0, :2] == 7).all() and torch.isnan(p[1]).all()


def test_pitch_mlp_starts_at_zero_and_sees_voicing_and_pitch():
    from meiteilon2.omni.pitch import STEP_FEATS, STEPS, pitch_module, step_features
    m = pitch_module(8, "mlp")
    p = torch.tensor([[[float("nan")] * 4, [-1.0] * 4, [10.0, 10.0, 10.5, 30.0]]])
    assert torch.equal(m(p), torch.zeros(1, 3, 8))
    f = step_features(p)
    assert f.shape == (1, 3, STEPS * STEP_FEATS)
    assert torch.equal(f[0, 0], torch.zeros(STEPS * STEP_FEATS))          # nothing given
    one = f[0, 1].view(STEPS, STEP_FEATS)
    assert torch.equal(one[:, 0], torch.ones(STEPS)) and torch.equal(one[:, 1:], torch.zeros(STEPS, STEP_FEATS - 1))
    two = f[0, 2].view(STEPS, STEP_FEATS)
    assert torch.equal(two[:, :2], torch.ones(STEPS, 2)) and not torch.equal(two[0], two[2])
    with torch.no_grad():
        m.net[2].weight.normal_()
    e = m(p)
    assert not torch.allclose(e[0, 1], e[0, 2]) and not torch.allclose(e[0, 0], e[0, 1])
