import numpy as np
import pytest

torch = pytest.importorskip("torch")

from meiteilon2.tone import melody as M  # noqa: E402


def sentences(n=60, seed=0):
    """Made-up sentences whose real pitch is the plan plus something the plan does not know: falling word ends."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        S = int(rng.integers(4, 12))
        pos = [M.POSITIONS[int(rng.integers(0, 3))] for _ in range(S)]
        plan = rng.standard_normal((S, 4)).astype(np.float32)
        real = 2 * plan + np.array([[3, 1, -1, -3] if p == "word-final" else [0] * 4 for p in pos], np.float32)
        c = lambda a: (a - a.mean()).astype(np.float32)  # noqa: E731
        out.append({"id": str(k), "spk": k % 2, "style": "NEWS", "valid": np.ones(S, bool), "real": c(real), "plan": c(plan),
                    "mean_plan": c(plan), "draw": c(plan), "state": rng.standard_normal((S, 8)).astype(np.float32),
                    "lab": np.zeros(S, int), "tones": np.zeros(S, int), "dur": np.full(S, 9.0, np.float32), "pos": pos})
    return out


def test_it_learns_what_the_plan_misses():
    data, unseen = sentences(400), sentences(40, seed=1)
    prep = M.prepare(data, n_axes=4)
    assert np.allclose(prep["scale"], 2, atol=0.35)
    net = M.fit(data, prep, epochs=12)
    before = M.score(unseen, [d["plan"] * prep["scale"][d["spk"]] for d in unseen])
    after = M.score(unseen, [d["plan"] * prep["scale"][d["spk"]] + m for d, m in zip(unseen, M.move([net], prep, unseen))])
    assert after["error st"] < 0.7 * before["error st"] and after["slope r"] > before["slope r"]


def test_a_new_network_changes_nothing():
    data = sentences(6)
    prep = M.prepare(data, n_axes=4)
    net = M.make_net(M.features(data[0], prep).shape[1]).eval()
    assert all(np.abs(m).max() == 0 for m in M.move([net], prep, data))


def test_class_means_find_a_push_on_one_tone_class():
    """Real pitch is the plan plus 2 semitones on class-1 syllables: the network learns it and class_means reports it."""
    data = sentences(300, seed=2)
    rng = np.random.default_rng(3)
    for d in data:
        d["lab"] = rng.integers(0, 2, len(d["lab"]))
        r = d["real"] + 2 * (d["lab"] == 1)[:, None]
        d["real"] = (r - r.mean()).astype(np.float32)
    prep = M.prepare(data, n_axes=4)
    c = M.class_means([M.fit(data, prep, epochs=8)], prep, data)
    assert c["class_ids"] == [0, 1]
    assert c["class_mean"][1] - c["class_mean"][0] > 1.0


def test_tilt_adds_a_centred_fall_at_the_named_positions():
    import numpy as np
    from meiteilon2.tone.melody import tilt
    x = tilt(["word-initial", "before full stop", "word-final"], {"before full stop": 1.2}, 4)
    assert x.shape == (3, 4)
    assert np.allclose(x[0], 0) and np.allclose(x[2], 0)
    assert np.allclose(x[1], [0.6, 0.2, -0.2, -0.6]) and abs(x[1].mean()) < 1e-6

