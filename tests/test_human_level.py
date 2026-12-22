import numpy as np

from meiteilon2.eval.human_level import interval


def test_interval_is_paired_and_skips_missing():
    a = [0.1, 0.9, 0.5, float("nan")]
    d, lo, hi = interval(a, [x + 0.2 for x in a])
    assert np.allclose([d, lo, hi], 0.2)
