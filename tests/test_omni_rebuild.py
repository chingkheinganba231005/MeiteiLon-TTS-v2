from meiteilon2.omni.rebuild import step_sizes


def test_every_hidden_code_is_filled_once():
    times = [(k / 16) ** 2 for k in range(17)]
    for total in (0, 1, 7, 1400):
        n = step_sizes(total, times)
        assert len(n) == 16 and sum(n) == total and min(n) >= 0
