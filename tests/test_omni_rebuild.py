from meiteilon2.omni.rebuild import step_sizes


def test_every_hidden_code_is_filled_once():
    times = [(k / 16) ** 2 for k in range(17)]
    for total in (0, 1, 7, 1400):
        n = step_sizes(total, times)
        assert len(n) == 16 and sum(n) == total and min(n) >= 0


def test_keep_only_hides_the_rest():
    import pytest
    torch = pytest.importorskip("torch")
    from meiteilon2.omni.rebuild import keep_only
    codes = torch.arange(8 * 7).view(8, 7)
    full = keep_only(codes, 1, 1, -1)
    assert (full[0] == codes[0]).all() and (full[1:] == -1).all()
    thin = keep_only(codes, 2, 3, -1)
    assert (thin[:2, ::3] == codes[:2, ::3]).all()
    assert int((thin != -1).sum()) == 2 * 3 and codes[7, 6] == 55
