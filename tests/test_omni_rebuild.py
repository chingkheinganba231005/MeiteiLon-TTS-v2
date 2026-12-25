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


def test_two_rows_puts_the_target_alone_in_the_second_row():
    import pytest
    torch = pytest.importorskip("torch")
    from meiteilon2.omni.rebuild import two_rows
    total, frames = 9, 4
    inputs = {"input_ids": torch.arange(2 * total).view(1, 2, total), "audio_mask": torch.zeros(1, total, dtype=torch.bool)}
    inputs["audio_mask"][0, total - frames:] = True
    start = torch.full((2, frames), -1)
    start[0] = torch.tensor([5, 6, 7, 8])
    batch, audio_mask, attention, starts = two_rows(inputs, start, -1)
    assert starts == [total - frames, 0] and batch.shape == (2, 2, total)
    assert (batch[0, :, total - frames:] == start).all() and (batch[0, :, :total - frames] == inputs["input_ids"][0, :, :total - frames]).all()
    assert (batch[1, :, :frames] == start).all() and (batch[1, :, frames:] == -1).all()
    assert audio_mask[1, :frames].all() and not audio_mask[1, frames:].any()
    assert attention[1, 0, :frames, :frames].all() and not attention[1, 0, :frames, frames:].any()


def test_widen_grows_and_shrinks_stretches():
    import pytest
    np = pytest.importorskip("numpy")
    from meiteilon2.omni.rebuild import widen
    v = np.array([0, 0, 0, 1, 0, 0, 1, 1, 1, 0], bool)
    assert widen(v, 1).tolist() == [0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    assert widen(v, -1).tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
    assert widen(v, 0) is v


def test_two_rows_with_a_row_without_the_prompt():
    import pytest
    torch = pytest.importorskip("torch")
    from meiteilon2.omni.rebuild import two_rows
    total, short, frames = 9, 6, 4
    full = {"input_ids": torch.arange(2 * total).view(1, 2, total), "audio_mask": torch.zeros(1, total, dtype=torch.bool)}
    alone = {"input_ids": 100 + torch.arange(2 * short).view(1, 2, short), "audio_mask": torch.zeros(1, short, dtype=torch.bool)}
    alone["audio_mask"][0, short - frames:] = True
    start = torch.full((2, frames), -1)
    start[0] = torch.tensor([5, 6, 7, 8])
    batch, audio_mask, attention, starts = two_rows(full, start, -1, alone)
    assert starts == [total - frames, short - frames, 0] and batch.shape == (3, 2, total)
    assert (batch[1, :, short - frames:short] == start).all() and (batch[1, :, :2] == alone["input_ids"][0, :, :2]).all()
    assert (batch[1, :, short:] == -1).all() and not audio_mask[1, short:].any() and audio_mask[1, short - frames:short].all()
    assert attention[1, 0, :short, :short].all() and not attention[1, 0, :short, short:].any()
    assert attention[1, 0, short, short] and not attention[1, 0, short, 0]


def test_off_source_counts_added_voicing_and_far_pitch_per_frame():
    import numpy as np
    from meiteilon2.omni.rebuild import off_source, stretches
    t = np.arange(12) * 0.01 + 0.005            # 10 ms pitch frames; audio-code frames of 40 ms
    src = np.array([0, 0, 200, 200, 200, 200, 200, 200, 0, 0, 0, 0], float)
    new = np.array([0, 150, 200, 210, 200, 400, 200, 200, 0, 0, 180, 0], float)
    # frame 0: voicing added at 10 ms; frame 1: pitch an octave up at 50 ms (210 Hz is 0.8 st: fine); frame 2: added at 100 ms
    assert off_source(t, new, src, 3, 0.04, 2.0).tolist() == [1, 1, 1]
    assert off_source(t, src, src, 3, 0.04, 2.0).tolist() == [0, 0, 0]
    assert stretches([False, True, True, False, True]) == [(1, 3), (4, 5)]


def test_far_from_line_counts_only_far_pitch_where_the_source_is_unvoiced_unless_asked():
    import numpy as np
    from meiteilon2.omni.rebuild import far_from_line
    t = np.arange(12) * 0.01 + 0.005            # 10 ms pitch frames; audio-code frames of 40 ms
    src = np.array([100, 100, 100, 0, 0, 0, 0, 0, 0, 200, 200, 200], float)  # the line rises 100 -> 200 Hz across the gap
    new = np.array([100, 400, 100, 0, 140, 300, 0, 0, 75, 200, 0, 0], float)
    # 10 ms (400 Hz) is two octaves off but the source is voiced there; 40 ms (140 Hz) is 2.4 st from the line; 50 ms
    # (300 Hz) is 13.9 st above the line's 135 Hz and 80 ms (75 Hz) 15.3 st below its 181 Hz: one far frame in code frames 1, 2
    assert far_from_line(t, new, src, 3, 0.04, 6.0).tolist() == [0, 1, 1]
    assert far_from_line(t, new, src, 3, 0.04, 16.0).tolist() == [0, 0, 0]
    assert far_from_line(t, new, np.zeros(12), 3, 0.04, 6.0).tolist() == [0, 0, 0]
    # voiced: the 400 Hz step at 10 ms counts too (24 st from the source's 100 Hz)
    assert far_from_line(t, new, src, 3, 0.04, 6.0, voiced=True).tolist() == [1, 1, 1]
    assert far_from_line(t, new, src, 3, 0.04, 16.0, voiced=True).tolist() == [1, 0, 0]
    # a blip in the source itself is not its line: the new speech copying it counts, the new speech on the line does not
    blip = np.array([100, 100, 100, 100, 100, 400, 100, 100, 100, 100, 100, 100], float)
    assert far_from_line(t, blip, blip, 3, 0.04, 6.0, voiced=True).tolist() == [0, 1, 0]
    assert far_from_line(t, np.full(12, 100.0), blip, 3, 0.04, 6.0, voiced=True).tolist() == [0, 0, 0]
    # both: the 400 Hz step at 10 ms counts against the source's own 100 Hz there; the source's own blip is left alone
    assert far_from_line(t, new, src, 3, 0.04, 6.0, both=True).tolist() == [1, 1, 1]
    assert far_from_line(t, np.full(12, 100.0), blip, 3, 0.04, 6.0, both=True).tolist() == [0, 0, 0]
    assert far_from_line(t, blip, blip, 3, 0.04, 6.0, both=True).tolist() == [0, 0, 0]


def test_gap_cost_sums_capped_squared_gaps_where_both_are_voiced():
    import numpy as np
    from meiteilon2.omni.rebuild import gap_cost
    t = np.arange(8) * 0.01 + 0.005
    src = np.array([100, 100, 100, 100, 0, 100, 100, 100], float)
    new = np.array([100, 200, 0, 800, 300, 100, 100, 100 * 2 ** (1 / 12)], float)
    # 10 ms: 12 st -> 144; 30 ms: 36 st capped at 12 -> 144; 40 ms: the source is unvoiced; 70 ms: 1 st -> 1
    assert np.allclose(gap_cost(t, new, src, 2, 0.04), [288, 1])


def test_quiet_frames_marks_only_the_pauses():
    import pytest
    np = pytest.importorskip("numpy")
    from meiteilon2.omni.rebuild import quiet_frames
    hop = 960
    x = np.concatenate([np.full(2 * hop, 1e-4), np.sin(np.arange(3 * hop) / 5.0) * 0.5, np.full(hop, 1e-3),
                        np.sin(np.arange(2 * hop) / 3.0) * 0.05])
    q = quiet_frames(x, 8, hop, 35)
    assert q.tolist() == [True, True, False, False, False, True, False, False]


def test_final_offsets_marks_frames_after_stretches_a_pause_follows():
    import numpy as np
    from meiteilon2.omni.rebuild import final_offsets, phrase_ends
    v = np.array([0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0], bool)
    # the stretch at 1-2 is followed by one unvoiced frame (no pause); the one at 4-5 by five (a pause); the last by the end
    assert final_offsets(v, 2, 4).astype(int).tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1]
    assert final_offsets(v, 2, 6).astype(int).tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    assert final_offsets(np.array([1, 1, 0], bool), 3, 4).astype(int).tolist() == [0, 0, 1]
    # phrase_ends: the stretch's last frames and the frame after; a stretch running to the clip's end counts too
    assert phrase_ends(v, 2, 1, 4).astype(int).tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0]
    assert phrase_ends(v, 3, 1, 4).astype(int).tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0]
    assert phrase_ends(np.array([0, 1, 1, 1], bool), 2, 1, 4).astype(int).tolist() == [0, 0, 1, 1]

