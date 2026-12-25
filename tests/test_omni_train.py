import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
processor = pytest.importorskip("omnivoice.data.processor")


class _Self:
    audio_mask_id = 1024
    prompt_ratio_range = (0.0, 0.0)
    mask_ratio_range = (0.0, 0.0)


def _widen(v, g):
    for _ in range(g):
        v = v | np.r_[v[1:], False] | np.r_[False, v[:-1]]
    return v


def test_voiced_fill_hides_codebook_0_over_widened_unvoiced_stretches():
    from meiteilon2.omni.train import fill_practice
    cls = processor.OmniVoiceSampleProcessor
    original = cls.__call__
    frames = 12
    voiced = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1], bool)
    pitch = np.where(voiced[:, None], 20.0, -1.0) * np.ones((frames, 4))
    codes = torch.arange(8 * frames).view(8, frames) % 1000

    def fake(self, sample):
        ids = torch.cat([torch.full((8, 3), 5), codes], 1)  # 3 text positions, then the audio
        return {"input_ids": ids.clone(), "labels": torch.full_like(ids, -100),
                "audio_mask": torch.tensor([False] * 3 + [True] * frames)}
    try:
        cls.__call__ = fake
        fill_practice(1.0, voiced_share=1.0, spot_share=0.0, voiced_grow=2)
        seen = set()
        for seed in range(30):
            random.seed(seed)
            out = cls.__call__(_Self(), {"label": {"pitch": pitch.reshape(-1).tolist()}})
            hidden = (out["input_ids"][0, 3:] == _Self.audio_mask_id).numpy()
            g = [k for k in range(3) if np.array_equal(hidden, _widen(~voiced, k))]
            assert g, hidden
            seen.add(g[0])
            lab = out["labels"][0, 3:]
            assert torch.equal(lab[torch.from_numpy(hidden)], codes[0][torch.from_numpy(hidden)])
            assert (out["input_ids"][1:, 3:] == codes[1:]).all()  # mask ratio 0: codebooks 1-7 all visible
        assert seen == {0, 1, 2}
    finally:
        cls.__call__ = original
