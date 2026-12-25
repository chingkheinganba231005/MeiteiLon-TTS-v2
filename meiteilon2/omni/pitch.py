"""Telling OmniVoice the pitch of every frame it fills in.

The rebuild (rebuild.py) keeps the first codebook of the source speech, which holds most of its melody but not the fine
pitch or exactly where the voicing ends, and the fill model guesses those (FINDINGS section 31). Here each audio-code
frame (40 ms) also gets the source's pitch in its four 10 ms steps, as one more embedding added to the frame's eight
codebook embeddings:

  * a table per 10 ms step with a row for "no pitch given", a row for "unvoiced", and pitch rows every third of a
    semitone from 55 Hz to 880 Hz (a voiced step mixes its two nearest rows, so the pitch is not rounded);
  * all rows start at zero, so a model with this added speaks exactly as it did before training.

Or (`kind="mlp"`) a small network shared by all pitches: each step's "given" and "voiced" flags, its pitch and sines and
cosines of it (periods of 2 to 32 semitones), through two layers into the frame embedding; the last layer starts at zero.
A pitch row of the table learns only from the steps near its pitch; the network learns from all of them.

Pitch comes from Praat with the speaker's range, the scorecard's tracker. In training it is the recording's own pitch;
in the rebuild it is the source speech's pitch, and the speaker prompt's own pitch for the prompt frames.
"""
from __future__ import annotations

import math

import numpy as np

FRAME_S = 0.04  # one audio-code frame: 960 samples at 24 kHz
STEPS = 4  # 10 ms pitch steps in a frame
LOW_HZ = 55.0
SPAN_ST = 48.0  # 55 Hz to 880 Hz
PER_ST = 3  # rows per semitone
ROWS = int(SPAN_ST * PER_ST) + 1


def frame_pitch(wav16: np.ndarray, n_frames: int, speaker: str | None) -> np.ndarray:
    """(n_frames, 4): the pitch of each 10 ms step of each audio-code frame, in semitones above 55 Hz; -1 = unvoiced."""
    from ..audio import _praat_f0, f0_range
    lo, hi = f0_range(speaker)
    f0, t = _praat_f0(np.asarray(wav16, np.float64), 16000, 0.01, lo, hi)
    out = np.full((n_frames, STEPS), -1.0, np.float32)
    if len(t) == 0:
        return out
    centers = (np.arange(n_frames * STEPS) + 0.5) * (FRAME_S / STEPS)
    j = np.clip(np.searchsorted(t, centers), 1, len(t) - 1)
    j = np.where(np.abs(t[j - 1] - centers) <= np.abs(t[j] - centers), j - 1, j)
    near = np.abs(t[j] - centers) <= 0.0075
    hz = np.where(near, f0[j], 0.0)
    st = np.where(hz > 0, 12 * np.log2(np.maximum(hz, 1e-6) / LOW_HZ), -1.0)
    return st.reshape(n_frames, STEPS).astype(np.float32)


def voiced_from_pitch(p: np.ndarray) -> np.ndarray:
    """A frame is voiced when at least half of its steps are (as in voicing.py)."""
    return (np.asarray(p) >= 0).sum(-1) >= STEPS // 2


PERIODS_ST = (2.0, 4.0, 8.0, 16.0, 32.0)
STEP_FEATS = 3 + 2 * len(PERIODS_ST)


def step_features(p):
    """p: (..., 4) semitones above 55 Hz, -1 unvoiced, NaN no pitch given -> (..., 4 * STEP_FEATS)."""
    import torch
    p = p.float()
    given = ~torch.isnan(p)
    voiced = given & (p >= 0)
    st = torch.where(voiced, torch.nan_to_num(p, nan=0.0).clamp(0, SPAN_ST), torch.zeros_like(p))
    v = voiced.float()
    ang = [2 * math.pi * st / period for period in PERIODS_ST]
    f = [given.float(), v, v * st / SPAN_ST] + [v * torch.sin(a) for a in ang] + [v * torch.cos(a) for a in ang]
    return torch.stack(f, -1).flatten(-2)


def pitch_mlp(hidden: int, width: int = 256):
    import torch
    from torch import nn

    class PitchMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(STEPS * STEP_FEATS, width), nn.GELU(), nn.Linear(width, hidden))
            nn.init.zeros_(self.net[2].weight)
            nn.init.zeros_(self.net[2].bias)

        def forward(self, p):
            return self.net(step_features(p).to(self.net[0].weight.dtype))

    return PitchMLP()


def pitch_module(hidden: int, kind: str = "table"):
    import torch
    from torch import nn
    if kind == "mlp":
        return pitch_mlp(hidden)
    assert kind == "table", kind

    class PitchEmbedding(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = nn.Parameter(torch.zeros(STEPS, ROWS + 2, hidden))

        def forward(self, p):
            """p: (..., 4) semitones above 55 Hz, -1 unvoiced, NaN no pitch given -> (..., hidden)."""
            p = p.float()
            none, unvoiced = torch.isnan(p), (p < 0) & ~torch.isnan(p)
            pos = torch.nan_to_num(p, nan=0.0).clamp(0, SPAN_ST) * PER_ST
            lo = pos.floor().long().clamp(max=ROWS - 1)
            hi = (lo + 1).clamp(max=ROWS - 1)
            w = (pos - lo.float()).unsqueeze(-1)
            lo, hi = lo + 2, hi + 2
            lo = torch.where(none, 0, torch.where(unvoiced, 1, lo))
            hi = torch.where(none, 0, torch.where(unvoiced, 1, hi))
            w = torch.where((none | unvoiced).unsqueeze(-1), 0.0, w)
            step = torch.arange(STEPS, device=p.device).expand_as(lo)
            e = (1 - w) * self.table[step, lo] + w * self.table[step, hi]
            return e.sum(-2)

    return PitchEmbedding()


def install(model, kind: str = "table"):
    """Give an OmniVoice model the pitch input (zero at first): `kind` "table" or "mlp". Returns the model."""
    from omnivoice.models.omnivoice import OmniVoice

    if getattr(model, "pitch_embed", None) is not None:
        return model

    class PitchOmniVoice(type(model)):
        def _prepare_embed_inputs(self, input_ids, audio_mask):
            embeds = super()._prepare_embed_inputs(input_ids, audio_mask)
            p = self._pitch_now if self._pitch_now is not None else rows_pitch(audio_mask, self.pitch_ctx)
            add = self.pitch_embed(p.to(embeds.device)).to(embeds.dtype)
            return torch.where(audio_mask.unsqueeze(-1), embeds + add, embeds)

        def forward(self, *args, pitch=None, **kwargs):
            self._pitch_now = pitch
            try:
                return super().forward(*args, **kwargs)
            finally:
                self._pitch_now = None

    import torch
    assert isinstance(model, OmniVoice)
    model.add_module("pitch_embed", pitch_module(model.audio_embeddings.embedding_dim, kind))
    model.__class__ = PitchOmniVoice
    model._pitch_now = None
    model.pitch_ctx = None
    return model


def rows_pitch(audio_mask, ctx):
    """The pitch of each position of a batch built by rebuild.py, from ctx = (prompt pitch or None, target pitch[, rows to
    leave without pitch]): a row whose audio is the prompt then the target, or the target alone, gets that pitch; other
    positions get NaN."""
    import torch
    rows, total = audio_mask.shape
    out = torch.full((rows, total, STEPS), float("nan"))
    if ctx is None:
        return out
    prompt, target = ctx[:2]
    skip = ctx[2] if len(ctx) > 2 else set()
    target = torch.as_tensor(target, dtype=torch.float32)
    both = torch.cat([torch.as_tensor(prompt, dtype=torch.float32), target]) if prompt is not None else None
    for r in range(rows):
        if r in skip:
            continue
        pos = audio_mask[r].nonzero()[:, 0].cpu()
        if len(pos) == len(target):
            out[r, pos] = target
        elif both is not None and len(pos) == len(both):
            out[r, pos] = both
    return out


def pitch_kind(model_dir) -> str | None:
    """"table", "mlp", or None for a model without the pitch input."""
    from pathlib import Path
    from safetensors import safe_open
    f = Path(model_dir) / "model.safetensors"
    with safe_open(str(f), "pt") as s:
        keys = [k for k in s.keys() if k.startswith("pitch_embed.")]
    if not keys:
        return None
    return "mlp" if any(k.startswith("pitch_embed.net.") for k in keys) else "table"


def has_pitch(model_dir) -> bool:
    return pitch_kind(model_dir) is not None


def load_pitch(model, model_dir) -> None:
    """Install the pitch input and load its trained weights from MODEL_DIR/model.safetensors."""
    from pathlib import Path
    import torch
    from safetensors import safe_open
    install(model, pitch_kind(model_dir))
    with safe_open(str(Path(model_dir) / "model.safetensors"), "pt") as s:
        state = {k.split(".", 1)[1]: s.get_tensor(k) for k in s.keys() if k.startswith("pitch_embed.")}
    model.pitch_embed.load_state_dict({k: v.to(torch.float32) for k, v in state.items()})
