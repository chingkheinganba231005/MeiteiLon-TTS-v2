"""Change the pitch of finished speech directly (Praat's overlap-add), instead of through v1's pitch plan.

v1's decoder follows its pitch plan only loosely: a change to the plan moves the voice, but it also makes the
syllables wander in slope and curve (FINDINGS 18), so a correction made in the plan arrives blurred. Changing the
pitch of the speech v1 has already made puts the change exactly where it was meant to go.

    from meiteilon2.tone.pitch_edit import edit_pitch
    y = edit_pitch(wav, 24000, times, shift_st, speaker="F")

`times` and `shift_st` describe the change as a curve (seconds, semitones); between its points the change is
interpolated, and before the first and after the last point it stays at the end values. Where the voice is silent
or unvoiced nothing changes. `expand` then scales every pitch's distance from the clip's mean pitch (1 = as is).
"""
from __future__ import annotations

import numpy as np

from ..audio import f0_range


def edit_pitch(wav: np.ndarray, sr: int, times: np.ndarray | None = None, shift_st: np.ndarray | None = None,
               speaker: str | None = None, expand: float = 1.0, time_step: float = 0.01) -> np.ndarray:
    """The same speech with its pitch moved by `shift_st` semitones (a curve over `times`, in seconds)."""
    import parselmouth
    from parselmouth.praat import call
    x = np.asarray(wav, np.float64)
    lo, hi = f0_range(speaker)
    snd = parselmouth.Sound(x, sampling_frequency=sr)
    manip = call(snd, "To Manipulation", time_step, lo, hi)
    tier = call(manip, "Extract pitch tier")
    n = call(tier, "Get number of points")
    if n == 0:
        return np.asarray(wav, np.float32).copy()
    t = np.array([call(tier, "Get time from index", i) for i in range(1, n + 1)])
    st = 12 * np.log2([call(tier, "Get value at index", i) for i in range(1, n + 1)])
    if times is not None and shift_st is not None and len(times):
        st = st + np.interp(t, np.asarray(times, float), np.asarray(shift_st, float))
    if expand != 1.0:
        st = st.mean() + expand * (st - st.mean())
    new = call("Create PitchTier", "edited", snd.xmin, snd.xmax)
    for ti, v in zip(t, st):
        call(new, "Add point", float(ti), float(2 ** (v / 12)))
    call([manip, new], "Replace pitch tier")
    y = call(manip, "Get resynthesis (overlap-add)").values[0]
    y = y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


class PitchPlan:
    """`V1TTS.pitch_editor`: how many semitones to add to each frame of a sentence's finished speech.

    Two parts, both worked out from v1's pitch plan without running the decoder again:
    * `denoise`: v1 plans its pitch with random noise; this moves the speech toward the average of `draws` other
      draws of the plan (semitones per plan unit; v1's voice moves about 3.9 semitones per unit).
    * the corrector's change (tone/melody.py's MelodyCorrector), split into `shape` (inside syllables), `level`
      (whole syllables) and `push` (the average change per tone class), each with its own weight in semitones per
      plan unit (3.4 is the corrector's own scale).
    """

    def __init__(self, corrector=None, denoise: float = 0.0, shape: float = 0.0, level: float = 0.0, push: float = 0.0,
                 draws: int = 16, seed: int = 777):
        self.corrector, self.denoise, self.draws, self.seed = corrector, denoise, draws, seed
        self.weights = {"shape": shape, "level": level, "push": push}

    def __call__(self, tts, ts, text: dict, feeds: dict, speaker: str, style: str) -> np.ndarray:
        from .melody import ST_PER_UNIT
        S, P = max(ts.n_syllables, 1), tts.meta["n_points"]
        zero = np.zeros((1, S, P), np.float32)

        def lf0(add, noise=None):
            f = {**feeds, "contours_add": np.asarray(add, np.float32).reshape(1, S, P)}
            if noise is not None:
                f["noise"] = np.asarray(noise, np.float32)
            return tts._run("prosody", f)["lf0"].reshape(-1)

        base = lf0(zero)
        shift = np.zeros_like(base)
        if self.denoise:
            rng = np.random.default_rng(self.seed)
            temp = tts.meta["sampling"]["prosody_temperature"]
            mean = np.mean([lf0(zero, rng.standard_normal((1, S, P)) * temp) for _ in range(self.draws)], 0)
            shift += self.denoise * (mean - base)
        if self.corrector is not None and any(self.weights.values()):
            parts = self.corrector.parts(tts, ts, text, feeds, speaker, style)
            for k, w in self.weights.items():
                if w:
                    shift += w * (lf0((parts[k] - parts[k].mean()) / ST_PER_UNIT) - base)
        return shift.astype(np.float32)
