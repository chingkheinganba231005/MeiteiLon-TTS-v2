"""v1's melody with OmniVoice's sound.

v1 has the better melody, OmniVoice the better sound. Here a v1 clip is written in OmniVoice's audio
codes, its first codebooks (the coarse picture: what is said, when, at which pitch) are kept, and
OmniVoice fills in the others while reading the text and hearing a real recording of the speaker.

  python -m meiteilon2.omni.rebuild MODEL benchmark/rasa40.json REFS_DIR V1_DIR OUT_DIR --keep 1 \
      [--audio_tokenizer BASE/audio_tokenizer] [--num_step 16] [--guidance 2.0] [--jobs 4] [--bf16] [--ids ...]

REFS_DIR/refs.json has a prompt per speaker ("F", "M"); a key such as "F_CONV" gives that speaker's sentences of that style
their own prompt. V1_DIR holds <id>.wav (or .mp3, .flac). The new clip keeps the timing of the old one (only silences
longer than half a second are cut, 0.1 s of silence is kept at each edge, and OmniVoice pads another 0.1 s on each side;
`--pad 0` leaves the edges as short as the recordings', but naturalness, clarity and melody match then score lower,
FINDINGS section 22; `--trail_pad 0` takes back only the pad after the speech, which they do not miss, section 33).
Finished sentences are skipped. `--keep 0` keeps only v1's length; `--every 2`
keeps v1's codes at every second frame, which leaves OmniVoice more freedom between them. `--voiced_dir DIR` keeps v1's codes
only at the frames DIR/<id>.npy marks as voiced (one bool per frame), where all of the melody is, and lets OmniVoice make
the consonants and pauses; `--voiced_grow N` widens (or, below 0, narrows) the voiced stretches by N frames on each side,
`--final_grow N` keeps v1's codes for N more frames after each voiced stretch a pause follows (`--final_gap` frames),
`--final_codes N` keeps all of v1's codes on the last N frames of such a stretch and the frame after (`--final_speakers`),
and `--voiced_speakers M` does this only for the listed voices (FINDINGS section 23: it lifts the male voice's clarity);
`--keep_quiet DB` still keeps v1's codes where its clip is more than DB below its loudest frame (pauses), so that
OmniVoice makes only the unvoiced speech sounds there, not sound in the pauses (section 35).
`--fix_spots -2` also hands OmniVoice the frames where the text disagrees with v1's first-codebook code (OmniVoice's
log-probability of the code with the text and prompt, minus without them, is below -2; widened by `--fix_grow` frames):
where v1 has probably said something other than the text (FINDINGS section 27). It costs `--fix_passes` more passes.
`--text_guidance T --prompt_guidance P` guides toward the text and toward the speaker's prompt separately (a third row
without the prompt; equal weights are the usual `--guidance`).
`--repair N` checks the new speech against its source with the scorecard's pitch tracker and re-makes, up to N times, the
frames where it leaves the source: voiced where the source is not, or more than `--repair_st` semitones away from it.
There codebooks 1-7 (and codebook 0 where OmniVoice made it) are hidden and filled again with new randomness; each
re-made stretch is kept only if it then leaves the source less. Only the source is compared, never a recording.
`--fix_far ST` finds the frames where the new speech is voiced, the source is not, and its pitch is more than ST
semitones from the source's pitch line carried across the gap (mostly octave slips, FINDINGS section 48), outside the
`--fix_spots` spots, widened by `--fix_far_grow` frames. There it puts the source's first-codebook code back where
OmniVoice made it and fills codebooks 1-7 again; a stretch is kept only if it then has fewer such frames. With
`--fix_far_codes`, a stretch the refill does not mend gets the source's own codes in all codebooks instead, if that mends it.
`--fix_far_voiced` looks where the source is voiced too, against its pitch line smoothed by a running median.
`--fix_far_both` looks where the source is voiced too, but only where the source's own pitch is on its smoothed line
(within `--fix_far_src_st`), against that pitch itself; a stretch is then kept only if its pitch also comes no further
from the source's where both are voiced.
`--fix_far_speakers M` does this only for the listed voices.
`--put_back ST` checks the same way and puts v1's own codes (all codebooks) back at the frames where the new speech leaves
the source (at least `--put_back_min` of the frame's four 10 ms pitch steps), so that there the source is played as it was;
the spots re-made by `--fix_spots` keep OmniVoice's codes.
`--unvoiced_all F` keeps all of v1's codebooks, not only the first, at the frames the source's voicing mask leaves
unvoiced (with `--unvoiced_edge`, only those next to a voiced frame), for the listed voices; the filling works around them.
`--unvoiced_bias A --code_voicing COUNTS.npz` steers the filling toward codes that real speech uses in unvoiced frames, at
the frames the source's voicing mask (`--voiced_dir`) leaves unvoiced, for every voice: A times log P(unvoiced | code) is
added to each code's score.
`--save_tokens DIR` saves each sentence's codes (before `--put_back`), and `--from_tokens DIR` takes them from there instead
of making them again, to try `--put_back` settings in minutes.
A model trained with the pitch input (train.py --pitch, omni/pitch.py) is given the source's pitch for every frame, and the
speaker prompt's own pitch for the prompt; `--no_pitch` gives it none.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from pathlib import Path


def step_sizes(total: int, times: list[float]) -> list[int]:
    """How many of `total` hidden codes to fill at each step (OmniVoice's schedule)."""
    out, rem = [], total
    for k in range(len(times) - 1):
        n = rem if k == len(times) - 2 else min(math.ceil(total * (times[k + 1] - times[k])), rem)
        out.append(n)
        rem -= n
    return out


def keep_only(codes, books: int, every: int, mask_id: int):
    """v1's codes with everything hidden except the first `books` codebooks at every `every`-th frame."""
    out = codes.clone()
    out[books:] = mask_id
    if every > 1:
        import torch
        out[:, torch.arange(codes.shape[1]) % every != 0] = mask_id
    return out


def phrase_ends(voiced, before: int, after: int, gap: int):
    """Around the end of each voiced stretch that a pause follows (at least gap unvoiced frames, or the end of the clip):
    its last `before` frames and the `after` unvoiced frames that follow, where a phrase's last syllable falls and fades,
    often in a creak the voicing mask calls unvoiced."""
    import numpy as np
    v = np.asarray(voiced, bool)
    out = np.zeros_like(v)
    ends = np.flatnonzero(v[:-1] & ~v[1:]) + 1  # first unvoiced frame after each stretch
    if len(v) and v[-1]:
        ends = np.r_[ends, len(v)]
    for e in ends:
        run = np.argmax(v[e:]) if v[e:].any() else len(v) - e
        if run >= gap or not v[e:].any():
            start = e - before
            while start < e and not v[start]:  # stay inside the stretch
                start += 1
            out[max(0, start):e + min(after, run)] = True
    return out


def final_offsets(voiced, n: int, gap: int):
    """The n frames after the end of each voiced stretch that a pause follows (see phrase_ends)."""
    return phrase_ends(voiced, 0, n, gap)


def widen(voiced, n: int):
    """Voiced stretches widened by n frames on each side (narrowed for n < 0)."""
    import numpy as np
    if n == 0:
        return voiced
    k = np.ones(2 * abs(n) + 1)
    if n > 0:
        return np.convolve(voiced.astype(float), k, "same") > 0
    return ~(np.convolve((~voiced).astype(float), k, "same") > 0)


def pitch_10ms(wav, sr: int, speaker: str | None):
    """Praat's pitch every 10 ms with the speaker's range (the scorecard's tracker): (times, F0 in Hz, 0 = unvoiced)."""
    import librosa
    import numpy as np
    from ..eval.benchmark import _f0_track
    x = np.asarray(wav, np.float32)
    if sr != 16000:
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    return _f0_track(x, speaker)


def off_source(t, f_new, f_src, n_frames: int, frame_s: float, max_st: float = 2.0):
    """Per audio-code frame: how many 10 ms pitch frames of the new speech leave the source's, i.e. are voiced where the
    source is not, or more than max_st semitones away from it (both on the same timeline)."""
    import numpy as np
    n = min(len(t), len(f_new), len(f_src))
    a, b = np.asarray(f_new[:n], float), np.asarray(f_src[:n], float)
    both = (a > 0) & (b > 0)
    st = np.zeros(n)
    st[both] = np.abs(12 * np.log2(a[both] / b[both]))
    off = ((a > 0) & (b <= 0)) | (both & (st > max_st))
    out = np.zeros(n_frames, int)
    idx = np.clip((np.asarray(t[:n]) / frame_s).astype(int), 0, n_frames - 1)
    np.add.at(out, idx[off], 1)
    return out


def far_from_line(t, f_new, f_src, n_frames: int, frame_s: float, min_st: float = 6.0, voiced: bool = False,
                  both: bool = False, src_st: float = 3.0):
    """Per audio-code frame: how many 10 ms pitch frames of the new speech are voiced where the source is not and more than
    min_st semitones from the source's pitch line (its log-pitch carried straight across the gap, held at the ends).
    With voiced, frames where the source is voiced count too, against the source's line smoothed by a running median over
    +-5 steps, so that a blip in the source itself is not taken for its line.
    With both, frames where the source is voiced count too, against the source's own pitch there, but only where that
    pitch is within src_st semitones of the smoothed line (a blip in the source is left alone)."""
    import numpy as np
    n = min(len(t), len(f_new), len(f_src))
    a, b = np.asarray(f_new[:n], float), np.asarray(f_src[:n], float)
    out = np.zeros(n_frames, int)
    vb = b > 0
    if vb.sum() < 2:
        return out
    line = np.interp(np.arange(n), np.flatnonzero(vb), np.log2(b[vb]))
    if voiced:
        from scipy.ndimage import median_filter
        line = median_filter(line, size=11, mode="nearest")
    va = a > 0
    st = np.zeros(n)
    st[va] = np.abs(12 * (np.log2(a[va]) - line[va]))
    far = va & (st > min_st) if voiced else va & ~vb & (st > min_st)
    if both and not voiced:  # where the source is voiced, line is its own log-pitch, so st is the gap to it
        from scipy.ndimage import median_filter
        on_line = vb & (np.abs(12 * (line - median_filter(line, size=11, mode="nearest"))) <= src_st)
        far |= va & on_line & (st > min_st)
    idx = np.clip((np.asarray(t[:n]) / frame_s).astype(int), 0, n_frames - 1)
    np.add.at(out, idx[far], 1)
    return out


def gap_cost(t, f_new, f_src, n_frames: int, frame_s: float, cap_st: float = 12.0):
    """Per audio-code frame: the summed squared semitone gap (capped at cap_st) between the new pitch and the source's,
    over the 10 ms frames where both are voiced."""
    import numpy as np
    n = min(len(t), len(f_new), len(f_src))
    a, b = np.asarray(f_new[:n], float), np.asarray(f_src[:n], float)
    both = (a > 0) & (b > 0)
    out = np.zeros(n_frames)
    idx = np.clip((np.asarray(t[:n]) / frame_s).astype(int), 0, n_frames - 1)
    np.add.at(out, idx[both], np.minimum(np.abs(12 * np.log2(a[both] / b[both])), cap_st) ** 2)
    return out


def stretches(mask) -> list[tuple[int, int]]:
    """(start, end) of each run of True."""
    import numpy as np
    m = np.r_[False, np.asarray(mask, bool), False].astype(int)
    d = np.flatnonzero(np.diff(m))
    return list(zip(d[::2], d[1::2]))


def guided(c_logits, u_logits, weights, mask_id: int):
    """Like OmniVoice's scoring with class temperature 0, but with a guidance weight per codebook."""
    import torch
    import torch.nn.functional as F
    c, u = F.log_softmax(c_logits, -1), F.log_softmax(u_logits, -1)
    w = torch.as_tensor(weights, dtype=c.dtype).view(1, -1, 1, 1)
    lp = torch.log_softmax(c + w * (c - u), -1)
    lp[..., mask_id] = -float("inf")
    return lp.argmax(-1), lp.max(-1)[0]


def two_rows(inputs: dict, start, mask_id: int, text_only: dict | None = None):
    """The rows OmniVoice decodes together: the text, prompt and target; with `text_only` (inputs without the prompt)
    also the text and target; and the target alone. Returns the batch, its masks, and where each row's target starts."""
    import torch
    n_books, frames = start.shape
    parts = [inputs] + ([text_only] if text_only is not None else [])
    total = inputs["input_ids"].shape[2]
    rows = len(parts) + 1
    batch = torch.full((rows, n_books, total), mask_id, dtype=torch.long)
    audio_mask = torch.zeros((rows, total), dtype=torch.bool)
    attention = torch.zeros((rows, 1, total, total), dtype=torch.bool)
    starts = []
    for r, part in enumerate(parts):
        n = part["input_ids"].shape[2]
        batch[r, :, :n] = part["input_ids"][0]
        batch[r, :, n - frames:n] = start
        audio_mask[r, :n] = part["audio_mask"][0]
        attention[r, :, :n, :n] = True
        starts.append(n - frames)
    batch[-1, :, :frames] = start
    audio_mask[-1, :frames] = True
    attention[-1, :, :frames, :frames] = True
    starts.append(0)
    for r in range(1, rows):  # padding attends only to itself
        n = starts[r] + frames
        pad = torch.arange(n, total)
        attention[r, :, pad, pad] = True
    return batch, audio_mask, attention, starts


def disagreement(model, inputs: dict, start, passes: int = 4):
    """For each first-codebook code in `start` (the other codebooks hidden): its log-probability with the text and prompt
    minus without them, the code itself hidden (`passes` passes, every passes-th frame hidden in each). Strongly negative:
    the text disagrees with the code."""
    import torch
    import torch.nn.functional as F
    mask_id, frames = model.config.audio_mask_id, start.shape[1]
    out = torch.zeros(frames)
    for k in range(passes):
        hide = torch.arange(frames) % passes == k
        part = start.clone()
        part[0, hide] = mask_id
        batch, audio_mask, attention, starts = two_rows(inputs, part, mask_id)
        logits = model(input_ids=batch, audio_mask=audio_mask, attention_mask=attention).logits.float()
        c = F.log_softmax(logits[0, 0, starts[0]:], -1)
        u = F.log_softmax(logits[1, 0, :frames], -1)
        code = start[0][:, None]
        out[hide] = (c.gather(-1, code) - u.gather(-1, code))[:, 0][hide]
    return out.numpy()


def quiet_frames(x: np.ndarray, frames: int, hop: int, below_db: float) -> np.ndarray:
    """Frames (hop samples each) whose loudness is more than below_db under the clip's loudest frame."""
    import numpy as np
    x = np.pad(np.asarray(x, np.float64), (0, max(0, frames * hop - len(x))))[: frames * hop]
    db = 10 * np.log10(np.mean(x.reshape(frames, hop) ** 2, 1) + 1e-12)
    return db < db.max() - below_db


def fill(model, inputs: dict, start, cfg, layer_guidance: list[float] | None = None,
         step_guidance: list[float] | None = None, split: tuple[dict, float, float] | None = None,
         pitch_guidance: float = 0.0, bias=None):
    """OmniVoice's iterative decoding, but from `start` (codebooks x frames, hidden codes = mask id).
    layer_guidance: one guidance weight per codebook instead of cfg.guidance_scale.
    step_guidance: one guidance weight per step (all codebooks) instead of cfg.guidance_scale.
    split: (inputs without the prompt, text weight, prompt weight): guidance toward the text and toward the prompt
    separately; equal weights w are the usual guidance w.
    pitch_guidance: with split and a pitch-trained model, also guide toward the given pitch (one more row: the first row
    without it).
    bias: with split, added to the guided log-probabilities (codebooks x frames x codes) before each choice."""
    import torch
    from omnivoice.models.omnivoice import _get_time_steps, _gumbel_sample
    mask_id, (n_books, frames) = model.config.audio_mask_id, start.shape
    assert bias is None or split is not None, "bias needs split guidance"
    batch, audio_mask, attention, starts = two_rows(inputs, start, mask_id, split[0] if split else None)
    if pitch_guidance:
        assert split is not None and getattr(model, "pitch_ctx", None) is not None, "pitch guidance needs split and pitch"
        batch, audio_mask, attention = (torch.cat([x, x[:1]]) for x in (batch, audio_mask, attention))
        starts = starts + [starts[0]]
        prompt_p, target_p = model.pitch_ctx[:2]
        model.pitch_ctx = (prompt_p, target_p, {len(starts) - 1})
    total = batch.shape[2]
    tokens = start.clone()
    layer = torch.arange(n_books).view(-1, 1)
    times = _get_time_steps(t_start=0.0, t_end=1.0, num_step=cfg.num_step, t_shift=cfg.t_shift).tolist()
    for k, n in enumerate(step_sizes(int((tokens == mask_id).sum()), times)):
        if n <= 0:
            continue
        if split is not None:
            import torch.nn.functional as F
            logits = model(input_ids=batch, audio_mask=audio_mask, attention_mask=attention).logits.float()
            rows = [F.log_softmax(logits[r:r + 1, :, s:s + frames], -1) for r, s in enumerate(starts)]
            c, t, u = rows[:3]
            lp = c + split[2] * (c - t) + split[1] * (t - u)
            if pitch_guidance:
                lp = lp + pitch_guidance * (c - rows[3])
            lp = torch.log_softmax(lp, -1)
            if bias is not None:
                lp = lp + bias[None]
            lp[..., mask_id] = -float("inf")
            pred, score = lp.argmax(-1), lp.max(-1)[0]
        elif step_guidance is not None:
            g = step_guidance[k]
            if g == 0:
                logits = model(input_ids=batch[:1], audio_mask=audio_mask[:1], attention_mask=attention[:1]).logits.float()
                pred, score = guided(logits[:, :, total - frames:], logits[:, :, total - frames:], [0.0] * n_books, mask_id)
            else:
                logits = model(input_ids=batch, audio_mask=audio_mask, attention_mask=attention).logits.float()
                pred, score = guided(logits[:1, :, total - frames:], logits[1:, :, :frames], [g] * n_books, mask_id)
        elif layer_guidance is not None:
            logits = model(input_ids=batch, audio_mask=audio_mask, attention_mask=attention).logits.float()
            pred, score = guided(logits[:1, :, total - frames:], logits[1:, :, :frames], layer_guidance, mask_id)
        elif cfg.guidance_scale == 0:  # no guidance: the pass without text and prompt is not needed
            logits = model(input_ids=batch[:1], audio_mask=audio_mask[:1], attention_mask=attention[:1]).logits.float()
            pred, score = model._predict_tokens_with_scoring(logits[:, :, total - frames:], None, cfg)
        else:
            logits = model(input_ids=batch, audio_mask=audio_mask, attention_mask=attention).logits.float()
            pred, score = model._predict_tokens_with_scoring(logits[:1, :, total - frames:], logits[1:, :, :frames], cfg)
        score = score[0] - layer * cfg.layer_penalty_factor
        if cfg.position_temperature > 0:
            score = _gumbel_sample(score, cfg.position_temperature)
        score = score.masked_fill(tokens != mask_id, -float("inf"))
        best = score.flatten().topk(n).indices
        tokens.view(-1)[best] = pred[0].flatten()[best]
        for r, s in enumerate(starts):
            batch[r, :, s:s + frames] = tokens
    if pitch_guidance:
        model.pitch_ctx = model.pitch_ctx[:2]
    return tokens


def main() -> None:
    import contextlib

    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig, _resolve_language

    from .labels import allow_free_labels, label
    from .prepare_rasa import frontend_text

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("items")
    ap.add_argument("refs_dir", type=Path)
    ap.add_argument("v1_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--keep", type=int, default=1, help="codebooks taken from v1 (0 to 7)")
    ap.add_argument("--every", type=int, default=1, help="take them only at every N-th frame (25 frames a second)")
    ap.add_argument("--audio_tokenizer")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=1, help="parallel CPU workers, one thread each")
    ap.add_argument("--num_step", type=int, default=16)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--style_labels", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="half precision, about twice as fast on a CPU with AMX")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--voiced_dir", type=Path, help="keep v1's codes only at the voiced frames marked in DIR/<id>.npy")
    ap.add_argument("--voiced_speakers", nargs="*", help="only these voices (default: all)")
    ap.add_argument("--unvoiced_all", nargs="*", default=[], help="these voices keep all of v1's codebooks at the frames the "
                    "source's voicing mask (--voiced_dir) leaves unvoiced, as context for the filling")
    ap.add_argument("--unvoiced_edge", action="store_true", help="with --unvoiced_all: only the unvoiced frames next to a voiced one")
    ap.add_argument("--voiced_grow", type=int, default=0, help="widen the voiced stretches by N frames (narrow if N < 0)")
    ap.add_argument("--final_grow", type=int, default=0, help="with --voiced_dir: also keep v1's codes for N frames after each "
                    "voiced stretch a pause follows (a phrase's fading last syllable)")
    ap.add_argument("--final_gap", type=int, default=4, help="with --final_grow or --final_codes: a pause is at least this many "
                    "unvoiced frames")
    ap.add_argument("--final_codes", type=int, default=0, help="with --voiced_dir: keep v1's codes in all codebooks on the last N "
                    "frames of each voiced stretch a pause follows, and the frame after (a phrase's falling last syllable)")
    ap.add_argument("--final_speakers", nargs="*", help="with --final_codes: only these voices (default: all)")
    ap.add_argument("--keep_quiet", type=float, default=None,
                    help="with --voiced_dir: also keep v1's codes where its clip is this many dB below its loudest frame")
    ap.add_argument("--pad", type=float, default=0.1, help="silence added at each edge, seconds (OmniVoice's default)")
    ap.add_argument("--trail_pad", type=float, default=None, help="silence after the speech instead, seconds (at most --pad)")
    ap.add_argument("--t_shift", type=float, default=0.1, help="OmniVoice's step schedule shift")
    ap.add_argument("--layer_penalty", type=float, default=5.0, help="how strongly lower codebooks are filled first")
    ap.add_argument("--position_temperature", type=float, default=5.0, help="randomness in which codes are filled first")
    ap.add_argument("--class_temperature", type=float, default=0.0, help="0: always the likeliest code")
    ap.add_argument("--layer_guidance", help="a guidance weight per codebook, e.g. 2,2,2,2,0.5,0.5,0.5,0.5 (overrides --guidance)")
    ap.add_argument("--step_guidance", help="a guidance weight per step, e.g. 2,2,2,2,2,2,2,2,0.5,... (overrides --guidance)")
    ap.add_argument("--text_guidance", type=float, help="guidance toward the text, separately from --prompt_guidance")
    ap.add_argument("--prompt_guidance", type=float, help="guidance toward the speaker's prompt (needs --text_guidance)")
    ap.add_argument("--fix_spots", type=float, help="also re-make frames where the text disagrees with v1's code below this")
    ap.add_argument("--fix_grow", type=int, default=1, help="widen those spots by N frames on each side")
    ap.add_argument("--fix_passes", type=int, default=4, help="passes used to find them")
    ap.add_argument("--repair", type=int, default=0, help="re-make the frames where the pitch leaves the source, N times")
    ap.add_argument("--repair_st", type=float, default=2.0, help="pitch farther than this from the source (semitones)")
    ap.add_argument("--fix_far", type=float, help="put the source's first codebook back where the new pitch slips this many "
                    "semitones off the source's line while the source is unvoiced, and refill the rest there")
    ap.add_argument("--fix_far_grow", type=int, default=1, help="widen those frames by N on each side")
    ap.add_argument("--fix_far_speakers", nargs="*", help="only these voices (default: all)")
    ap.add_argument("--fix_far_voiced", action="store_true", help="look where the source is voiced too, against its "
                    "line smoothed by a running median (see far_from_line)")
    ap.add_argument("--fix_far_both", action="store_true", help="look where the source is voiced and on its line too, "
                    "against its own pitch, and keep a stretch only if it comes no further from the source (see far_from_line)")
    ap.add_argument("--fix_far_src_st", type=float, default=3.0, help="with --fix_far_both: the source's pitch counts as on "
                    "its line within this many semitones of its running median")
    ap.add_argument("--fix_far_codes", action="store_true", help="where the refill does not mend a stretch, put the source's "
                    "own codes (all codebooks) there instead")
    ap.add_argument("--no_pitch", action="store_true", help="do not give a pitch-trained model the source's pitch")
    ap.add_argument("--pitch_guidance", type=float, default=0.0, help="guide toward the given pitch (needs --text_guidance)")
    ap.add_argument("--unvoiced_bias", type=float, default=0.0, help="where the source is unvoiced (--voiced_dir, every voice), "
                    "add this times log P(unvoiced | code) (--code_voicing) to every code's score while filling")
    ap.add_argument("--code_voicing", type=Path, help="counts[codebook, code, unvoiced/voiced] from real recordings (npz)")
    ap.add_argument("--put_back", type=float, help="put v1's own codes (all codebooks) back at the frames where the new speech's "
                    "pitch leaves the source's: voiced where the source is not, or more than this many semitones away")
    ap.add_argument("--put_back_min", type=int, default=2, help="at least this many of the frame's 10 ms pitch steps off")
    ap.add_argument("--save_tokens", type=Path, help="also save each sentence's codes (before --put_back) as DIR/<id>.pt")
    ap.add_argument("--from_tokens", type=Path, help="take the codes from DIR/<id>.pt (--save_tokens) instead of making them")
    a = ap.parse_args()

    torch.set_num_threads(1 if a.jobs > 1 else a.threads)
    model_dir = Path(a.model)
    tok_dir = model_dir / "audio_tokenizer"
    if not tok_dir.exists() and a.audio_tokenizer:
        tok_dir.symlink_to(Path(a.audio_tokenizer).resolve(), target_is_directory=True)
    model = OmniVoice.from_pretrained(str(model_dir), device_map="cpu", dtype=torch.float32)
    model.eval()
    from .pitch import frame_pitch, has_pitch, load_pitch
    use_pitch = has_pitch(model_dir)
    if use_pitch:
        load_pitch(model, model_dir)
    use_pitch = use_pitch and not a.no_pitch
    prompt_pitch = {}
    if a.style_labels:
        allow_free_labels()
    refs = json.loads((a.refs_dir / "refs.json").read_text(encoding="utf-8"))
    prompts = {spk: model.create_voice_clone_prompt(ref_audio=str(a.refs_dir / r["wav"]), ref_text=r["text"])
               for spk, r in refs.items()}
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    source = {p.stem: p for p in sorted(a.v1_dir.iterdir()) if p.suffix in (".wav", ".mp3", ".flac")}
    todo = [it for it in items if it["id"] in source and not (a.out / f"{it['id']}.wav").exists()
            and (not a.ids or it["id"] in set(a.ids))]
    cfg = OmniVoiceGenerationConfig(num_step=a.num_step, guidance_scale=a.guidance, pad_duration=a.pad, t_shift=a.t_shift,
                                    layer_penalty_factor=a.layer_penalty, position_temperature=a.position_temperature,
                                    class_temperature=a.class_temperature)
    sr, hop = model.sampling_rate, model.audio_tokenizer.config.hop_length
    layer_w = [float(v) for v in a.layer_guidance.split(",")] if a.layer_guidance else None
    if layer_w is not None and len(layer_w) != model.config.num_audio_codebook:
        ap.error(f"--layer_guidance needs {model.config.num_audio_codebook} weights")
    step_w = [float(v) for v in a.step_guidance.split(",")] if a.step_guidance else None
    if step_w is not None and (len(step_w) != a.num_step or layer_w is not None):
        ap.error(f"--step_guidance needs {a.num_step} weights, and goes without --layer_guidance")
    if (step_w or layer_w) and a.class_temperature > 0:
        ap.error("--step_guidance and --layer_guidance need --class_temperature 0")
    if (a.final_codes or a.final_grow) and not a.voiced_dir:
        ap.error("--final_codes and --final_grow need --voiced_dir")
    if a.unvoiced_all and not a.voiced_dir:
        ap.error("--unvoiced_all needs --voiced_dir")
    if a.unvoiced_bias and not (a.voiced_dir and a.code_voicing and a.text_guidance is not None):
        ap.error("--unvoiced_bias needs --voiced_dir, --code_voicing and --text_guidance")
    log_unvoiced = None
    if a.unvoiced_bias:
        cnt = np.load(a.code_voicing)["counts"].astype(np.float64)
        log_unvoiced = torch.from_numpy(np.log((cnt[..., 0] + 1) / (cnt.sum(-1) + 2))).float()  # codebooks x codes
    if (a.text_guidance is None) != (a.prompt_guidance is None) or (a.text_guidance is not None and (step_w or layer_w or a.class_temperature > 0)):
        ap.error("--text_guidance and --prompt_guidance go together, with --class_temperature 0 and no other guidance option")

    def decode_raw(tokens):
        return model.audio_tokenizer.decode(tokens.unsqueeze(0)).audio_values[0, 0].float().cpu().numpy()

    def repair(tokens, start, x, it, inputs, split, half):
        """Re-make the stretches where the new speech's pitch leaves the source's (see --repair)."""
        mask_id, frames = model.config.audio_mask_id, tokens.shape[1]
        made0 = start[0] == mask_id  # first-codebook codes OmniVoice made itself
        _, f_src = pitch_10ms(x, sr, it["speaker"])
        t, f = pitch_10ms(decode_raw(tokens), sr, it["speaker"])
        off = off_source(t, f, f_src, frames, hop / sr, a.repair_st)
        first = int(off.sum())
        base = a.seed + zlib.crc32(it["id"].encode())
        for k in range(a.repair):
            bad = off > 0
            if not bad.any():
                break
            trial = tokens.clone()
            b = torch.from_numpy(bad)
            trial[1:, b] = mask_id
            trial[0, b & made0] = mask_id
            torch.manual_seed(base + 7919 * (k + 1))
            with half:
                new = fill(model, inputs, trial, cfg, layer_w, step_w, split)
            t2, f2 = pitch_10ms(decode_raw(new), sr, it["speaker"])
            off2 = off_source(t2, f2, f_src, frames, hop / sr, a.repair_st)
            for s0, e0 in stretches(bad):
                if off2[s0:e0].sum() < off[s0:e0].sum():
                    tokens[:, s0:e0] = new[:, s0:e0]
            t, f = pitch_10ms(decode_raw(tokens), sr, it["speaker"])
            off = off_source(t, f, f_src, frames, hop / sr, a.repair_st)
        return tokens, f"; pitch off the source in {first} -> {int(off.sum())} frames of 10 ms"

    def fix_far(tokens, start, full, spot, x, it, inputs, split, half):
        """Mend the frames where the new pitch slips far while the source is unvoiced (see --fix_far)."""
        mask_id, frames = model.config.audio_mask_id, tokens.shape[1]
        made0 = (start[0] == mask_id).numpy()
        _, f_src = pitch_10ms(x, sr, it["speaker"])
        t, f = pitch_10ms(decode_raw(tokens), sr, it["speaker"])
        far = far_from_line(t, f, f_src, frames, hop / sr, a.fix_far, a.fix_far_voiced, a.fix_far_both, a.fix_far_src_st)
        bad = widen(far > 0, a.fix_far_grow)
        if spot is not None:  # the spots re-made for the text keep OmniVoice's codes
            bad &= ~spot
        bad &= ~(start[1:] != mask_id).all(0).numpy()  # frames given in all codebooks (--final_codes) stay as given
        if not bad.any():
            return tokens, ""
        b = torch.from_numpy(bad)
        trial = tokens.clone()
        trial[0, torch.from_numpy(bad & made0)] = full[0, torch.from_numpy(bad & made0)]
        trial[1:, b] = mask_id
        torch.manual_seed(a.seed + zlib.crc32(it["id"].encode()) + 104729)
        with half:
            new = fill(model, inputs, trial, cfg, layer_w, step_w, split, a.pitch_guidance if use_pitch else 0.0)
        t2, f2 = pitch_10ms(decode_raw(new), sr, it["speaker"])
        far2 = far_from_line(t2, f2, f_src, frames, hop / sr, a.fix_far, a.fix_far_voiced, a.fix_far_both, a.fix_far_src_st)
        far3 = None
        if a.fix_far_codes:
            src = tokens.clone()
            src[:, b] = full[:, b]
            t3, f3 = pitch_10ms(decode_raw(src), sr, it["speaker"])
            far3 = far_from_line(t3, f3, f_src, frames, hop / sr, a.fix_far, a.fix_far_voiced, a.fix_far_both, a.fix_far_src_st)
        out, refilled, put = tokens.clone(), 0, 0
        g = g2 = g3 = None
        if a.fix_far_both:  # also no further from the source's pitch where both are voiced
            g, g2 = gap_cost(t, f, f_src, frames, hop / sr), gap_cost(t2, f2, f_src, frames, hop / sr)
            g3 = gap_cost(t3, f3, f_src, frames, hop / sr) if far3 is not None else None
        for s0, e0 in stretches(bad):
            lo, hi = max(0, s0 - 1), min(frames, e0 + 1)  # the slip can sit just beside the frames changed
            if far2[lo:hi].sum() < far[lo:hi].sum() and (g is None or g2[lo:hi].sum() <= g[lo:hi].sum()):
                out[:, s0:e0] = new[:, s0:e0]
                refilled += e0 - s0
            elif far3 is not None and far3[lo:hi].sum() < far[lo:hi].sum() and (g is None or g3[lo:hi].sum() <= g[lo:hi].sum()):
                out[:, s0:e0] = full[:, s0:e0]
                put += e0 - s0
        return out, (f"; far pitch in {int((far > 0).sum())} frames: refilled {refilled}"
                     + (f", source codes {put}" if a.fix_far_codes else "") + f" of {int(bad.sum())}")

    def pitch_of(wav, n_frames: int, speaker: str):
        x16 = librosa.resample(np.asarray(wav, np.float32), orig_sr=sr, target_sr=16000)
        return frame_pitch(x16, n_frames, speaker)

    def rebuild(part: list[dict]) -> None:
        for it in part:
            if (a.out / f"{it['id']}.wav").exists():  # made meanwhile by another run into the same folder
                continue
            torch.manual_seed(a.seed + zlib.crc32(it["id"].encode()))
            t0 = time.time()
            x, _ = librosa.load(source[it["id"]], sr=sr)
            x = x[: len(x) // hop * hop]
            rms = float(np.sqrt(np.mean(x ** 2)))
            if 0 < rms < 0.1:  # the loudness OmniVoice gives its voice prompts
                x = x * 0.1 / rms
            half = torch.autocast("cpu", dtype=torch.bfloat16) if a.bf16 else contextlib.nullcontext()
            with torch.inference_mode():
                full = model.audio_tokenizer.encode(torch.from_numpy(x)[None, None]).audio_codes[0].long()
                first = keep_only(full, 1, 1, model.config.audio_mask_id)
                codes = keep_only(full, a.keep, a.every, model.config.audio_mask_id)
                if a.voiced_dir and (not a.voiced_speakers or it["speaker"] in a.voiced_speakers):
                    v = np.load(a.voiced_dir / f"{it['id']}.npy").astype(bool)
                    v = widen(np.pad(v, (0, max(0, codes.shape[1] - len(v))))[: codes.shape[1]], a.voiced_grow)
                    if a.final_grow:
                        v = v | final_offsets(v, a.final_grow, a.final_gap)
                    if a.keep_quiet is not None:
                        v = v | quiet_frames(x, codes.shape[1], hop, a.keep_quiet)
                    codes[:, torch.from_numpy(~v)] = model.config.audio_mask_id
                if a.final_codes and (not a.final_speakers or it["speaker"] in a.final_speakers):
                    v = np.load(a.voiced_dir / f"{it['id']}.npy").astype(bool)
                    v = np.pad(v, (0, max(0, codes.shape[1] - len(v))))[: codes.shape[1]]
                    hold = torch.from_numpy(phrase_ends(v, a.final_codes, 1, a.final_gap))
                    codes[:, hold] = full[:, hold]
                if it["speaker"] in a.unvoiced_all:
                    v = np.load(a.voiced_dir / f"{it['id']}.npy").astype(bool)
                    v = np.pad(v, (0, max(0, codes.shape[1] - len(v))))[: codes.shape[1]]
                    hold = ~v
                    if a.unvoiced_edge:
                        near = np.zeros_like(v)
                        near[1:] |= v[:-1]
                        near[:-1] |= v[1:]
                        hold &= near
                    codes[:, torch.from_numpy(hold)] = full[:, torch.from_numpy(hold)]
                key = f'{it["speaker"]}_{(it.get("style") or "").upper()}'
                key = key if key in prompts else it["speaker"]
                p = prompts[key]
                if use_pitch:
                    if key not in prompt_pitch:  # the prompt as its codes say it, so the frames line up exactly
                        prompt_pitch[key] = pitch_of(decode_raw(p.ref_audio_tokens), p.ref_audio_tokens.shape[1], key[0])
                    model.pitch_ctx = (prompt_pitch[key], pitch_of(x, codes.shape[1], it["speaker"]))
                inputs = model._prepare_inference_inputs(
                    frontend_text(it["text"]), codes.shape[1], p.ref_text, p.ref_audio_tokens, _resolve_language("mni"),
                    label(it["speaker"], it.get("style")) if a.style_labels else None, cfg.denoise)
                split = None
                if a.text_guidance is not None:
                    alone = model._prepare_inference_inputs(
                        frontend_text(it["text"]), codes.shape[1], None, None, _resolve_language("mni"),
                        label(it["speaker"], it.get("style")) if a.style_labels else None, cfg.denoise)
                    split = (alone, a.text_guidance, a.prompt_guidance)
                spot, saved = None, None
                if a.from_tokens:
                    saved = torch.load(a.from_tokens / f"{it['id']}.pt")
                    if not isinstance(saved, dict):  # saved by an older version: codes only
                        saved = {"tokens": saved}
                    if saved.get("spots") is not None:
                        spot = saved["spots"].numpy()
                if a.fix_spots is not None and spot is None and (not a.from_tokens or a.put_back is not None):
                    with half:
                        d = disagreement(model, inputs, first, a.fix_passes)
                    spot = widen(d < a.fix_spots, a.fix_grow)
                    codes[:, torch.from_numpy(spot)] = model.config.audio_mask_id
                note = ""
                if a.from_tokens:
                    tokens = saved["tokens"]
                    assert tokens.shape == full.shape, f"{it['id']}: saved codes {tuple(tokens.shape)}, source {tuple(full.shape)}"
                else:
                    bias = None
                    if a.unvoiced_bias:
                        v = np.load(a.voiced_dir / f"{it['id']}.npy").astype(bool)
                        v = np.pad(v, (0, max(0, codes.shape[1] - len(v))))[: codes.shape[1]]
                        bias = torch.zeros(codes.shape[0], codes.shape[1], log_unvoiced.shape[1])
                        bias[:, torch.from_numpy(~v), :] = a.unvoiced_bias * log_unvoiced[:, None, :]
                    with half:
                        tokens = fill(model, inputs, codes, cfg, layer_w, step_w, split, a.pitch_guidance if use_pitch else 0.0,
                                      bias)
                    if a.repair:
                        tokens, note = repair(tokens, codes, x, it, inputs, split, half)
                    if a.fix_far is not None and (not a.fix_far_speakers or it["speaker"] in a.fix_far_speakers):
                        tokens, n2 = fix_far(tokens, codes, full, spot, x, it, inputs, split, half)
                        note += n2
                if a.save_tokens:
                    a.save_tokens.mkdir(parents=True, exist_ok=True)
                    torch.save({"tokens": tokens.clone(), "spots": None if spot is None else torch.from_numpy(spot)},
                               a.save_tokens / f"{it['id']}.pt")
                if a.put_back is not None:
                    _, f_src = pitch_10ms(x, sr, it["speaker"])
                    t, f = pitch_10ms(decode_raw(tokens), sr, it["speaker"])
                    bad = off_source(t, f, f_src, tokens.shape[1], hop / sr, a.put_back) >= a.put_back_min
                    if spot is not None:  # the spots re-made for the text keep OmniVoice's codes
                        bad &= ~spot
                    bad = torch.from_numpy(bad)
                    tokens = tokens.clone()
                    tokens[:, bad] = full[:, bad]
                    note += f"; v1's codes put back at {int(bad.sum())} of {tokens.shape[1]} frames"
                wav = model._decode_and_post_process(tokens, p.ref_rms, cfg)
                if a.trail_pad is not None and a.trail_pad < a.pad:  # the pad is exact zeros: cut part of it back
                    wav = np.asarray(wav, np.float32).reshape(-1)
                    cut = int(round((a.pad - a.trail_pad) * sr))
                    assert not np.any(wav[-cut:]), "the end of the clip is not OmniVoice's silent pad"
                    wav = wav[:-cut]
            path = a.out / f"{it['id']}.wav"
            tmp = path.with_name(path.stem + ".part.wav")
            sf.write(tmp, np.asarray(wav, np.float32), sr)
            tmp.replace(path)
            print(f"{it['id']} {len(wav) / sr:.1f} s in {time.time() - t0:.1f} s{note}", flush=True)

    if a.jobs <= 1:
        rebuild(todo)
        return
    import multiprocessing as mp
    todo.sort(key=lambda it: -len(it["text"]))
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=rebuild, args=(todo[k:: a.jobs],)) for k in range(a.jobs)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise SystemExit(f"a worker failed: exit codes {[p.exitcode for p in procs]}")


if __name__ == "__main__":
    main()
