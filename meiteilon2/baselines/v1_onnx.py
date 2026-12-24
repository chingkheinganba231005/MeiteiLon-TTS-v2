"""MeiteiLon TTS v1, as released: the four ONNX graphs of `Chingkheinganba/meiteilon-tts-web`
(the polished model, used by the web demo and the phone apps), run with ONNX Runtime on a CPU.

    python -m meiteilon2.baselines.v1_onnx --items benchmark/flores_mni.json --out bench/v1/flores

This is a line-for-line port of v1's web/engine.js:
- text.onnx gives token durations, phrase-aware states and pauses;
- prosody.onnx gives syllable contours and the decoder's conditions;
- flow.onnx is called once per Euler step of the mel decoder;
- vocoder.onnx is BigVGAN-v2.

Long text is split into sentences as v1 does (`split_sentences`), with v1's pauses between them. The
sampling settings are the ones tuned for this model (meta.json): temperature 0.8, guidance 1.5,
32 steps. Noise comes from numpy, seeded per text, so a run can be repeated exactly.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from ..frontend.normalize import Chunk, NormalizedText, normalize_text
from ..frontend.tokenizer import Tokenizer

REPO = "Chingkheinganba/meiteilon-tts-web"
GRAPHS = ("text", "prosody", "flow", "vocoder")
TOKEN_KEYS = ("sym", "role", "sylpos", "tone_mark", "syl_idx", "word_idx")
SENTENCE_PAUSE = {"major": 0.30, "question": 0.35, "exclaim": 0.35}
MINOR_SPLIT_PAUSE = 0.15
MAX_WORDS = 30


def split_sentences(norm: NormalizedText, max_words: int = MAX_WORDS) -> list[tuple[NormalizedText, float]]:
    """v1's splitter: sentences at sentence-final punctuation, very long ones at commas -> [(part, pause s)]."""
    sentences, cur = [], []
    for ch in norm.chunks:
        cur.append(ch)
        if ch.kind == "break" and ch.text in SENTENCE_PAUSE:
            sentences.append(cur)
            cur = []
    if any(c.kind == "word" for c in cur):
        sentences.append(cur + [Chunk("break", "major")])
    out = []
    for sent in sentences:
        pause = SENTENCE_PAUSE.get(sent[-1].text, 0.3) if sent[-1].kind == "break" else 0.3
        parts, n_words = [[]], 0
        for ch in sent:
            parts[-1].append(ch)
            n_words += ch.kind == "word"
            if ch.kind == "break" and ch.text == "minor" and n_words >= max_words:
                parts.append([])
                n_words = 0
        parts = [p for p in parts if any(c.kind == "word" for c in p)]
        for j, p in enumerate(parts):
            out.append((NormalizedText(p, Counter()), pause if j == len(parts) - 1 else MINOR_SPLIT_PAUSE))
    return out


def phrase_line(contour: np.ndarray, ts, dur: np.ndarray) -> np.ndarray:
    """Each syllable's value on its phrase's straight line through the syllable means of `contour` [n, P], against
    time (token durations `dur`), minus the line's mean over the sentence: the part of the melody that the tone
    features (tone.features.contour_features) take out before they measure heights and shapes."""
    n = len(contour)
    syl = ts.syl_idx[:len(dur)]
    end = np.cumsum(dur)
    start = end - dur
    centre = np.array([(start[syl == i].min() + end[syl == i].max()) / 2 if (syl == i).any() else 0.0 for i in range(n)])
    phrase = np.cumsum([0] + [int(x.phrase_final) for x in ts.syllables[:n - 1]])
    mean = contour.mean(1).astype(np.float64)
    line = np.zeros(n)
    for p in np.unique(phrase):
        sel = phrase == p
        if sel.sum() >= 3 and np.ptp(centre[sel]) > 1e-3:
            a, b = np.polyfit(centre[sel], mean[sel], 1)
            line[sel] = a * centre[sel] + b
        else:
            line[sel] = mean[sel].mean()
    return line - line.mean()


class V1TTS:
    # Optional: TokenSequence -> per-syllable tone classes (-1 = the model's own choice). Used only with a
    # prosody graph that has a `tones_in` input.
    tone_source = None
    # Optional: (this object, TokenSequence, v1's text output, the prosody graph's inputs, speaker, style) -> what to
    # add to the pitch plan [S, P]. Used only with a prosody graph that has a `contours_add` input
    # (baselines/v1_graph.py); tone/melody.py's MelodyCorrector is one.
    melody_source = None
    # Scale the (corrected) pitch plan around its mean (1 = as is). With imperfect correlation a slightly narrower plan
    # lands closer to the speaker's pitch (FINDINGS section 28). Needs a prosody graph with a `contours_add` input.
    plan_range = 1.0
    # Scale only the phrase line of the plan (each phrase's straight line through its syllable means: the slow part the tone
    # features take out) around its mean; the syllables' heights and shapes around the line stay (FINDINGS section 29).
    plan_trend = 1.0
    # Draw this many pitch plans (each with the correction and the scaling above) and speak the one closest to their mean
    # shape (each plan's own mean removed): the most typical of the draws. 1 = a single draw, as v1 does.
    plan_draws = 1
    # How the draws above become one plan: "typical" speaks the most typical draw; "mean" speaks their average (each syllable
    # point averaged over the draws), its spread around its mean scaled back to the draws' average spread times
    # plan_mean_width (averaging alone flattens it).
    plan_combine = "typical"
    plan_mean_width = 1.0
    # v1's speaking rate: durations are multiplied by this (1 = v1's own timing; 0.99 = 1 % faster).
    length_scale = 1.0
    # Or per speaker and style group, from v1_rate.py: {"F reading": v1's length over the speaker's, ...}; durations are
    # then divided by the item's ratio, so v1 takes as long as the speaker.
    rate: dict | None = None
    # Decode this many mel draws of the same plan (the first is the one a single draw gives, for every sentence) and keep the one
    # `pick_draw(wavs, sample_rate) -> index` chooses; without pick_draw the first is kept and all are left in
    # `last["draws"]` (FINDINGS section 37).
    decoder_draws = 1
    pick_draw = None
    # Optional: (this object, TokenSequence, v1's text output, the prosody graph's inputs, speaker, style) -> semitones to add
    # to each frame of the sentence's finished speech, applied after the vocoder by Praat's overlap-add (tone/pitch_edit.py;
    # its PitchPlan is one). `pitch_expand` then scales the clip's pitch around its mean (1 = as is).
    pitch_editor = None
    pitch_expand = 1.0

    def __init__(self, source: str = REPO, threads: int = 4):
        import onnxruntime as ort
        folder = Path(source)
        if not folder.is_dir():
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(source, allow_patterns=["*.onnx", "meta.json"]))
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = {g: ort.InferenceSession(str(folder / f"{g}.onnx"), so, providers=["CPUExecutionProvider"])
                     for g in GRAPHS}
        self.tok = Tokenizer("parser")
        if list(self.tok.symbols) != list(self.meta["symbols"]):
            raise RuntimeError("tokenizer symbols differ from the model's")
        self.sample_rate = self.meta["sample_rate"]
        self.mean = np.asarray(self.meta["mel_mean"], np.float32)[:, None]
        self.std = np.asarray(self.meta["mel_std"], np.float32)[:, None]

    def _run(self, g: str, feeds: dict) -> dict:
        s = self.sess[g]
        names = [o.name for o in s.get_outputs()]
        return dict(zip(names, s.run(None, {i.name: feeds[i.name] for i in s.get_inputs()})))

    def _index(self, options: list[str], name: str) -> int:
        up = [o.upper() for o in options]
        if name.upper() not in up:
            raise ValueError(f"unknown choice {name}; choose from {options}")
        return up.index(name.upper())

    def read(self, ts, spk: int, sty: int) -> tuple[dict, dict]:
        """v1's text output for one sentence, and the inputs of its prosody graph except the noise."""
        N = len(ts)
        feeds = {k: getattr(ts, k)[None].astype(np.int64) for k in TOKEN_KEYS}
        feeds.update(speaker=np.array([spk], np.int64), style=np.array([sty], np.int64),
                     length_scale=np.array([getattr(self, "_length", self.length_scale)], np.float32))
        text = self._run("text", feeds)
        dur = np.rint(text["durations"].reshape(-1)[:N]).astype(np.int64)
        idx = np.repeat(np.arange(N), dur)
        return text, {"hp": text["hp"], "mu_x": text["mu_x"], "g": text["g"], "role": feeds["role"],
                      "syl_idx": feeds["syl_idx"], "durations": text["durations"],
                      "frame_token": idx.astype(np.int64), "frames": np.arange(len(idx), dtype=np.float32)}

    def sentence(self, norm: NormalizedText, spk: int, sty: int, rng: np.random.Generator, n_steps: int) -> np.ndarray:
        s = self.meta["sampling"]
        ts = self.tok(norm)
        text, pfeeds = self.read(ts, spk, sty)
        dur = np.bincount(pfeeds["frame_token"], minlength=len(ts))
        T = len(pfeeds["frames"])
        S, P = max(ts.n_syllables, 1), self.meta["n_points"]
        if any(i.name == "tones_in" for i in self.sess["prosody"].get_inputs()):
            forced = np.full(S, -1, np.int64)
            if self.tone_source is not None and ts.n_syllables:
                forced[:ts.n_syllables] = self.tone_source(ts)
            pfeeds["tones_in"] = forced[None]

        def plan(noise):
            f = dict(pfeeds, noise=noise)
            if any(i.name == "contours_add" for i in self.sess["prosody"].get_inputs()):
                f["contours_add"] = np.zeros((1, S, P), np.float32)
                if self.melody_source is not None and ts.n_syllables:
                    add = self.melody_source(self, ts, text, f, self.meta["speakers"][spk], self.meta["styles"][sty])
                    f["contours_add"] = np.asarray(add, np.float32).reshape(1, S, P)
                if (self.plan_range != 1.0 or self.plan_trend != 1.0) and ts.n_syllables:
                    c = self._run("prosody", f)["contours"].reshape(S, P)
                    change = (self.plan_range - 1) * (c - c.mean())
                    if self.plan_trend != 1.0:
                        n = ts.n_syllables
                        change[:n] += self.plan_range * (self.plan_trend - 1) * phrase_line(c[:n], ts, dur)[:, None]
                    f["contours_add"] = (f["contours_add"] + change[None]).astype(np.float32)
            return f

        draws = [plan((rng.standard_normal((1, S, P)) * s["prosody_temperature"]).astype(np.float32))
                 for _ in range(max(1, self.plan_draws))]
        if len(draws) > 1 and ts.n_syllables and self.plan_combine == "mean":
            n = ts.n_syllables
            plans = np.stack([self._run("prosody", f)["contours"].reshape(S, P)[:n] for f in draws])
            avg = plans.mean(0)
            spread = np.mean([np.std(c - c.mean()) for c in plans])
            dev = avg - avg.mean()
            target = avg.mean() + dev * (self.plan_mean_width * spread / max(float(np.std(dev)), 1e-6))
            pfeeds = dict(draws[0])
            add = np.array(pfeeds["contours_add"], np.float32).reshape(S, P)
            add[:n] += target - plans[0]
            pfeeds["contours_add"] = add[None].astype(np.float32)
        elif len(draws) > 1 and ts.n_syllables:
            n = ts.n_syllables
            shapes = np.stack([self._run("prosody", f)["contours"].reshape(S, P)[:n] for f in draws])
            shapes = shapes - shapes.mean(axis=(1, 2), keepdims=True)
            pfeeds = draws[int(np.argmin(((shapes - shapes.mean(0)) ** 2).sum(axis=(1, 2))))]
        else:
            pfeeds = draws[0]
        shift = None
        if self.pitch_editor is not None and ts.n_syllables:
            if "contours_add" not in pfeeds:
                raise ValueError("pitch_editor needs a model folder made by meiteilon2.baselines.v1_graph")
            shift = np.asarray(self.pitch_editor(self, ts, text, pfeeds, self.meta["speakers"][spk], self.meta["styles"][sty]),
                               np.float32)
        pros = self._run("prosody", pfeeds)
        M = self.meta["n_mels"]
        u = np.linspace(0, 1, n_steps + 1, dtype=np.float32)
        sway = s.get("sway") or 0.0
        if sway:
            u = u + sway * (np.cos(0.5 * np.pi * u) - 1 + u)
        w = np.array([s["guidance"]], np.float32)
        wavs = []
        for d in range(max(1, self.decoder_draws)):
            # the first draw comes from rng as with a single draw; the others from streams jumped ahead of it, so rng (and
            # with it every later sentence of the text) goes on exactly as with a single draw
            g = rng if d == 0 else np.random.Generator(rng.bit_generator.jumped(d))
            x = (g.standard_normal((1, M, T)) * s["temperature"]).astype(np.float32)
            for i in range(n_steps):
                x = self._run("flow", {"x": x, "mu": pros["mu_y"], "c": pros["c"], "g": pros["g_dec"],
                                       "t": u[i:i + 1], "dt": (u[i + 1:i + 2] - u[i:i + 1]), "w": w})["x_next"]
            mel = x[0] * self.std + self.mean
            wavs.append(self._run("vocoder", {"mel": mel[None].astype(np.float32)})["wav"].reshape(-1))
        # what the model planned, for diagnostics: frames of hop_length samples
        self.last = {"durations": dur, "syl_idx": ts.syl_idx, "role": ts.role, "tones": pros.get("tones_used", pros["tones"]).reshape(-1),
                     "model_tones": pros["tones"].reshape(-1),
                     "contours": pros["contours"].reshape(-1, P), "lf0": pros["lf0"].reshape(-1),
                     "n_syl": ts.n_syllables, "shift_st": shift, "draws": wavs if len(wavs) > 1 else None}
        k = int(self.pick_draw(wavs, self.sample_rate)) if self.pick_draw is not None and len(wavs) > 1 else 0
        return wavs[k]

    def __call__(self, text: str, speaker: str = "F", style: str = "NEWS", seed: int | None = None,
                 n_steps: int | None = None) -> tuple[np.ndarray, int]:
        s = self.meta["sampling"]
        rng = np.random.default_rng(s["seed"] if seed is None else seed)
        n_steps = n_steps or s["n_steps"]
        spk, sty = self._index(self.meta["speakers"], speaker), self._index(self.meta["styles"], style)
        self._length = self.length_scale
        if self.rate:
            from .v1_rate import group
            self._length = self.length_scale / self.rate[f"{speaker.upper()} {group(style)}"]
        parts, self.trace, offset = [], [], 0
        sents = split_sentences(normalize_text(text))
        if not sents:
            raise ValueError("no Meitei Mayek words in the text")
        for k, (sent, pause) in enumerate(sents):
            parts.append(self.sentence(sent, spk, sty, rng, n_steps))
            self.trace.append({**self.last, "offset": offset})
            offset += len(parts[-1])
            if k < len(sents) - 1:
                parts.append(np.zeros(int(pause * self.sample_rate), np.float32))
                offset += len(parts[-1])
        wav = np.concatenate(parts).astype(np.float32)
        if any(t["shift_st"] is not None for t in self.trace) or self.pitch_expand != 1.0:
            from ..tone.pitch_edit import edit_pitch
            hop, times, shift = self.meta["hop_length"], [], []
            for t in self.trace:
                if t["shift_st"] is not None:
                    times.append((t["offset"] + (np.arange(len(t["shift_st"])) + 0.5) * hop) / self.sample_rate)
                    shift.append(t["shift_st"])
            wav = edit_pitch(wav, self.sample_rate, np.concatenate(times) if times else None,
                             np.concatenate(shift) if shift else None, speaker, expand=self.pitch_expand)
        return wav, self.sample_rate


def main() -> None:
    import soundfile as sf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True, help="JSON list of {id, text, speaker?, style?}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None, help="decoder steps (default: the tuned 32)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--source", default=REPO, help="model folder, e.g. one made by baselines/v1_graph.py")
    ap.add_argument("--melody", help="assets/melody.pt: correct the pitch plan (needs a --source from v1_graph)")
    ap.add_argument("--tone_shift", type=float, default=0.0, help="with --melody: 1 takes out its average push per tone class")
    ap.add_argument("--melody_strength", type=float, default=1.0, help="with --melody: scales the rest of the change")
    ap.add_argument("--melody_height", type=float, default=1.0, help="with --melody: scales its moves of whole syllables")
    ap.add_argument("--pitch_edit", metavar="DENOISE,SHAPE,LEVEL,PUSH", help="with --melody: change the finished speech's pitch "
                    "directly (tone/pitch_edit.py's PitchPlan weights) instead of through the decoder")
    ap.add_argument("--pitch_expand", type=float, default=1.0, help="scale the pitch around each clip's mean, after the change")
    ap.add_argument("--plan_range", type=float, default=1.0, help="scale the pitch plan around its mean (needs a --source from "
                    "v1_graph); 0.95 with --melody is the TTS v2 setting")
    ap.add_argument("--plan_trend", type=float, default=1.0, help="scale only the plan's phrase line (needs a --source from v1_graph)")
    a = ap.parse_args()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))
    items = items[: a.max] if a.max else items
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tts = V1TTS(a.source, threads=a.threads)
    if a.melody:
        from ..tone.melody import MelodyCorrector
        if not any(i.name == "contours_add" for i in tts.sess["prosody"].get_inputs()):
            ap.error("--melody needs a --source made by meiteilon2.baselines.v1_graph")
        corrector = MelodyCorrector(a.melody, strength=a.melody_strength, tone_shift=a.tone_shift, height=a.melody_height)
        if a.pitch_edit:
            from ..tone.pitch_edit import PitchPlan
            dn, sh, lv, pu = (float(v) for v in a.pitch_edit.split(","))
            tts.pitch_editor = PitchPlan(corrector, denoise=dn, shape=sh, level=lv, push=pu)
        else:
            tts.melody_source = corrector
    tts.pitch_expand = a.pitch_expand
    if (a.plan_range != 1.0 or a.plan_trend != 1.0) and not any(i.name == "contours_add" for i in tts.sess["prosody"].get_inputs()):
        ap.error("--plan_range and --plan_trend need a --source made by meiteilon2.baselines.v1_graph")
    tts.plan_range, tts.plan_trend = a.plan_range, a.plan_trend
    styles = {s.upper() for s in tts.meta["styles"]}
    for k, it in enumerate(items):
        path = out / f"{it['id']}.wav"
        if path.exists():
            continue
        t0 = time.time()
        style = it.get("style") if str(it.get("style", "")).upper() in styles else "NEWS"
        wav, sr = tts(it["text"], speaker=it.get("speaker", "F"), style=style, seed=1234 + k, n_steps=a.steps)
        sf.write(path, wav, sr, subtype="PCM_16")
        print(f"{it['id']}: {len(wav) / sr:.1f} s of speech in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
