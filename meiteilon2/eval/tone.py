"""Tone and melody measures that work on any system's audio.

v1 measured tone with its own aligner and the recordings' timing forced on the model, so the
number (79.5 %) could not be computed for other systems or for normal synthesis. Here the
syllables are found in the audio itself, the same way for every system:

1. The text is cut into syllables by the v1 parser (`frontend`), whose syllables spell each word
   back exactly.
2. The characters are aligned to the audio by CTC forced alignment with MeiteiLon STT
   (20 ms frames). A syllable runs from its first character to the next syllable's first character;
   its rhyme starts after the onset consonant's frames.
3. Pitch comes from Praat (10 ms), in semitones from the utterance's mean. Unvoiced frames at the
   rhyme's edges are dropped. A rhyme needs 30 ms of pitch, half of it voiced.
4. Each rhyme gives v1's four features (`tone.features`): height above the phrase's declination
   line, slope, curvature, and height above the two neighbouring syllables.

Measures (see `summarize_tone`):

| measure | question | needs |
|---|---|---|
| tone_auc | do syllables the lexicon calls FALL sound higher than its LEVEL ones? (0.5 = no difference) | lexicon |
| tone_gap_st | by how many semitones, against the recordings' gap | lexicon |
| syl_height_corr | does each syllable sit as high or low as in the real recording? | recording |
| syl_contour_rmse_st | how far are the rhyme contours from the recording's, in semitones | recording |
| f0_sd_st | how much the pitch moves in an utterance (flat speech is low) | |
| f0_jump_rate | pitch breaks: share of 10 ms steps over 3 semitones | |

The lexicon (`assets/tone_lexicon.json`) was found in the Rasa recordings by v1 and labels about
60 % of syllables. v1 was trained on these labels, so it has a head start on tone_auc;
the measures against the recording do not depend on them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..tone.features import FEATURE_NAMES, contour_features

REPO = Path(__file__).resolve().parents[2]
LEXICON = REPO / "assets" / "tone_lexicon.json"
STT_FRAME = 0.02
F0_STEP = 0.01
N_POINTS = 4
MAX_TAIL = 0.30  # the last syllable may run this far past its last character
JUMP_ST = 3.0


def ctc_forced_align(logp: np.ndarray, targets: list[int], blank: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """Viterbi CTC alignment. logp [T, V]; targets: token ids, no blanks.
    -> (first frame [L], last frame [L], mean log-probability per frame on the path)."""
    T, L = len(logp), len(targets)
    ext = np.full(2 * L + 1, blank, dtype=np.int64)
    ext[1::2] = targets
    S = len(ext)
    skip = np.zeros(S, dtype=bool)  # s may come from s - 2
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    neg = -1e30
    dp = np.full(S, neg)
    dp[0] = logp[0, ext[0]]
    if S > 1:
        dp[1] = logp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        stay = dp
        one = np.concatenate([[neg], dp[:-1]])
        two = np.where(skip, np.concatenate([[neg, neg], dp[:-2]]), neg)
        cand = np.stack([stay, one, two])
        arg = cand.argmax(0)
        dp = cand[arg, np.arange(S)] + logp[t, ext]
        back[t] = arg
    s = int(S - 1 if S == 1 or dp[S - 1] >= dp[S - 2] else S - 2)
    score = float(dp[s]) / T
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    first = np.full(L, -1, dtype=np.int64)
    last = np.full(L, -1, dtype=np.int64)
    for t, st in enumerate(path):
        if st % 2:
            k = st // 2
            if first[k] < 0:
                first[k] = t
            last[k] = t
    return first, last, score


def _f0_semitones(wav16: np.ndarray, speaker: str | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (times [F], semitones from the utterance mean [F], voiced [F])."""
    from ..audio import _praat_f0, f0_range
    lo, hi = f0_range(speaker)
    f0, t = _praat_f0(np.asarray(wav16, np.float64), 16000, F0_STEP, lo, hi)
    voiced = f0 > 0
    st = np.zeros_like(f0)
    if voiced.any():
        lf = np.log(f0[voiced])
        st[voiced] = (lf - lf.mean()) * 12.0 / np.log(2.0)
    return t, st, voiced


def _rhyme_contour(st: np.ndarray, voiced: np.ndarray, a: int, b: int) -> tuple[np.ndarray, float, int, int, int]:
    """Contour [N_POINTS] over F0 frames [a, b) with unvoiced edges dropped.
    -> (contour, voiced ratio, start, end, n frames)."""
    seg = voiced[a:b]
    idx = np.flatnonzero(seg)
    if len(idx) == 0:
        return np.zeros(N_POINTS), 0.0, a, a, 0
    a2, b2 = a + idx[0], a + idx[-1] + 1
    v = voiced[a2:b2]
    x = st[a2:b2]
    n = b2 - a2
    out = np.full(N_POINTS, np.nan)
    edges = np.linspace(0, n, N_POINTS + 1)
    for p in range(N_POINTS):
        lo, hi = int(np.floor(edges[p])), max(int(np.ceil(edges[p + 1])), int(np.floor(edges[p])) + 1)
        m = v[lo:hi]
        if m.any():
            out[p] = x[lo:hi][m].mean()
    good = ~np.isnan(out)
    if good.any() and not good.all():
        out[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), out[good])
    return np.nan_to_num(out), float(v.mean()), a2, b2, n


class ToneMeter:
    def __init__(self, stt, lexicon: str | Path = LEXICON):
        from ..frontend.tokenizer import Tokenizer
        from ..tone.lexicon import ToneLexicon
        self.stt = stt
        self.tok = Tokenizer()
        self.lex = ToneLexicon.load(lexicon)
        self.vocab = {c: i for i, c in enumerate(stt.tokens)}
        self.space = self.vocab[" "]

    def syllable_targets(self, ts) -> tuple[list[int], list[list[int]], list[int]]:
        """CTC targets, the target positions of each syllable, and each syllable's onset size."""
        targets, syl_pos, onset = [], [], []
        prev_word = None
        for s in ts.syllables:
            if prev_word is not None and s.word_index != prev_word:
                targets.append(self.space)
            prev_word = s.word_index
            pos = []
            for c in s.surface:
                if c in self.vocab and c != " ":
                    pos.append(len(targets))
                    targets.append(self.vocab[c])
            syl_pos.append(pos)
            onset.append(len(s.onset))
        return targets, syl_pos, onset

    def measure(self, text: str, wav16: np.ndarray, speaker: str | None = None, logp: np.ndarray | None = None) -> dict:
        """logp: MeiteiLon STT's output for this audio, if already computed."""
        ts = self.tok(text)
        S = ts.n_syllables
        targets, syl_pos, onset = self.syllable_targets(ts)
        logp = self.stt.logprobs(wav16, 16000) if logp is None else logp
        T = len(logp)
        t, st, voiced = _f0_semitones(wav16, speaker)
        out = {"n_syl": S, "f0_sd_st": float(st[voiced].std()) if voiced.sum() > 1 else float("nan")}
        both = voiced[1:] & voiced[:-1]
        out["f0_jump_rate"] = float((np.abs(np.diff(st))[both] > JUMP_ST).mean()) if both.any() else float("nan")
        out["voiced_frac"] = float(voiced.mean()) if len(voiced) else 0.0
        if S == 0 or not targets or T < len(targets) or len(t) == 0:
            out["aligned"] = False
            return out
        first, last, score = ctc_forced_align(logp, targets)
        out["align_score"] = score
        out["aligned"] = True
        starts = np.array([first[p[0]] if p else -1 for p in syl_pos])
        ends = np.empty(S, dtype=np.int64)
        for i in range(S):
            nxt = next((starts[j] for j in range(i + 1, S) if starts[j] >= 0), None)
            end_last = (last[syl_pos[i][-1]] + 1) if syl_pos[i] else -1
            cap = end_last + int(round(MAX_TAIL / STT_FRAME))
            ends[i] = min(nxt, cap) if nxt is not None else min(T, cap)
        contour = np.zeros((S, N_POINTS))
        vratio = np.zeros(S)
        r_start = np.zeros(S)
        r_end = np.zeros(S)
        f0_time = lambda sec: int(np.searchsorted(t, sec))  # noqa: E731
        for i, pos in enumerate(syl_pos):
            if not pos:
                continue
            a = starts[i]
            if onset[i]:  # the rhyme starts after the onset consonant's frames
                a = min(last[pos[0]] + 1, ends[i] - 1)
            fa, fb = f0_time(a * STT_FRAME), f0_time(ends[i] * STT_FRAME)
            c, vr, a2, b2, n = _rhyme_contour(st, voiced, fa, fb)
            contour[i], vratio[i] = c, vr
            r_start[i], r_end[i] = a2, b2
        phrase = np.cumsum([0] + [int(s.phrase_final) for s in ts.syllables[:-1]])
        feats, valid, resid = contour_features(contour, r_start, r_end, vratio, phrase, 1.0 / F0_STEP)
        out.update({
            "lab": self.lex.labels_for(ts).tolist(),
            "valid": valid.astype(int).tolist(),
            "feat": np.round(feats, 3).tolist(),
            "resid": np.round(resid, 3).tolist(),
            "contour": np.round(contour, 3).tolist(),
            "span": np.round(np.stack([starts, ends], 1) * STT_FRAME, 2).tolist(),
            "rhyme": np.round(np.stack([t[np.minimum(r_start.astype(int), len(t) - 1)],
                                        t[np.maximum(r_end.astype(int) - 1, 0)]], 1), 3).tolist(),
        })
        return out


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _syllables(rows: list[dict]):
    for r in rows:
        tn = r.get("tone") or {}
        if tn.get("aligned") and "feat" in tn:
            yield r["id"], np.array(tn["feat"]), np.array(tn["valid"], bool), np.array(tn["lab"]), np.array(tn["resid"])


def summarize_tone(rows: list[dict], ref_rows: list[dict] | None = None) -> dict:
    out = {}
    tone = [r["tone"] for r in rows if r.get("tone")]
    if not tone:
        return out
    for k in ("f0_sd_st", "f0_jump_rate"):
        v = [x[k] for x in tone if x.get(k) == x.get(k) and k in x]
        out[k] = float(np.mean(v)) if v else float("nan")
    out["aligned"] = float(np.mean([bool(x.get("aligned")) for x in tone]))
    loc = FEATURE_NAMES.index("local_height")
    fall, level, n_valid, n_syl = [], [], 0, 0
    for _, f, v, lab, _ in _syllables(rows):
        n_syl += len(v)
        n_valid += int(v.sum())
        fall.append(f[v & (lab == 1), loc])
        level.append(f[v & (lab == 0), loc])
    if n_syl:
        fall, level = np.concatenate(fall), np.concatenate(level)
        out["valid_syl"] = n_valid / n_syl
        out["tone_auc"] = _auc(fall, level)
        out["tone_gap_st"] = float(fall.mean() - level.mean()) if len(fall) and len(level) else float("nan")
    if ref_rows:
        ref = {uid: (f, v, res) for uid, f, v, _, res in _syllables(ref_rows)}
        hs, hr, dev = [], [], []
        h = FEATURE_NAMES.index("height")
        for uid, f, v, _, res in _syllables(rows):
            if uid not in ref or len(ref[uid][0]) != len(f):
                continue
            fr, vr, rr = ref[uid]
            m = v & vr
            hs.append(f[m, h])
            hr.append(fr[m, h])
            dev.append(((res[m] - res[m].mean()) - (rr[m] - rr[m].mean())).ravel())
        if hs:
            hs, hr = np.concatenate(hs), np.concatenate(hr)
            out["syl_height_corr"] = float(np.corrcoef(hs, hr)[0, 1]) if len(hs) > 2 else float("nan")
            d = np.concatenate(dev)
            out["syl_contour_rmse_st"] = float(np.sqrt(np.mean(d ** 2))) if len(d) else float("nan")
    return out


# -- melody by position ----------------------------------------------------------------------
POSITION_NAMES = {"major": "before full stop", "minor": "before comma", "question": "before question mark",
                  "exclaim": "before exclamation"}


def syllable_positions(text: str, tok=None) -> list[str]:
    """Each syllable's place: before a punctuation break, or word-initial / medial / final."""
    from ..frontend.tokenizer import Tokenizer
    return positions((tok or Tokenizer())(text))


def positions(ts) -> list[str]:
    """`syllable_positions` for a text that is already tokenized."""
    S = len(ts.syllables)
    kind: list[str | None] = [None] * S
    si, wi = 0, -1
    for c in ts.normalized.chunks:
        if c.kind == "word":
            wi += 1
            si += sum(1 for s in ts.syllables if s.word_index == wi)
        elif si > 0:
            kind[si - 1] = c.text
    out = []
    for i, s in enumerate(ts.syllables):
        if kind[i]:
            out.append(POSITION_NAMES[kind[i]])
        elif s.index_in_word == s.n_in_word - 1:
            out.append("word-final")
        elif s.index_in_word == 0:
            out.append("word-initial")
        else:
            out.append("word-medial")
    return out


def melody_by_position(items: list[dict], ref_rows: list[dict], rows: list[dict], n_boot: int = 2000,
                       seed: int = 0, min_sentences: int = 5) -> dict:
    """A system's syllable features against the real speaker's on the same sentences, by position.
    Differences get bootstrap 95 % intervals (sentences resampled). Groups from fewer than
    `min_sentences` sentences are left out."""
    from ..frontend.tokenizer import Tokenizer
    tok = Tokenizer()
    ref = {r["id"]: r.get("tone") or {} for r in ref_rows}
    sysr = {r["id"]: r.get("tone") or {} for r in rows}
    per: dict[str, list] = {}
    for it in items:
        a, b = ref.get(it["id"], {}), sysr.get(it["id"], {})
        if not (a.get("aligned") and b.get("aligned") and "feat" in a and "feat" in b):
            continue
        fa, fb = np.array(a["feat"]), np.array(b["feat"])
        if len(fa) != len(fb):
            continue
        v = np.array(a["valid"], bool) & np.array(b["valid"], bool)
        for i, g in enumerate(syllable_positions(it["text"], tok)):
            if v[i]:
                per.setdefault(g, []).append((it["id"], fa[i], fb[i]))
    rng = np.random.default_rng(seed)
    out = {}
    for g, xs in per.items():
        sents = sorted({x[0] for x in xs})
        if len(sents) < min_sentences:
            continue
        idx = {s: [k for k, x in enumerate(xs) if x[0] == s] for s in sents}
        R = np.array([x[1] for x in xs])
        V = np.array([x[2] for x in xs])
        boots = np.array([V[p].mean(0) - R[p].mean(0) for p in
                          (np.concatenate([idx[sents[j]] for j in rng.integers(0, len(sents), len(sents))])
                           for _ in range(n_boot))])
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        out[g] = {"syllables": len(xs), "sentences": len(sents),
                  **{f: {"real": float(R[:, j].mean()), "system": float(V[:, j].mean()),
                         "ci95": [float(lo[j]), float(hi[j])]} for j, f in enumerate(FEATURE_NAMES)}}
    return out


def word_tilt(items: list[dict], systems: dict[str, list[dict]], ref: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """The direction of the melody inside words: local height of the first syllable minus that of the last
    (semitones; words at a punctuation break left out), on the sentences every system has, over the
    syllables all of them voice. With the 95 % interval of the difference from system `ref`."""
    from ..frontend.tokenizer import Tokenizer
    tok, h = Tokenizer(), FEATURE_NAMES.index("local_height")
    tone = {n: {r["id"]: r.get("tone") or {} for r in rows} for n, rows in systems.items()}
    ends = {}
    for it in items:
        ts = [tone[n].get(it["id"], {}) for n in systems]
        if not all(t.get("aligned") and "feat" in t for t in ts) or len({len(t["feat"]) for t in ts}) != 1:
            continue
        ok = np.array([t["valid"] for t in ts], bool).all(0)
        pos = np.array(syllable_positions(it["text"], tok))
        f = np.array([np.array(t["feat"])[:, h] for t in ts])
        first, last = ok & (pos == "word-initial"), ok & (pos == "word-final")
        ends[it["id"]] = np.array([[first.sum()] * len(ts), f[:, first].sum(1), [last.sum()] * len(ts), f[:, last].sum(1)])
    E = np.array([ends[i] for i in sorted(ends)])  # sentence x (count, sum, count, sum) x system
    tilt = lambda e: e[..., 1, :] / e[..., 0, :] - e[..., 3, :] / e[..., 2, :]
    pick = np.random.default_rng(seed).integers(0, len(E), (n_boot, len(E)))
    boots, point, r = tilt(E[pick].sum(1)), tilt(E.sum(0)), list(systems).index(ref)
    return {n: {"tilt": float(point[k]), "sentences": len(E),
                "ci95_from_ref": [float(x) for x in np.percentile(boots[:, k] - boots[:, r], [2.5, 97.5])]}
            for k, n in enumerate(systems)}


def position_table(res: dict) -> str:
    lines = ["| position | syllables | " + " | ".join(f"{f} (real / system)" for f in FEATURE_NAMES) + " |",
             "|---" * (len(FEATURE_NAMES) + 2) + "|"]
    for g, d in sorted(res.items(), key=lambda x: -x[1]["syllables"]):
        cells = []
        for f in FEATURE_NAMES:
            lo, hi = d[f]["ci95"]
            mark = " **≠**" if lo > 0 or hi < 0 else ""
            cells.append(f"{d[f]['real']:+.2f} / {d[f]['system']:+.2f}{mark}")
        lines.append(f"| {g} | {d['syllables']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Melody by position: a system against the real speaker.")
    ap.add_argument("scorecard", help="scorecard results JSON (with tone rows)")
    ap.add_argument("system")
    ap.add_argument("--items", required=True)
    ap.add_argument("--ref_system", default="recordings")
    a = ap.parse_args()
    res = json.loads(Path(a.scorecard).read_text(encoding="utf-8"))
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))
    print(position_table(melody_by_position(items, res[a.ref_system]["rows"], res[a.system]["rows"])))
    print("\nSemitones. ≠: the 95 % interval of the difference excludes 0 (sentences resampled).")
    print("\nFirst minus last syllable of a word (local height):")
    for n, x in word_tilt(items, {n: v["rows"] for n, v in res.items()}, a.ref_system).items():
        print(f"  {n:12s} {x['tilt']:+.2f}   from {a.ref_system}: {x['ci95_from_ref'][0]:+.2f} to {x['ci95_from_ref'][1]:+.2f}")


if __name__ == "__main__":
    main()
