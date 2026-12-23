"""The v2 scorecard: every system scored by the same code on the same sentences.

    python -m meiteilon2.eval.scorecard score --items benchmark/rasa40.json --ref_dir bench/site/recordings \\
        --out bench/scorecard.json recordings=bench/site/recordings v1=bench/site/meiteilon
    python -m meiteilon2.eval.scorecard table bench/scorecard.json
    python -m meiteilon2.eval.scorecard compare bench/scorecard.json v1 v2
    python -m meiteilon2.eval.scorecard gate bench/scorecard.json v1 v2 --items benchmark/rasa40.json

A system is a folder of `<id>.wav` (or .mp3 / .flac). An item file is a JSON list of
{"id", "text", "speaker", "style"}. References are optional: give `--ref_dir`, a folder of the real
recordings named the same way. Without them, melody and speaking time are left out (text from
outside Rasa has no recording).

| column | what | from |
|---|---|---|
| cer, wer | intelligibility, judge 1 | AI4Bharat IndicConformer Manipuri (as in v1's benchmark) |
| cer_stt, wer_stt | intelligibility, judge 2 | MeiteiLon STT, greedy CTC, no language model |
| utmos | predicted naturalness (1-5) | UTMOS22 strong |
| utmos_p10, bad_clips | the low tail: 10th percentile, and share of clips under UTMOS 3.0 (v1's "fuzzy" clips sit here) | |
| dnsmos_ovrl | audio quality (1-5) | DNSMOS P.835 |
| f0_corr, f0_rmse_cents | melody against the real speaker | Praat F0, DTW on MFCCs (v1's measure) |
| dur_ratio | speaking time over the recording's | |
| tone_auc, tone_gap_st | lexical tone: FALL syllables higher than LEVEL ones | `tone.py`, needs MeiteiLon STT |
| syl_height_corr, syl_contour_rmse_st | syllable melody against the real speaker | `tone.py`, scored against `--ref_system` |
| f0_sd_st, f0_jump_rate | pitch movement (flat speech is low) and pitch breaks | Praat F0 |

Both recognizers hear each clip with its silent edges cut (librosa trim at 40 dB, then 50 ms of the
original edge put back). IndicConformer drops first words when a clip starts with silence or
noise: OmniVoice's clips went from CER 0.060 as delivered to 0.039 trimmed, while the recordings,
v1, FastPitch and Parler moved by 0.003 or less, and MeiteiLon STT by 0.004 or less for every system.
Without the cut, the score depends on how much silence a system leaves at the edges.

Two independent recognizers are used because one recognizer has habits: v1's model scored a lower
error rate than the real recordings with IndicConformer, which says more about the recognizer than
the speech. Error rates are pooled (total edits over total length); other scores are means.

Rows are kept in the output file, so a run that stops resumes, and a new system is scored without
redoing the others. `compare` gives per-sentence paired differences with bootstrap 95% intervals,
the test for "is B better than A" on the same sentences.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import pitch_match

AUDIO_EXT = (".wav", ".flac", ".mp3")
METRICS = ("cer", "wer", "cer_stt", "wer_stt", "utmos", "dnsmos_ovrl", "f0_corr", "f0_rmse_cents", "dur_ratio")
LOWER_IS_BETTER = {"cer", "wer", "cer_stt", "wer_stt", "f0_rmse_cents"}


def asr_input(x: np.ndarray, top_db: float = 40.0, margin_s: float = 0.05) -> np.ndarray:
    """The clip as the recognizers hear it: silent edges cut, 50 ms of edge kept."""
    import librosa
    if len(x) < 2048:
        return x
    _, (a, b) = librosa.effects.trim(x, top_db=top_db, frame_length=512, hop_length=128)
    m = int(margin_s * 16000)
    return x[max(0, a - m): min(len(x), b + m)]


def find_audio(folder: Path, uid: str) -> Path | None:
    for ext in AUDIO_EXT:
        p = folder / f"{uid}{ext}"
        if p.exists():
            return p
    return None


def read16(path: Path) -> np.ndarray:
    import soundfile as sf

    from .mos import to16k
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return to16k(wav, sr)


class Judges:
    """The models, loaded once."""

    def __init__(self, threads: int = 2, stt: bool = True):
        from .asr import ASR_REPO, ManipuriASR
        from .mos import DNSMOS, UTMOS
        self.asr = ManipuriASR(ASR_REPO, threads=threads)
        self.stt = None
        if stt:
            from .stt import MeiteiLonSTT
            self.stt = MeiteiLonSTT(threads=threads)
        self.utmos, self.dnsmos = UTMOS(), DNSMOS()
        self.tone = None
        if self.stt is not None:
            from .tone import ToneMeter
            self.tone = ToneMeter(self.stt)


def score_clip(j: Judges, item: dict, x: np.ndarray, ref: np.ndarray | None) -> dict:
    from .asr import error_counts
    xa = asr_input(x)
    hyp = j.asr.transcribe(xa, 16000)
    row = {"id": item["id"], "speaker": item.get("speaker"), "style": item.get("style"), "hyp": hyp,
           **error_counts(item["text"], hyp), "utmos": j.utmos(x), **j.dnsmos(x), "dur": len(x) / 16000}
    if j.stt is not None:
        from .stt import greedy
        logp = j.stt.logprobs(xa, 16000)
        hyp2 = greedy(logp, j.stt.tokens)
        e = error_counts(item["text"], hyp2)
        row.update({"hyp_stt": hyp2, "char_errors_stt": e["char_errors"], "word_errors_stt": e["word_errors"]})
        row["tone"] = j.tone.measure(item["text"], xa, item.get("speaker"), logp=logp)
    if ref is not None:
        row["dur_ref"] = len(ref) / 16000
        if ref is not x:
            row.update(pitch_match(x, ref, item.get("speaker")))
    return row


def summarize(rows: list[dict], ref_rows: list[dict] | None = None) -> dict:
    from .tone import summarize_tone
    if not rows:
        return {"n": 0}

    def pooled(err, n):
        return sum(r[err] for r in rows if err in r) / max(1, sum(r[n] for r in rows if err in r))

    def mean(k):
        v = [r[k] for r in rows if k in r and r[k] == r[k]]
        return float(np.mean(v)) if v else float("nan")
    u = [r["utmos"] for r in rows if r.get("utmos") == r.get("utmos") and "utmos" in r]
    out = {"n": len(rows), "cer": pooled("char_errors", "chars"), "wer": pooled("word_errors", "words"),
           "utmos": mean("utmos"), "dnsmos_ovrl": mean("ovrl"), "f0_corr": mean("f0_corr"),
           "f0_rmse_cents": mean("f0_rmse_cents"),
           "utmos_p10": float(np.percentile(u, 10)) if u else float("nan"),
           "bad_clips": float(np.mean(np.array(u) < 3.0)) if u else float("nan")}
    if any("char_errors_stt" in r for r in rows):
        out["cer_stt"] = pooled("char_errors_stt", "chars")
        out["wer_stt"] = pooled("word_errors_stt", "words")
    with_ref = [r for r in rows if "dur_ref" in r]
    if with_ref:
        out["dur_ratio"] = sum(r["dur"] for r in with_ref) / sum(r["dur_ref"] for r in with_ref)
    out.update(summarize_tone(rows, ref_rows))
    return out


def _save(results: dict, out: Path) -> None:
    """Write next to the target, then rename: a killed run leaves the last complete file."""
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out)


def score(items: list[dict], systems: list[tuple[str, Path]], out: Path, ref_dir: Path | None,
          threads: int = 2, stt: bool = True, ref_system: str = "recordings") -> dict:
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    judges = None
    for name, folder in systems:
        res = results.setdefault(name, {"folder": str(folder), "rows": []})
        done = {r["id"] for r in res["rows"]}
        for it in items:
            path = find_audio(folder, it["id"])
            if it["id"] in done or path is None:
                continue
            judges = judges or Judges(threads, stt)
            x = read16(path)
            ref = None
            rp = find_audio(ref_dir, it["id"]) if ref_dir else None
            if rp is not None:
                ref = x if rp.resolve() == path.resolve() else read16(rp)
            res["rows"].append(score_clip(judges, it, x, ref))
            out.parent.mkdir(parents=True, exist_ok=True)
            _save(results, out)
        print(name, len(res["rows"]), "clips", flush=True)
    resummarize(results, ref_system)
    _save(results, out)
    return results


def resummarize(results: dict, ref_system: str = "recordings") -> None:
    ref_rows = results.get(ref_system, {}).get("rows")
    for res in results.values():
        res["summary"] = summarize(res["rows"], ref_rows)


def table(results: dict) -> str:
    cols = [("n", "n", "{:d}"), ("cer", "CER ↓", "{:.3f}"), ("wer", "WER ↓", "{:.3f}"),
            ("cer_stt", "CER (STT) ↓", "{:.3f}"), ("wer_stt", "WER (STT) ↓", "{:.3f}"),
            ("utmos", "UTMOS ↑", "{:.2f}"), ("utmos_p10", "UTMOS p10 ↑", "{:.2f}"),
            ("bad_clips", "clips < 3.0 ↓", "{:.2f}"), ("dnsmos_ovrl", "DNSMOS ↑", "{:.2f}"),
            ("f0_corr", "pitch corr ↑", "{:.3f}"), ("f0_rmse_cents", "pitch RMSE ↓", "{:.0f}"),
            ("dur_ratio", "time / rec.", "{:.2f}"), ("tone_auc", "tone AUC ↑", "{:.3f}"),
            ("tone_gap_st", "tone gap st", "{:.2f}"), ("syl_height_corr", "syl. height corr ↑", "{:.3f}"),
            ("syl_contour_rmse_st", "syl. contour RMSE st ↓", "{:.2f}"), ("f0_sd_st", "pitch SD st", "{:.2f}"),
            ("f0_jump_rate", "pitch breaks ↓", "{:.4f}")]
    lines = ["| system | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, res in results.items():
        s = res.get("summary", {})
        cells = []
        for k, _, fmt in cols:
            v = s.get(k)
            cells.append("" if v is None or (isinstance(v, float) and v != v) else fmt.format(v))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _per_sentence(row: dict, metric: str) -> tuple[float, float] | None:
    """(numerator, denominator) for pooled rates, (value, 1) for means."""
    pairs = {"cer": ("char_errors", "chars"), "wer": ("word_errors", "words"),
             "cer_stt": ("char_errors_stt", "chars"), "wer_stt": ("word_errors_stt", "words")}
    if metric in pairs:
        a, b = pairs[metric]
        return (row[a], row[b]) if a in row else None
    key = {"dnsmos_ovrl": "ovrl"}.get(metric, metric)
    v = row.get(key)
    return None if v is None or v != v else (v, 1.0)


def compare(results: dict, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """B minus A on the sentences both have: the difference and its bootstrap 95% interval
    (sentences resampled; rates pooled within each resample)."""
    ra = {r["id"]: r for r in results[a]["rows"]}
    rb = {r["id"]: r for r in results[b]["rows"]}
    ids = sorted(set(ra) & set(rb))
    rng = np.random.default_rng(seed)
    out = {"n": len(ids)}
    for m in ("cer", "wer", "cer_stt", "wer_stt", "utmos", "dnsmos_ovrl", "f0_corr", "f0_rmse_cents"):
        va = [_per_sentence(ra[i], m) for i in ids]
        vb = [_per_sentence(rb[i], m) for i in ids]
        keep = [k for k in range(len(ids)) if va[k] is not None and vb[k] is not None]
        if len(keep) < 5:
            continue
        A = np.array([va[k] for k in keep])
        B = np.array([vb[k] for k in keep])
        diff = B[:, 0].sum() / B[:, 1].sum() - A[:, 0].sum() / A[:, 1].sum()
        idx = rng.integers(0, len(keep), (n_boot, len(keep)))
        boots = B[idx, 0].sum(1) / B[idx, 1].sum(1) - A[idx, 0].sum(1) / A[idx, 1].sum(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        better = (hi < 0) if m in LOWER_IS_BETTER else (lo > 0)
        worse = (lo > 0) if m in LOWER_IS_BETTER else (hi < 0)
        out[m] = {"diff": float(diff), "ci95": [float(lo), float(hi)],
                  "verdict": "better" if better else "worse" if worse else "no clear difference"}
    return out


# -- the release gate: is B better than A at everything? ---------------------------------------
HIGHER = ("utmos", "utmos_p10", "dnsmos_ovrl", "f0_corr", "syl_height_corr")
LOWER = ("cer", "wer", "cer_stt", "wer_stt", "bad_clips", "f0_rmse_cents", "syl_contour_rmse_st", "position_error")
CLOSER = ("tone_auc", "tone_gap_st", "f0_sd_st", "dur_ratio")  # better = closer to the recordings, each voice to its speaker


def _position_data(items: list[dict], ref_rows: list[dict], rows: list[dict]) -> dict:
    """Per sentence: (position label, real features, system features) of each syllable both measured."""
    from ..frontend.tokenizer import Tokenizer
    from .tone import syllable_positions
    tok = Tokenizer()
    ref = {r["id"]: r.get("tone") or {} for r in ref_rows}
    out = {}
    for r in rows:
        a, b = ref.get(r["id"], {}), r.get("tone") or {}
        it = next((x for x in items if x["id"] == r["id"]), None)
        if it is None or not (a.get("aligned") and b.get("aligned") and "feat" in a and "feat" in b):
            continue
        fa, fb = np.array(a["feat"]), np.array(b["feat"])
        if len(fa) != len(fb):
            continue
        v = np.array(a["valid"], bool) & np.array(b["valid"], bool)
        pos = syllable_positions(it["text"], tok)
        out[r["id"]] = [(pos[i], fa[i], fb[i]) for i in range(len(pos)) if v[i]]
    return out


def _position_error(data: dict, ids: list[str], min_syllables: int = 15) -> float:
    """Mean absolute gap between system and real speaker in the mean syllable features of each position."""
    groups: dict[str, tuple[list, list]] = {}
    for i in ids:
        for g, fr, fs in data.get(i, []):
            groups.setdefault(g, ([], []))
            groups[g][0].append(fr)
            groups[g][1].append(fs)
    gaps = [np.abs(np.mean(b, 0) - np.mean(a, 0)) for a, b in groups.values() if len(a) >= min_syllables]
    return float(np.mean(gaps)) if gaps else float("nan")


def gate(results: dict, a: str, b: str, items: list[dict], ref_system: str = "recordings",
         n_boot: int = 1000, seed: int = 0) -> dict:
    """B against A on every line of the scorecard, on the sentences both have (and the recordings).
    Sentences are resampled with replacement; each line is recomputed on each resample.
    pass = B ahead or level on every line (point estimate) and no line worse with 95 % confidence."""
    ra = {r["id"]: r for r in results[a]["rows"]}
    rb = {r["id"]: r for r in results[b]["rows"]}
    rr = {r["id"]: r for r in results[ref_system]["rows"]} if ref_system in results else {}
    ids = sorted(set(ra) & set(rb))
    pos_a = _position_data(items, list(rr.values()), list(ra.values())) if rr else {}
    pos_b = _position_data(items, list(rr.values()), list(rb.values())) if rr else {}

    def lines(pick: list[str]) -> dict[str, float]:
        ref = [rr[i] for i in pick if i in rr]
        sa = summarize([ra[i] for i in pick], ref or None)
        sb = summarize([rb[i] for i in pick], ref or None)
        sa["position_error"] = _position_error(pos_a, pick)
        sb["position_error"] = _position_error(pos_b, pick)
        out = {}
        for m in HIGHER:
            out[m] = sb.get(m, np.nan) - sa.get(m, np.nan)
        for m in LOWER:
            out[m] = sa.get(m, np.nan) - sb.get(m, np.nan)  # positive = B better
        # each voice against its own speaker, then the mean gap: otherwise a system that is off in opposite directions for
        # the two voices (one too lively, one too flat) looks right on the average
        groups: dict = {}
        for i in pick:
            groups.setdefault((rr.get(i) or ra[i]).get("speaker"), []).append(i)
        gaps: dict = {m: ([], []) for m in CLOSER}
        for g in groups.values():
            ref_g = [rr[i] for i in g if i in rr]
            if not ref_g:
                continue
            ga, gb, gr = summarize([ra[i] for i in g]), summarize([rb[i] for i in g]), summarize(ref_g)
            if "dur_ratio" in ga:
                gr["dur_ratio"] = 1.0
            for m in CLOSER:
                if m in gr and gr[m] == gr[m]:
                    gaps[m][0].append(abs(ga.get(m, np.nan) - gr[m]))
                    gaps[m][1].append(abs(gb.get(m, np.nan) - gr[m]))
        for m, (xa, xb) in gaps.items():
            if xa:
                out[m] = float(np.mean(xa) - np.mean(xb))
        return out

    point = lines(ids)
    rng = np.random.default_rng(seed)
    boots = [lines([ids[k] for k in rng.integers(0, len(ids), len(ids))]) for _ in range(n_boot)]
    res = {"n": len(ids), "lines": {}}
    for m, v in point.items():
        if v != v:
            continue
        bs = np.array([x[m] for x in boots if x.get(m) == x.get(m)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        verdict = "better" if lo > 0 else "worse" if hi < 0 else ("ahead, not sure" if v > 0 else "behind, not sure")
        res["lines"][m] = {"advantage": float(v), "ci95": [float(lo), float(hi)], "verdict": verdict}
    # a tie counts only where both are equal, e.g. both with no bad clips
    res["pass"] = all(x["advantage"] >= 0 for x in res["lines"].values()) and \
        not any(x["verdict"] == "worse" for x in res["lines"].values())
    return res


def gate_table(res: dict, a: str, b: str) -> str:
    lines = [f"{b} against {a}, {res['n']} sentences. Advantage > 0 means {b} is better "
             "(for tone gap, tone AUC, pitch movement and speaking rate: closer to the recordings, each voice to its own "
             "speaker).", "",
             "| line | advantage | 95 % interval | verdict |", "|---|---|---|---|"]
    for m, x in res["lines"].items():
        lines.append(f"| {m} | {x['advantage']:+.4f} | {x['ci95'][0]:+.4f} to {x['ci95'][1]:+.4f} | {x['verdict']} |")
    lines.append("")
    lines.append("**PASS**: better on every line." if res["pass"] else "**NOT YET**: not better on every line.")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score folders of <id>.wav")
    s.add_argument("systems", nargs="+", help="name=folder")
    s.add_argument("--items", required=True)
    s.add_argument("--ref_dir", default=None, help="folder of the real recordings, <id>.wav")
    s.add_argument("--out", required=True)
    s.add_argument("--threads", type=int, default=2)
    s.add_argument("--no_stt", action="store_true", help="skip the second recognizer (MeiteiLon STT, 1 GB) and tone")
    s.add_argument("--ref_system", default="recordings", help="system the syllable melody is scored against")
    t = sub.add_parser("table")
    t.add_argument("results")
    c = sub.add_parser("compare", help="B minus A, per sentence, with bootstrap intervals")
    c.add_argument("results")
    c.add_argument("a")
    c.add_argument("b")
    g = sub.add_parser("gate", help="is B better than A on every line? (the v2 release rule)")
    g.add_argument("results")
    g.add_argument("a")
    g.add_argument("b")
    g.add_argument("--items", required=True)
    g.add_argument("--ref_system", default="recordings")
    g.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    if args.cmd == "score":
        items = json.loads(Path(args.items).read_text(encoding="utf-8"))
        systems = [(x.split("=", 1)[0], Path(x.split("=", 1)[1])) for x in args.systems]
        res = score(items, systems, Path(args.out), Path(args.ref_dir) if args.ref_dir else None,
                    args.threads, not args.no_stt, args.ref_system)
        print(table(res))
    elif args.cmd == "table":
        res = json.loads(Path(args.results).read_text(encoding="utf-8"))
        resummarize(res)
        print(table(res))
    elif args.cmd == "gate":
        res = json.loads(Path(args.results).read_text(encoding="utf-8"))
        items = json.loads(Path(args.items).read_text(encoding="utf-8"))
        print(gate_table(gate(res, args.a, args.b, items, args.ref_system, args.n_boot), args.a, args.b))
    else:
        res = json.loads(Path(args.results).read_text(encoding="utf-8"))
        print(json.dumps(compare(res, args.a, args.b), indent=1))


if __name__ == "__main__":
    main()
