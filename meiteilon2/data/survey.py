"""Survey of the speech sources for v2: how clean is each one, clip by clip?

Samples real clips from each source (a few random row groups of random shards, read into memory
only) and measures every clip:

  utmos, sig/bak/ovrl   naturalness (UTMOS) and audio quality (DNSMOS)
  cer_stt, wer_stt      MeiteiLon STT against the transcript: does the text match the audio?
  bw_khz                bandwidth: the highest frequency at which the average spectrum is within
                        60 dB of its peak; a phone line, codec or upsampled file cuts it short
  sr                    sample rate of the file
  clip_frac, peak       share of samples at full scale, highest sample
  level_db              loudness of the speech frames (dBFS)
  lead_s, trail_s       silence before and after the speech
  rate                  Meetei Mayek letters per second of speech

  python -m meiteilon2.data.survey rasa --n 60 --out bench/survey/rasa.jsonl
  python -m meiteilon2.data.survey --summary bench/survey/*.jsonl

IndicTTS has Bengali-script transcripts; they are converted with meiteilon2.beng (needs the LLM
project's translit pickles, --translit_dir).
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

SOURCES = {
    "rasa": dict(glob="datasets/ai4bharat/Rasa/Manipuri/train-*.parquet", audio="audio", text="text",
                 meta=("gender", "style", "duration")),
    "ivr": dict(glob="datasets/ai4bharat/indicvoices_r/Manipuri/train-*.parquet", audio="audio", text="text",
                meta=("speaker_id", "gender", "scenario", "task_name", "snr", "c50", "duration")),
    "itts": dict(glob="datasets/SPRINGLab/IndicTTS_Manipuri/data/train-*.parquet", audio="audio", text="text",
                 meta=("gender",), bengali=True),
    "iv": dict(glob="datasets/ai4bharat/IndicVoices/manipuri/train-*.parquet", audio="audio_filepath", text="text",
               meta=("speaker_id", "gender", "scenario", "task_name", "duration", "verification_report")),
}
MAYEK = re.compile(r"[\uABC0-\uABFF\uAAE0-\uAAFF]")


def decode(b: bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def bandwidth_khz(power: np.ndarray, sr: int, floor_db: float = 60.0, band_hz: float = 250.0) -> float:
    """Highest frequency at which the average spectrum (250 Hz bands) is within floor_db of its peak.

    Speech recorded at full band keeps some energy up to 12 to 20 kHz; audio from a phone line, a
    low bit-rate codec or an upsampled file drops by far more than 60 dB at its cut-off.
    """
    n_fft = 2 * (power.shape[0] - 1)
    ltas = power.mean(axis=1)
    w = max(1, int(round(band_hz * n_fft / sr)))
    nb = len(ltas) // w
    bands = 10 * np.log10(ltas[: nb * w].reshape(nb, w).mean(axis=1) + 1e-20)
    above = np.where(bands >= bands.max() - floor_db)[0]
    return float((above[-1] + 1) * w * sr / n_fft / 1000)


def acoustics(x: np.ndarray, sr: int) -> dict:
    """Bandwidth, clipping, level and edge silence, at the file's own sample rate."""
    import librosa
    out = {"sr": sr, "peak": float(np.abs(x).max()) if len(x) else 0.0,
           "clip_frac": float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0.0}
    n_fft = 2 ** int(round(np.log2(sr * 0.043)))  # about 43 ms: 512 at 16 kHz, 1024 at 24 kHz
    hop = n_fft // 4
    rms = librosa.feature.rms(y=x, frame_length=n_fft, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-9)
    act = db > db.max() - 40
    out["level_db"] = float(np.median(db[act])) if act.any() else float("nan")
    idx = np.where(act)[0]
    out["lead_s"] = float(idx[0] * hop / sr) if len(idx) else float("nan")
    out["trail_s"] = float(max(0, len(rms) - 1 - idx[-1]) * hop / sr) if len(idx) else float("nan")
    out["speech_s"] = float((idx[-1] - idx[0] + 1) * hop / sr) if len(idx) else 0.0
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop)) ** 2
    loud = db[: S.shape[1]] > db.max() - 25
    out["bw_khz"] = bandwidth_khz(S[:, loud], sr) if loud.any() else float("nan")
    return out


def sample_rows(source: str, n: int, groups: int, seed: int):
    """Yield (row dict with audio bytes) for n clips spread over `groups` random row groups."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    cfg = SOURCES[source]
    fs = HfFileSystem()
    files = sorted(fs.glob(cfg["glob"]))
    rng = random.Random(seed)
    cols = [cfg["audio"], cfg["text"], *cfg["meta"]]
    per = -(-n // groups)
    picked = set()
    for g in range(groups):
        f = rng.choice(files)
        pf = pq.ParquetFile(fs.open(f, "rb", block_size=1 << 20))
        rg = rng.randrange(pf.metadata.num_row_groups)
        if (f, rg) in picked:
            continue
        picked.add((f, rg))
        names = set(pf.schema_arrow.names)
        t = pf.read_row_group(rg, columns=[c for c in cols if c in names])
        rows = t.to_pylist()
        del t
        for i in rng.sample(range(len(rows)), min(per, len(rows))):
            r = rows[i]
            r["_file"], r["_rg"], r["_row"] = f.split("/")[-1], rg, i
            yield r
        del rows


def survey(source: str, n: int, groups: int, seed: int, out: Path, translit_dir: str | None, threads: int) -> None:
    import torch
    torch.set_num_threads(threads)
    from ..eval.asr import error_counts, resample
    from ..eval.mos import DNSMOS, UTMOS
    from ..eval.scorecard import asr_input
    from ..eval.stt import MeiteiLonSTT
    cfg = SOURCES[source]
    conv = None
    if cfg.get("bengali"):
        from ..beng import load_transliterator
        conv = load_transliterator(translit_dir)
    u, d, stt = UTMOS(), DNSMOS(), MeiteiLonSTT(threads=threads)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["file"], r["rg"], r["row"]) for r in map(json.loads, out.open())}
    with out.open("a") as fh:
        for r in sample_rows(source, n, groups, seed):
            key = (r["_file"], r["_rg"], r["_row"])
            if key in done:
                continue
            a = r.pop(cfg["audio"])
            x, sr = decode(a["bytes"])
            text = r.pop(cfg["text"]) or ""
            mayek = conv(text) if conv else text
            row = {"source": source, "file": key[0], "rg": key[1], "row": key[2], "text": mayek,
                   "dur": len(x) / sr, **{k: r.get(k) for k in cfg["meta"] if k in r}}
            if conv:
                row["text_orig"] = text
            row.update(acoustics(x, sr))
            x16 = resample(x, sr, 16000)
            row["utmos"] = u(x16)
            row.update(d(x16))
            hyp = stt.transcribe(asr_input(x16), 16000)
            e = error_counts(mayek, hyp)
            row.update({"hyp_stt": hyp, "cer_stt": e["char_errors"] / max(1, e["chars"]),
                        "wer_stt": e["word_errors"] / max(1, e["words"])})
            row["rate"] = len(MAYEK.findall(mayek)) / max(0.5, row["speech_s"])
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(source, key, "utmos %.2f cer %.2f bw %.1f kHz" % (row["utmos"], row["cer_stt"], row["bw_khz"]), flush=True)


def summary(paths: list[str]) -> str:
    rows = [json.loads(l) for p in paths for l in open(p)]
    by = {}
    for r in rows:
        by.setdefault(r["source"], []).append(r)
    head = ("| source | clips | hours sampled | UTMOS mean | low tenth | below 3.0 | DNSMOS | STT CER (median) "
            "| CER > 0.3 | bandwidth kHz (median) | below 6 kHz | sample rates | clipped | letters/s |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for s, rs in by.items():
        U = np.array([r["utmos"] for r in rs])
        C = np.array([r["cer_stt"] for r in rs])
        B = np.array([r["bw_khz"] for r in rs])
        srs = sorted({r["sr"] for r in rs})
        lines.append("| %s | %d | %.2f | %.2f | %.2f | %.0f %% | %.2f | %.3f | %.0f %% | %.1f | %.0f %% | %s | %.0f %% | %.1f |" % (
            s, len(rs), sum(r["dur"] for r in rs) / 3600, U.mean(), np.percentile(U, 10), 100 * (U < 3).mean(),
            np.mean([r["ovrl"] for r in rs]), np.median(C), 100 * (C > 0.3).mean(), np.nanmedian(B),
            100 * np.mean(B < 6), ",".join(str(x) for x in srs), 100 * np.mean([r["clip_frac"] > 1e-4 for r in rs]),
            np.median([r["rate"] for r in rs])))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", choices=sorted(SOURCES))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--groups", type=int, default=6, help="row groups to draw the clips from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--translit_dir", default="/home/user/mm_data/work")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--summary", nargs="+")
    a = ap.parse_args()
    if a.summary:
        print(summary(a.summary))
        return
    if not a.source:
        sys.exit("give a source or --summary")
    survey(a.source, a.n, a.groups, a.seed, a.out or Path(f"bench/survey/{a.source}.jsonl"),
           a.translit_dir, a.threads)


if __name__ == "__main__":
    main()
