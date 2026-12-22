"""How close does a second real person come? The melody lines, with a human in the place of a system.

The scorecard compares a system's melody with one recording of the sentence. People do not all read
a sentence with the same melody, so this measures what a real person scores: benchmark/human_pairs.json
lists test sentences that the other Rasa speaker also recorded (those recordings are Rasa training
clips: they are used here only for measuring, and never enter v2's training data).
benchmark/reread_pairs.json (--pairs) lists sentences that one speaker recorded twice in Rasa's
training files: how closely a person repeats their own melody.

  python -m meiteilon2.eval.human_level --recordings DIR --others DIR SYSTEM=DIR ...

--recordings holds <id>.wav of the test sentences, --others <other id>.wav of the second person.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import pitch_match
from .scorecard import find_audio, read16

PAIRS = Path(__file__).resolve().parents[2] / "benchmark" / "human_pairs.json"


def measure(pairs: list[dict], recordings: Path, others: Path, systems: dict[str, Path]) -> list[dict]:
    rows = []
    for p in pairs:
        files = {"recording": find_audio(recordings, p["id"]), "person": find_audio(others, p["other"]),
                 **{k: find_audio(d, p["id"]) for k, d in systems.items()}}
        if any(f is None for f in files.values()):
            continue
        ref = read16(files["recording"])
        row = {"id": p["id"], "person": pitch_match(read16(files["person"]), ref, p["other_speaker"], p["speaker"])}
        for k in systems:
            row[k] = pitch_match(read16(files[k]), ref, p["speaker"])
        rows.append(row)
    return rows


def interval(a: list[float], b: list[float], n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of b - a over the sentences, with its 95 % bootstrap interval."""
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[~np.isnan(d)]
    m = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="*", help="name=folder")
    ap.add_argument("--recordings", type=Path, required=True)
    ap.add_argument("--others", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, default=PAIRS)
    a = ap.parse_args()
    systems = {k: Path(v) for k, v in (s.split("=", 1) for s in a.systems)}
    rows = measure(json.loads(a.pairs.read_text(encoding="utf-8")), a.recordings, a.others, systems)
    print(f"{len(rows)} sentences\n\n| | pitch correlation | against the second person | pitch error (cents) | against the second person |")
    print("|---|---|---|---|---|")
    for k in ["person", *systems]:
        cells = []
        for m, nd in (("f0_corr", 3), ("f0_rmse_cents", 0)):
            v = [r[k][m] for r in rows]
            d, lo, hi = interval([r["person"][m] for r in rows], v)
            cells += [f"{np.nanmean(v):.{nd}f}", "" if k == "person" else f"{d:+.{nd}f} ({lo:+.{nd}f} to {hi:+.{nd}f})"]
        print(f"| {'second person' if k == 'person' else k} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
