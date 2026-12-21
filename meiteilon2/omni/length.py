"""How long should a sentence last? A length model for Manipuri, fitted on real speech.

OmniVoice sets the length of a sentence before it speaks, by a fixed rule: character weights times
the speed of one reference clip. Fine-tuning cannot change it. This model predicts the length from
the v2 syllable parser instead:

  seconds = speed(speaker, style) x (a + sum of a weight per spoken unit, word and pause)

with one weight per consonant, vowel, off-glide and coda, one per word, and one per kind of pause.
Weights and speeds are fitted in turn by ridge regression on relative error.

  python -m meiteilon2.omni.length fit --index rasa_train_index.json --out assets/length_model.json
  python -m meiteilon2.omni.length test assets/length_model.json benchmark/rasa300.json data/rasa300
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..frontend.normalize import normalize_text
from ..frontend.syllabify import syllabify_word


def features(text: str) -> Counter:
    f: Counter = Counter({"bias": 1})
    chunks = normalize_text(text).chunks
    for k, c in enumerate(chunks):
        if c.kind == "break":
            f["end:" + c.text if k == len(chunks) - 1 else "pause:" + c.text] += 1
            continue
        f["word"] += 1
        syls = syllabify_word(c.text)
        f["syllable"] += len(syls)
        for j, s in enumerate(syls):
            for o in s.onset:
                f["on:" + o] += 1
            f["nu:" + s.nucleus] += 1
            if s.glide:
                f["gl:" + s.glide] += 1
            for o in s.coda:
                f["co:" + o] += 1
            if j == len(syls) - 1 and not s.coda and not s.glide:
                f["open_final"] += 1
    return f


class LengthModel:
    def __init__(self, weights: dict[str, float], speeds: dict[str, float]):
        self.weights, self.speeds = weights, speeds

    @classmethod
    def load(cls, path: str | Path) -> "LengthModel":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["weights"], d["speeds"])

    def __call__(self, text: str, speaker: str = "F", style: str = "WIKI") -> float:
        base = sum(self.weights.get(k, 0.0) * v for k, v in features(text).items())
        speed = self.speeds.get(f"{speaker}:{style}", self.speeds.get(speaker, 1.0))
        return max(0.4, base * speed)


def fit(rows: list[tuple[Counter, float, str, str]], l2: float = 1.0, rounds: int = 4,
        min_group: int = 40) -> LengthModel:
    """rows: (features, seconds, speaker, style)"""
    seen = Counter(k for f, *_ in rows for k in f)
    names = sorted(k for k, n in seen.items() if n >= 20)
    col = {k: i for i, k in enumerate(names)}
    X = np.zeros((len(rows), len(names)))
    for i, (f, *_) in enumerate(rows):
        for k, v in f.items():
            if k in col:
                X[i, col[k]] = v
    y = np.array([r[1] for r in rows])
    size = Counter((r[2], r[3]) for r in rows)
    group = [f"{r[2]}:{r[3]}" if size[(r[2], r[3])] >= min_group else r[2] for r in rows]
    names_g = sorted(set(group))
    gi = np.array([names_g.index(g) for g in group])
    speed = np.ones(len(names_g))
    for _ in range(rounds):
        A = X * (speed[gi] / y)[:, None]      # relative error: long clips do not dominate
        w = np.linalg.solve(A.T @ A + l2 * np.eye(len(names)), A.T @ np.ones(len(y)))
        base = np.maximum(X @ w, 0.2)
        speed = np.array([np.median(y[gi == g] / base[gi == g]) for g in range(len(names_g))])
    speeds = {g: float(s) for g, s in zip(names_g, speed)}
    for spk in {r[2] for r in rows}:          # fallback for a style the model has not seen
        m = np.array([r[2] == spk for r in rows])
        speeds[spk] = float(np.median(y[m] / base[m]))
    return LengthModel({k: float(w[i]) for k, i in col.items()}, speeds)


def errors(pred: np.ndarray, real: np.ndarray) -> dict:
    r = pred / real
    return {"ratio": float(np.median(r)), "abs_err_pct": float(100 * np.mean(np.abs(r - 1))),
            "within_10_pct": float(100 * np.mean(np.abs(r - 1) <= 0.1)),
            "corr": float(np.corrcoef(pred, real)[0, 1])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--index", required=True)
    f.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("test")
    t.add_argument("model")
    t.add_argument("items")
    t.add_argument("ref_dir", type=Path)
    a = ap.parse_args()
    if a.cmd == "fit":
        from .prepare_rasa import frontend_text, test_texts
        banned = test_texts()
        rows = [(features(r["text"]), float(r["duration"]), r["gender"][0].upper(), r["style"])
                for r in json.loads(Path(a.index).read_text(encoding="utf-8"))
                if float(r["duration"]) >= 0.5 and frontend_text(r["text"]) not in banned]
        m = fit(rows)
        a.out.write_text(json.dumps({"weights": m.weights, "speeds": m.speeds}, ensure_ascii=False, indent=1),
                         encoding="utf-8")
        print(len(rows), "clips,", len(m.weights), "weights")
    else:
        import soundfile as sf

        from ..eval.scorecard import find_audio
        m = LengthModel.load(a.model)
        items = json.loads(Path(a.items).read_text(encoding="utf-8"))
        real = np.array([sf.info(str(find_audio(a.ref_dir, it["id"]))).duration for it in items])
        pred = np.array([m(it["text"], it["speaker"], it["style"]) for it in items])
        print(json.dumps(errors(pred, real)))


if __name__ == "__main__":
    main()
