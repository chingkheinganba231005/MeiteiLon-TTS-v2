"""Real Rasa clips for OmniVoice fine-tuning.

Reads chosen blocks (row groups) of Rasa's Manipuri training files straight from the Hugging Face
Hub, and writes, for each kept clip, a 24 kHz FLAC and one JSONL line in the format
`omnivoice.scripts.extract_audio_tokens --input_jsonl` reads:

  {"id", "audio_path", "text", "language_id": "mni", "instruct": "female" | "male" (or "female, news"...), "style"}

The text goes through the v2 frontend (numbers to words, abbreviations, punctuation), exactly as
at synthesis time. Clips whose text is a test sentence (benchmark/*.json) are left out. A share of
clips is held out as dev. The voice-prompt recordings in benchmark/omnivoice_refs.json are written
to <out>/refs/.

  python -m meiteilon2.omni.prepare_rasa --index rasa_train_index.json \
      --blocks train-00007-of-00025.parquet:1 train-00001-of-00025.parquet:2 --out DIR
"""
from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

import numpy as np

from .labels import label

EMOTIONS = {"ANGER", "DISGUST", "FEAR", "HAPPY", "SAD", "SURPRISE"}
REPO = Path(__file__).resolve().parents[2]


def frontend_text(text: str) -> str:
    from ..frontend.normalize import normalize_text
    return normalize_text(text).to_string()


def test_texts() -> set[str]:
    out = set()
    for p in (REPO / "benchmark").glob("*.json"):
        try:
            items = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(items, list):
            out |= {frontend_text(it["text"]) for it in items if isinstance(it, dict) and "text" in it}
    return out


def read_blocks(blocks: list[tuple[str, int]], want: set[str] | None = None):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    for shard, rg in blocks:
        pf = pq.ParquetFile(fs.open(f"datasets/ai4bharat/Rasa/Manipuri/{shard}", "rb", block_size=1 << 20))
        t = pf.read_row_group(rg, columns=["filename", "text", "gender", "style", "duration", "audio"])
        for r in t.to_pylist():
            if want is None or r["filename"].rsplit(".", 1)[0] in want:
                yield r
        del t


def to24k(b: bytes) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 24000:
        g = gcd(sr, 24000)
        x = resample_poly(x, 24000 // g, sr // g).astype(np.float32)
    return x


def main() -> None:
    import soundfile as sf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True, help="JSON list of Rasa training clips with shard/rg/row")
    ap.add_argument("--blocks", nargs="+", required=True, help="shard:row_group")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--emotions", action="store_true", help="keep the six emotion styles too")
    ap.add_argument("--style_labels", action="store_true", help='label clips "female, news" instead of "female"')
    ap.add_argument("--ids", type=Path, help="JSON list: keep only these clips of the blocks")
    ap.add_argument("--min_dur", type=float, default=1.0)
    ap.add_argument("--max_dur", type=float, default=15.0)
    ap.add_argument("--dev_frac", type=float, default=0.05)
    ap.add_argument("--refs", type=Path, default=REPO / "benchmark" / "omnivoice_refs.json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    blocks = [(b.split(":")[0], int(b.split(":")[1])) for b in a.blocks]
    (a.out / "wavs").mkdir(parents=True, exist_ok=True)
    (a.out / "refs").mkdir(parents=True, exist_ok=True)
    banned = test_texts()
    refs = json.loads(a.refs.read_text(encoding="utf-8"))
    ref_ids = {r["id"] for r in refs.values()}
    index = json.loads(Path(a.index).read_text(encoding="utf-8"))
    ref_blocks = {(r["shard"], r["rg"]) for r in index if r["filename"].rsplit(".", 1)[0] in ref_ids}

    rows, skipped = [], {"emotion": 0, "length": 0, "test text": 0}
    want = set(json.loads(a.ids.read_text(encoding="utf-8"))) if a.ids else None
    for r in read_blocks(blocks, want=want):
        uid = r["filename"].rsplit(".", 1)[0]
        dur = float(r["duration"])
        if r["style"] in EMOTIONS and not a.emotions:
            skipped["emotion"] += 1
            continue
        if not a.min_dur <= dur <= a.max_dur:
            skipped["length"] += 1
            continue
        text = frontend_text(r["text"])
        if text in banned:
            skipped["test text"] += 1
            continue
        x = to24k(r["audio"]["bytes"])
        path = a.out / "wavs" / f"{uid}.flac"
        sf.write(path, x, 24000)
        rows.append({"id": uid, "audio_path": str(path.resolve()), "text": text, "language_id": "mni",
                     "instruct": label(r["gender"], r["style"] if a.style_labels else None),
                     "style": r["style"], "duration": len(x) / 24000})
    for r in read_blocks(sorted(ref_blocks), want=ref_ids):
        uid = r["filename"].rsplit(".", 1)[0]
        sf.write(a.out / "refs" / f"{uid}.wav", to24k(r["audio"]["bytes"]), 24000)
    refs_out = {spk: {**v, "wav": f"{v['id']}.wav", "text": frontend_text(v["text"])} for spk, v in refs.items()}
    (a.out / "refs" / "refs.json").write_text(json.dumps(refs_out, ensure_ascii=False, indent=1), encoding="utf-8")

    random.Random(a.seed).shuffle(rows)
    n_dev = max(1, int(len(rows) * a.dev_frac))
    for name, part in (("dev", rows[:n_dev]), ("train", rows[n_dev:])):
        with open(a.out / f"raw_{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in sorted(part, key=lambda r: r["id"]):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(part), "clips, %.1f min" % (sum(r["duration"] for r in part) / 60))
    print("skipped", skipped)


if __name__ == "__main__":
    main()
