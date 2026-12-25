"""A larger real-speech test set from Rasa's held-out Manipuri test split (v1 never trained on it).

    python scripts/fetch_rasa_test.py --n 300 --items benchmark/rasa300.json --audio data/rasa300

The test files are about 600 MB each, so they are not downloaded: the text columns are read first,
the sentences are chosen, and only the parts holding the chosen recordings are read, into memory.
Audio is kept as 24 kHz FLAC (v1's rate; the scorecard resamples).

Choice: neutral reading styles (WIKI, NEWS, BOOK, CONV), 2 to 15 s, every character readable by the
text normalizer, none of the 40 listening-test sentences, half female and half male, seeded.
Rasa is CC BY 4.0 (AI4Bharat); the dataset is gated, so the audio is not committed.

    python scripts/fetch_rasa_test.py --from_items benchmark/dev150.json --audio data/dev150

fetches the recordings of an existing list instead (any style or length; the list is not rewritten).
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SHARDS = [f"datasets/ai4bharat/Rasa/Manipuri/test-0000{i}-of-00003.parquet" for i in range(3)]
STYLES = ("WIKI", "NEWS", "BOOK", "CONV")
TEXT_COLS = ["filename", "text", "gender", "style", "duration"]


def readable(text: str) -> bool:
    from meiteilon2.frontend.normalize import normalize_text
    norm = normalize_text(text)
    return not norm.unknown and any(c.kind == "word" for c in norm.chunks)


def main() -> None:
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfFileSystem

    from meiteilon2.eval.asr import resample

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--items", default="benchmark/rasa300.json")
    ap.add_argument("--audio", default="data/rasa300")
    ap.add_argument("--exclude", default="benchmark/rasa40.json")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--from_items", help="fetch the recordings of this list instead of choosing sentences")
    a = ap.parse_args()
    wanted = None
    if a.from_items:
        wanted = {it["id"] for it in json.loads((REPO / a.from_items).read_text(encoding="utf-8"))}
    fs = HfFileSystem()
    exclude = {it["id"] for it in json.loads((REPO / a.exclude).read_text(encoding="utf-8"))}
    pool = []  # (shard, row group, row, meta)
    files = {}
    for si, shard in enumerate(SHARDS):
        files[si] = pq.ParquetFile(fs.open(shard, "rb", block_size=1 << 20))
        for g in range(files[si].metadata.num_row_groups):
            t = files[si].read_row_group(g, columns=TEXT_COLS).to_pylist()
            for r, m in enumerate(t):
                if wanted is not None:
                    if m["filename"] in wanted:
                        pool.append((si, g, r, m))
                elif (m["style"] in STYLES and 2.0 <= float(m["duration"]) <= 15.0
                        and m["filename"] not in exclude and readable(m["text"])):
                    pool.append((si, g, r, m))
    rng = random.Random(a.seed)
    chosen = list(pool) if wanted is not None else []
    for gender in ("Female", "Male") if wanted is None else ():
        cand = [p for p in pool if p[3]["gender"] == gender]
        chosen += rng.sample(cand, min(a.n // 2, len(cand)))
    chosen.sort(key=lambda p: (p[0], p[1], p[2]))
    print(f"pool {len(pool)}, chosen {len(chosen)}", flush=True)
    out = REPO / a.audio
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for (si, g) in sorted({(p[0], p[1]) for p in chosen}):
        rows = [p for p in chosen if p[0] == si and p[1] == g]
        audio = files[si].read_row_group(g, columns=["audio"]).column("audio").to_pylist()
        for _, _, r, m in rows:
            path = out / f"{m['filename']}.flac"
            if not path.exists():
                wav, sr = sf.read(io.BytesIO(audio[r]["bytes"]), dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = wav.mean(1)
                sf.write(str(path), np.asarray(resample(wav, sr, 24000), np.float32), 24000, subtype="PCM_16")
            items.append({"id": m["filename"], "speaker": m["gender"][0], "style": m["style"], "text": m["text"].strip()})
        print(f"shard {si} part {g}: {len(rows)} recordings", flush=True)
    items.sort(key=lambda it: it["id"])
    if wanted is not None:
        missing = wanted - {it["id"] for it in items}
        print(f"{len(items)} recordings -> {a.audio}" + (f"; not found: {sorted(missing)}" if missing else ""))
        return
    (REPO / a.items).write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)} items -> {a.items}, audio -> {a.audio}")


if __name__ == "__main__":
    main()
