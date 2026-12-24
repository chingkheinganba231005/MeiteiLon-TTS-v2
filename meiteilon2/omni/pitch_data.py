"""Add each clip's pitch to OmniVoice training data, for `train.py --pitch`.

    python -m meiteilon2.omni.pitch_data DATA_CONFIG OUT_DIR

DATA_CONFIG is the data config the training reads (train and dev lists of data.lst manifests). For every manifest, the
label file is written again under OUT_DIR with "pitch" added to each clip: 4 numbers per audio-code frame (pitch.py:
semitones above 55 Hz in each 10 ms step, -1 unvoiced), from the clip's audio with its speaker's range. The audio-code
shards are not copied: the new manifests point to the same ones. OUT_DIR/data_config.json lists the new manifests.
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np


def speaker_of(label: dict) -> str | None:
    ins = str(label.get("instruct", "")).lower()
    if ins.startswith("female"):
        return "F"
    if ins.startswith("male"):
        return "M"
    parts = str(label.get("id", "")).split("_")
    return parts[1] if len(parts) > 1 and parts[1] in ("F", "M") else None


def frame_counts(tar_path: str) -> dict[str, int]:
    out = {}
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            if m.name.endswith(".npy"):
                arr = np.load(io.BytesIO(t.extractfile(m).read()), allow_pickle=False)
                out[m.name[:-4]] = int(arr.shape[-1])
    return out


def main() -> None:
    import librosa
    from .pitch import frame_pitch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_config", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.data_config.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    done = 0
    for split in ("train", "dev"):
        for group in cfg.get(split, []):
            new_lists = []
            for lst in group["manifest_path"]:
                lst = Path(lst)
                name = lst.parent.name
                (a.out / name / "txts").mkdir(parents=True, exist_ok=True)
                lines = []
                for row in lst.read_text().splitlines():
                    if not row.strip():
                        continue
                    tar, jsonl, *rest = row.split()
                    frames = frame_counts(tar)
                    new_jsonl = a.out / name / "txts" / Path(jsonl).name
                    with open(jsonl, encoding="utf-8") as f, open(new_jsonl, "w", encoding="utf-8") as g:
                        for line in f:
                            if not line.strip():
                                continue
                            lab = json.loads(line)
                            n = frames.get(lab["id"])
                            if n is None:
                                continue
                            x, _ = librosa.load(lab["audio_path"], sr=16000)
                            p = frame_pitch(x, n, speaker_of(lab))
                            lab["pitch"] = [round(float(v), 2) for v in p.reshape(-1)]
                            g.write(json.dumps(lab, ensure_ascii=False) + "\n")
                            done += 1
                    lines.append(" ".join([tar, str(new_jsonl)] + rest))
                new_lst = a.out / name / "data.lst"
                new_lst.write_text("\n".join(lines) + "\n")
                new_lists.append(str(new_lst))
            group["manifest_path"] = new_lists
    (a.out / "data_config.json").write_text(json.dumps(cfg, indent=1))
    print(f"{done} clips with pitch; data config: {a.out / 'data_config.json'}")


if __name__ == "__main__":
    main()
