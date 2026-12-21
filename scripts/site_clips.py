"""Sort the listening test's clips back into one folder per system, named <utterance id>.mp3.

    python scripts/site_clips.py --out bench/site

The clips in listening_test/site/audio have random names; listening_test/key.json says which
system and sentence each one is. Only the scored clips (role "test") are linked; the practice
clips and the attention clip are left out. The result can be scored directly by the scorecard,
which checks the scorecard against v1's published numbers on the very clips listeners will hear.
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=str(ROOT / "listening_test" / "key.json"))
    ap.add_argument("--audio", default=str(ROOT / "listening_test" / "site" / "audio"))
    ap.add_argument("--out", default=str(ROOT / "bench" / "site"))
    a = ap.parse_args()
    key = json.loads(Path(a.key).read_text(encoding="utf-8"))
    n = 0
    for clip, info in key["clips"].items():
        if info.get("role") != "test":
            continue
        src = Path(a.audio) / f"{clip}.mp3"
        dst = Path(a.out) / info["system"] / f"{info['id']}.mp3"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(os.path.relpath(src, dst.parent), dst)
        n += 1
    print(f"{n} clips -> {a.out}: " + ", ".join(sorted(p.name for p in Path(a.out).iterdir())))


if __name__ == "__main__":
    main()
