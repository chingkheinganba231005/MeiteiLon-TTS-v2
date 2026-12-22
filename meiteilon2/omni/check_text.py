"""Does each clip say its text? Finds clips with the wrong text attached.

A few Rasa training clips carry the text of another clip (3 of 2,291 checked, docs/FINDINGS.md 12).
A model trained on them learns to say something else than what is written. MeiteiLon STT transcribes every clip; a clip whose
transcript differs from its text by more than `--max_cer` of the characters is listed as wrong.

  python -m meiteilon2.omni.check_text raw_train.jsonl [raw_dev.jsonl ...] --out text_check.jsonl [--clean DIR]

Input lines are those of `prepare_rasa` ("id", "audio_path", "text"). The output has one line per
clip {"id", "cer", "chars", "heard"}; clips already in it are not done again. `--clean DIR` writes
the same lists without the wrong clips.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

# Clips with the right text have a CER near 0.05, clips with another text start at 0.82. Single names
# spelled another way reach 0.67, one 0.80: losing a rare name costs less than keeping a wrong text.
MAX_CER = 0.75


def load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def wrong_ids(path: Path, max_cer: float = MAX_CER) -> set[str]:
    """Clips whose audio does not say their text."""
    return {i for i, r in load(path).items() if r["cer"] > max_cer}


def write_clean(lists: list[Path], wrong: set[str], out: Path) -> dict[str, tuple[int, int]]:
    """The same lists in `out`, without the wrong clips. Returns kept and dropped counts per list."""
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for p in lists:
        if (out / p.name).resolve() == p.resolve():
            raise SystemExit(f"--clean would overwrite {p}; choose another folder")
        lines = p.read_text(encoding="utf-8").splitlines()
        keep = [ln for ln in lines if json.loads(ln)["id"] not in wrong]
        (out / p.name).write_text("".join(ln + "\n" for ln in keep), encoding="utf-8")
        counts[p.name] = (len(keep), len(lines) - len(keep))
    return counts


def main() -> None:
    from ..eval.asr import error_counts
    from ..eval.scorecard import asr_input, read16
    from ..eval.stt import MeiteiLonSTT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lists", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max_cer", type=float, default=MAX_CER)
    ap.add_argument("--clean", type=Path, help="folder for the lists without the wrong clips")
    a = ap.parse_args()
    rows = {r["id"]: r for p in a.lists for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}
    done = load(a.out)
    todo = [r for i, r in sorted(rows.items()) if i not in done]
    print(f"{len(rows)} clips, {len(todo)} to do", flush=True)
    stt = MeiteiLonSTT(threads=a.threads)
    with open(a.out, "a", encoding="utf-8") as fh:
        for n, r in enumerate(todo, 1):
            heard = stt.transcribe(asr_input(read16(Path(r["audio_path"]))), 16000)
            e = error_counts(r["text"], heard)
            done[r["id"]] = {"id": r["id"], "cer": round(e["char_errors"] / max(1, e["chars"]), 3), "chars": e["chars"],
                             "heard": heard}
            fh.write(json.dumps(done[r["id"]], ensure_ascii=False) + "\n")
            fh.flush()
            if n % 100 == 0:
                print(f"{n} of {len(todo)}", flush=True)
    wrong, total = collections.Counter(), collections.Counter()
    for i, r in rows.items():
        k = f"{r['instruct'].split(',')[0]}, {r.get('style', '')}"
        total[k] += 1
        wrong[k] += done[i]["cer"] > a.max_cer
    print("\n| clips | all | wrong text |\n|---|---|---|")
    for k in sorted(total):
        print(f"| {k} | {total[k]} | {wrong[k]} |")
    print(f"| all | {sum(total.values())} | {sum(wrong.values())} |")
    if a.clean:
        for name, (kept, dropped) in write_clean(a.lists, wrong_ids(a.out, a.max_cer), a.clean).items():
            print(f"{a.clean / name}: {kept} kept, {dropped} dropped")


if __name__ == "__main__":
    main()
