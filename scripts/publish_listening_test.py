"""Put the listening test online as a free static Hugging Face Space, sending answers to a Google Form.

    python scripts/publish_listening_test.py --form "https://docs.google.com/forms/d/e/<id>/viewform?usp=pp_url&entry.<n>=x"

`--form` is the form's pre-filled link (Get pre-filled link, type x, Get link), which names both the
form and the id of its one long-answer question. The page then posts each finished test to that
form as one JSON text, and the form's Google Sheet collects them. Score with
`python scripts/listening_test.py score --responses answers.csv`.

Only listening_test/site is uploaded. key.json (which clip is which system) stays in the
repository.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE = "Chingkheinganba/meiteilon-listening-test"
FORM_RE = re.compile(r"^https://docs\.google\.com/forms/d/e/([A-Za-z0-9_-]+)/(?:viewform|formResponse)\?(?:.*&)?(entry\.\d+)=")

SPACE_README = """---
title: Manipuri listening test
emoji: 🎧
colorFrom: red
colorTo: gray
sdk: static
pinned: false
license: mit
---

A 10-minute blind listening test for native Manipuri speakers: rate how natural Manipuri sentences sound.
Made for [MeiteiLon TTS v2](https://github.com/chingkheinganba231005/MeiteiLon-TTS-v2).
"""


def form_target(link: str) -> dict:
    m = FORM_RE.match(link.strip())
    if not m:
        raise SystemExit("--form must be the form's pre-filled link: "
                         "https://docs.google.com/forms/d/e/<id>/viewform?usp=pp_url&entry.<number>=x")
    return {"url": f"https://docs.google.com/forms/d/e/{m.group(1)}/formResponse", "entry": m.group(2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--form", required=True, help="the Google Form's pre-filled link")
    ap.add_argument("--site", default=str(ROOT / "listening_test" / "site"))
    ap.add_argument("--space", default=SPACE)
    ap.add_argument("--dry_run", action="store_true", help="prepare the folder only")
    a = ap.parse_args()
    target = form_target(a.form)
    site = Path(a.site)
    cfg_path = site / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["collect_form"] = target
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "site"
        shutil.copytree(site, stage)
        (stage / "README.md").write_text(SPACE_README, encoding="utf-8")
        if a.dry_run:
            print(f"[publish] ready in {stage} (dry run): {sorted(p.name for p in stage.iterdir())}")
            return
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.space, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(repo_id=a.space, repo_type="space", folder_path=str(stage),
                          commit_message="Listening test")
    user, name = a.space.split("/")
    print(f"[publish] https://{user.lower()}-{name.lower()}.static.hf.space  (answers -> {target['url']})")


if __name__ == "__main__":
    main()
