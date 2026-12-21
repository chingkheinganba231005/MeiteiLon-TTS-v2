"""Build the scorecard's test sets of text from outside Rasa (no recordings exist for them).

    python scripts/make_testsets.py --flores <flores_plus>/devtest/mni_Mtei.jsonl --conv in22_conv_mni_mtei.txt

* benchmark/flores60.json: 60 FLORES+ devtest sentences, written by professional translators
  (Wikinews, Wikivoyage, Wikibooks). Reading style, with numbers, names and loanwords. CC BY-SA 4.0.
* benchmark/conv40.json: 40 lines of AI4Bharat IN22-Conv, everyday conversation translated by
  native speakers. CC BY 4.0.
* benchmark/para12.json: 12 paragraphs of 3 to 5 consecutive FLORES+ sentences from the same
  article. They test paragraph reading: one sentence must flow into the next.

The choice is fixed by a seed, and the sentences in flores60 and para12 do not overlap. Text with
Latin letters is left out: v1 cannot read it, and the comparison should be on Meitei Mayek. Text
with digits stays in, because numbers are part of real reading. Speakers alternate F and M.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LATIN = re.compile(r"[A-Za-z]")


def words(t: str) -> int:
    return len(t.split())


def ok(t: str, lo: int, hi: int) -> bool:
    return not LATIN.search(t) and lo <= words(t) <= hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flores", required=True)
    ap.add_argument("--conv", required=True)
    ap.add_argument("--out", default=str(ROOT / "benchmark"))
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)

    rows = [json.loads(line) for line in open(a.flores, encoding="utf-8")]
    by_url = defaultdict(list)
    for r in rows:
        by_url[r["url"]].append(r)
    # paragraphs first: articles with 3+ usable consecutive sentences
    urls = sorted(u for u, rs in by_url.items() if len(rs) >= 3)
    rng.shuffle(urls)
    paras, used = [], set()
    for u in urls:
        rs = sorted(by_url[u], key=lambda r: int(r["id"]))
        run = [r for r in rs if ok(r["text"], 4, 30)][:5]
        if len(run) < 3 or sum(words(r["text"]) for r in run) > 90:
            continue
        k = len(paras)
        paras.append({"id": f"para_{k:02d}", "text": " ".join(r["text"].strip() for r in run),
                      "speaker": "FM"[k % 2], "style": "NEWS", "source": "flores_plus devtest",
                      "flores_ids": [r["id"] for r in run], "n_sentences": len(run)})
        used.update(r["id"] for r in run)
        if len(paras) == 12:
            break
    pool = [r for r in rows if r["id"] not in used and ok(r["text"], 5, 30)]
    rng.shuffle(pool)
    flores = [{"id": f"flores_{int(r['id']):04d}", "text": r["text"].strip(), "speaker": "FM"[k % 2],
               "style": "NEWS", "source": "flores_plus devtest", "domain": r.get("domain")}
              for k, r in enumerate(pool[:60])]

    lines = [x.strip() for x in open(a.conv, encoding="utf-8") if x.strip()]
    cands = [(i, t) for i, t in enumerate(lines) if ok(t, 3, 25)]
    rng.shuffle(cands)
    conv = [{"id": f"conv_{i:04d}", "text": t, "speaker": "FM"[k % 2], "style": "CONV", "source": "IN22-Conv"}
            for k, (i, t) in enumerate(cands[:40])]

    for name, items in (("flores60", flores), ("conv40", conv), ("para12", paras)):
        (out / f"{name}.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        n = sum(words(it["text"]) for it in items)
        print(f"{name}: {len(items)} items, {n} words, {n / len(items):.1f} words each")


if __name__ == "__main__":
    main()
