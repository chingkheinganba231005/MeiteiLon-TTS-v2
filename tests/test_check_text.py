import json

import pytest

from meiteilon2.omni.check_text import wrong_ids, write_clean


def test_wrong_clips_are_dropped(tmp_path):
    raw, chk = tmp_path / "raw_train.jsonl", tmp_path / "check.jsonl"
    raw.write_text("".join(json.dumps({"id": i, "text": "\uabc3\uabc5"}, ensure_ascii=False) + "\n" for i in "abc"), encoding="utf-8")
    chk.write_text("".join(json.dumps({"id": i, "cer": c}) + "\n" for i, c in (("a", 0.05), ("b", 0.84), ("c", 0.67))), encoding="utf-8")
    wrong = wrong_ids(chk)
    assert wrong == {"b"}
    assert write_clean([raw], wrong, tmp_path / "clean") == {"raw_train.jsonl": (2, 1)}
    kept = [json.loads(x) for x in (tmp_path / "clean" / "raw_train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in kept] == ["a", "c"] and kept[0]["text"] == "\uabc3\uabc5"
    with pytest.raises(SystemExit):
        write_clean([raw], wrong, tmp_path)


def test_no_check_file_means_nothing_wrong(tmp_path):
    assert wrong_ids(tmp_path / "none.jsonl") == set()
