import json
from pathlib import Path

from meiteilon2.baselines.v1_rate import group

RATE = Path(__file__).resolve().parents[1] / "assets" / "v1_rate.json"


def test_groups_split_read_aloud_text_from_the_rest():
    assert group("NEWS") == group("wiki") == group("BOOK") == group("CONV") == "reading"
    assert group("HAPPY") == group("PROPER NOUN") == group("ALEXA") == "other"


def test_measured_rate_covers_both_voices_and_is_near_one():
    r = json.loads(RATE.read_text(encoding="utf-8"))
    for spk in "FM":
        for g in ("reading", "other"):
            key = f"{spk} {g}"  # the key V1TTS builds from the speaker and style
            assert 0.9 < r["ratio"][key] < 1.1 and r["clips"][key] >= 300
