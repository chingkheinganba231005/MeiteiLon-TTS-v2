"""The label OmniVoice reads before it speaks: who, and in which speaking style.

OmniVoice was trained with free-form descriptions ("female, low pitch") between its instruct
markers. v2 adds the speaking style of the Rasa recording, so the melody of a news reader, a
conversation and an angry voice are not averaged into one: "female, conversation".
"""
from __future__ import annotations

STYLES = {
    "CONV": "conversation", "NEWS": "news", "WIKI": "reading", "BOOK": "story", "PROPER NOUN": "names",
    "ALEXA": "command", "UMANG": "command", "BB": "command", "DIGI": "command",
    "HAPPY": "happy", "SAD": "sad", "ANGER": "angry", "FEAR": "afraid", "DISGUST": "disgusted",
    "SURPRISE": "surprised",
}


def label(gender: str, style: str | None = None) -> str:
    who = "female" if gender.lower().startswith("f") else "male"
    how = STYLES.get((style or "").upper())
    return f"{who}, {how}" if how else who


def allow_free_labels() -> None:
    """OmniVoice's generate() only accepts its own fixed list of descriptions; let ours through."""
    import omnivoice.models.omnivoice as ov
    ov._resolve_instruct = lambda instruct, *args, **kwargs: instruct
