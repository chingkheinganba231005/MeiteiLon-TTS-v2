from meiteilon2.omni.dev_loss import FAR_STYLE, relabel
from meiteilon2.omni.labels import STYLES, label


def test_label_names_voice_and_style():
    assert label("F", "CONV") == "female, conversation"
    assert label("male", "BB") == "male, command"
    assert label("female") == label("female", "unknown style") == "female"


def test_relabel_changes_only_what_it_says():
    assert relabel("female, conversation", "given") == "female, conversation"
    assert relabel("female, conversation", "plain") == "female"
    assert relabel("female, conversation", "wrong_style") == "female, news"
    assert relabel("female, conversation", "wrong_voice") == "male, conversation"
    assert relabel("male", "wrong_style") == "male"
    assert relabel("male", "wrong_voice") == "female"


def test_every_style_has_a_different_real_style_as_its_wrong_one():
    styles = set(STYLES.values())
    assert set(FAR_STYLE) == styles
    assert all(FAR_STYLE[s] in styles and FAR_STYLE[s] != s for s in styles)
