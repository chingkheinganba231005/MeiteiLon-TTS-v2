"""Meetei Mayek Unicode utilities: character classes, normalization, script detection.

Blocks
------
* Meetei Mayek            U+ABC0–U+ABFF
* Meetei Mayek Extensions U+AAE0–U+AAFF (historical / Sanskrit letters, rare in modern text)
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

# ---------------------------------------------------------------------------
# Character inventory
# ---------------------------------------------------------------------------
# Full consonant letters (Iyek Ipee + Lom Iyek) and the two independent vowels
KOK, SAM, LAI, MIT, PA, NA, CHIL, TIL, KHOU, NGOU, THOU, WAI, YANG, HUK, UN, I_, PHAM, ATIYA = (
    "\uABC0\uABC1\uABC2\uABC3\uABC4\uABC5\uABC6\uABC7\uABC8\uABC9\uABCA\uABCB\uABCC\uABCD\uABCE\uABCF\uABD0\uABD1"
)
GOK, JHAM, RAI, BA, JIL, DIL, GHOU, DHOU, BHAM = "\uABD2\uABD3\uABD4\uABD5\uABD6\uABD7\uABD8\uABD9\uABDA"
# Lonsum (syllable-final) letters
KOK_L, LAI_L, MIT_L, PA_L, NA_L, TIL_L, NGOU_L, I_L = "\uABDB\uABDC\uABDD\uABDE\uABDF\uABE0\uABE1\uABE2"
# Vowel signs (Cheitap)
ONAP, INAP, ANAP, YENAP, SOUNAP, UNAP, CHEINAP, NUNG = "\uABE3\uABE4\uABE5\uABE6\uABE7\uABE8\uABE9\uABEA"
CHEIKHEI = "\uABEB"  # full stop
LUM_IYEK = "\uABEC"  # tone mark
APUN_IYEK = "\uABED"  # virama / conjunct joiner
MAYEK_DIGITS = "".join(chr(c) for c in range(0xABF0, 0xABFA))

CONSONANTS = (
    KOK + SAM + LAI + MIT + PA + NA + CHIL + TIL + KHOU + NGOU + THOU + WAI + YANG + HUK + PHAM
    + GOK + JHAM + RAI + BA + JIL + DIL + GHOU + DHOU + BHAM
)
INDEPENDENT_VOWELS = UN + I_ + ATIYA
LONSUM = KOK_L + LAI_L + MIT_L + PA_L + NA_L + TIL_L + NGOU_L + I_L
VOWEL_SIGNS = ONAP + INAP + ANAP + YENAP + SOUNAP + UNAP + CHEINAP
# full letter -> lonsum form
TO_LONSUM = {KOK: KOK_L, LAI: LAI_L, MIT: MIT_L, PA: PA_L, NA: NA_L, TIL: TIL_L, NGOU: NGOU_L, I_: I_L}
FROM_LONSUM = {v: k for k, v in TO_LONSUM.items()}

_MTEI_RANGES = ((0xABC0, 0xABFF), (0xAAE0, 0xAAFF))
_BENG_RANGE = (0x0980, 0x09FF)


def is_mayek(ch: str) -> bool:
    o = ord(ch)
    return any(a <= o <= b for a, b in _MTEI_RANGES)


def is_mayek_letter_or_mark(ch: str) -> bool:
    """Mayek code point that is part of a word (letters + signs), i.e. not digit/punct."""
    o = ord(ch)
    if 0xABC0 <= o <= 0xABEA or o in (0xABEC, 0xABED):
        return True
    if 0xAAE0 <= o <= 0xAAEF or 0xAAF2 <= o <= 0xAAF6:
        return True
    return False


def is_bengali(ch: str) -> bool:
    return _BENG_RANGE[0] <= ord(ch) <= _BENG_RANGE[1]


def char_script(ch: str) -> str:
    o = ord(ch)
    if any(a <= o <= b for a, b in _MTEI_RANGES):
        if 0xABF0 <= o <= 0xABF9:
            return "Digit"
        if o in (0xABEB, 0xAAF0, 0xAAF1):
            return "Punct"
        return "Mtei"
    if 0x0980 <= o <= 0x09FF:
        if 0x09E6 <= o <= 0x09EF:
            return "Digit"
        return "Beng"
    if 0x0900 <= o <= 0x097F:
        if o in (0x0964, 0x0965):  # danda / double danda are shared punctuation
            return "Punct"
        return "Deva"
    if ch.isspace():
        return "Space"
    cat = unicodedata.category(ch)
    if cat == "Nd":
        return "Digit"
    if cat.startswith("L"):
        if "LATIN" in unicodedata.name(ch, ""):
            return "Latn"
        return "OtherLetter"
    if cat.startswith("M"):
        return "Mark"
    if cat.startswith("P") or cat.startswith("S"):
        return "Punct"
    return "Other"


def script_profile(text: str) -> dict[str, float]:
    """Fraction of *letters* belonging to each script (digits, punctuation, space ignored)."""
    c = Counter(char_script(ch) for ch in text)
    letters = {k: v for k, v in c.items() if k in ("Mtei", "Beng", "Latn", "Deva", "OtherLetter", "Mark")}
    total = sum(letters.values())
    if total == 0:
        return {}
    return {k: v / total for k, v in letters.items()}


def mayek_purity(text: str) -> float:
    """Share of letters that are Meetei Mayek (1.0 = pure Mayek)."""
    p = script_profile(text)
    return p.get("Mtei", 0.0) if p else 0.0


def dominant_script(text: str) -> str | None:
    p = script_profile(text)
    if not p:
        return None
    return max(p.items(), key=lambda kv: kv[1])[0]


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
_ZW = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_WS = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
_DANDA = re.compile("[\u0964\u0965|]")  # Devanagari/Bengali danda, pipe used as danda


def normalize(
    text: str,
    *,
    danda_to_cheikhei: bool = True,
    drop_zero_width: bool = True,
    collapse_whitespace: bool = True,
    fix_lonsum_i: bool = False,
) -> str:
    """Canonical text normalization for Mayek text.

    * Unicode NFC
    * Bengali/Devanagari danda (and a free-standing '|') -> Mayek CHEIKHEI '꯫'
    * zero-width characters removed (ZWJ/ZWNJ carry no meaning in Mayek)
    * whitespace collapsed
    * optional: syllable-final letter I (ꯏ) after a vowel -> I LONSUM (ꯢ).  Both spellings occur in
      the wild (ꯑꯣꯏ / ꯑꯣꯢ).  Off by default so that raw corpus statistics stay honest; used for
      evaluation in a 'normalized' setting.
    """
    t = unicodedata.normalize("NFC", text)
    if drop_zero_width:
        t = _ZW.sub("", t)
    if danda_to_cheikhei:
        t = _DANDA.sub(CHEIKHEI, t)
    if fix_lonsum_i:
        t = re.sub(f"(?<=[{VOWEL_SIGNS}{ATIYA}{CONSONANTS}]){I_}(?![{VOWEL_SIGNS}{APUN_IYEK}])", I_L, t)
    if collapse_whitespace:
        t = "\n".join(_WS.sub(" ", line).strip() for line in t.split("\n"))
    return t


# ---------------------------------------------------------------------------
# Numerals
# ---------------------------------------------------------------------------
_TO_MAYEK_DIGIT = str.maketrans("0123456789", MAYEK_DIGITS)
_BENG_DIGITS = "".join(chr(c) for c in range(0x09E6, 0x09F0))
_DEVA_DIGITS = "".join(chr(c) for c in range(0x0966, 0x0970))
_TO_ASCII_DIGIT = str.maketrans(MAYEK_DIGITS + _BENG_DIGITS + _DEVA_DIGITS, "0123456789" * 3)


def to_mayek_digits(text: str) -> str:
    return text.translate(_TO_MAYEK_DIGIT)


def to_ascii_digits(text: str) -> str:
    return text.translate(_TO_ASCII_DIGIT)


# ---------------------------------------------------------------------------
# Words / graphemes
# ---------------------------------------------------------------------------
MAYEK_WORD_RE = re.compile("[\uABC0-\uABEA\uABEC\uABED\uAAE0-\uAAEF\uAAF2-\uAAF6]+")


def mayek_words(text: str) -> list[str]:
    return MAYEK_WORD_RE.findall(text)


def mayek_graphemes(word: str) -> list[str]:
    """Split a Mayek word into orthographic syllable units (aksharas).

    A unit is: base letter + (APUN + letter)* + vowel signs/marks.  Lonsum letters are their own
    units attached to the preceding one as a coda, so the returned units are *syllables*:
    onset cluster + vowel signs + optional coda (lonsum letters).
    """
    units: list[str] = []
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        if ch in LONSUM and units:
            units[-1] += ch  # coda attaches to the current syllable
            i += 1
            continue
        u = ch
        i += 1
        while i < n:
            c = word[i]
            if c == APUN_IYEK and i + 1 < n:
                u += c + word[i + 1]
                i += 2
            elif c in VOWEL_SIGNS or c in (NUNG, LUM_IYEK) or (0xAAEB <= ord(c) <= 0xAAEF) or c in "\uAAF5\uAAF6":
                u += c
                i += 1
            else:
                break
        units.append(u)
    return units
