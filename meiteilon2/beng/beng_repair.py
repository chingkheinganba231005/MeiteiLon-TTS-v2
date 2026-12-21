"""Repair legacy-font conversion damage in Bengali-script Manipuri text.

Much Bengali-script Manipuri online (news sites in particular) was typed in pre-Unicode fonts and
converted later.  The conversions left systematic damage.  Measured on the MWirelabs corpus:

* ``ঃ`` (visarga) standing in for ``ন্``: প্রসিদেঃট -> প্রসিদেন্ট.  Up to 40% of sentences in
  affected blocks.
* vowel sign AU (``ৌ``) lost and rendered as ``ে``: থেরম -> থৌরম.  Whole blocks of the corpus
  contain *no* ``ৌ`` at all, while clean blocks have it in 50–80% of sentences.
* pre-base vowel signs and ra-phala stored in visual order: পে্রস -> প্রেস, এপি্রল -> এপ্রিল,
  ইন্িদয়া -> ইন্দিয়া.
* ``অা`` typed for ``আ``, and stray zero-width joiners splitting words.
* Latin letters inside Bengali words: unmapped legacy glyphs.  The mapping is systematic and was
  recovered from the data by choosing, for each Latin letter, the Bengali letter that turns the
  most damaged words into words attested in clean text: o->ণ (মoিপুর, 62k), i->ট (রিপোর্i),
  t->ত (মtুং), r->ন্ড (ইংলেrগী), c->জ (ওcা), l->ড (এlুকেসন), e->ঞ্চ.
* reph / ya-phala stored after the vowel sign (পাটর্ি -> পার্টি, টু্যট -> ট্যুট): a virama directly
  after a vowel sign is never valid Unicode, so these are safe to reorder.

Fixes are deterministic regex rules, plus a lexicon-guided AU restoration that is only applied to
text flagged as AU-lossy (see ``AuRestorer``).
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

CONS = "\u0995-\u09B9\u09DC\u09DD\u09DF\u09F0\u09F1"  # consonant letters (incl. ড় ঢ় য় ৰ ৱ)
C = f"[{CONS}]\u09BC?"  # consonant (+ optional nukta)
PRE_BASE = "\u09BF\u09C7\u09C8"  # ি ে ৈ (drawn before the consonant)
MATRA = "\u09BE-\u09C4\u09C7\u09C8\u09CB\u09CC"
VIRAMA = "\u09CD"

_ZW = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_RA_PHALA_AFTER_MATRA = re.compile(f"({C})([{PRE_BASE}])\u09CD([রৰয])")  # পে্রস -> প্রেস
_VISARGA_FOR_N = re.compile(f"(?<=[{CONS}{MATRA}\u0985-\u0994])\u0983(?=[{CONS}{MATRA}])")
_ORPHAN_PRE_BASE_AFTER_VIRAMA = re.compile(f"\u09CD([{PRE_BASE}])({C})")  # ন্িদ -> ন্দি
_A_AA = re.compile("\u0985\u09BE")  # অা -> আ
_E_AA = re.compile("\u09C7\u09BE")  # ে + া -> ো (NFC does this for adjacent marks)
_LATIN_IN_BENG = re.compile(f"[{CONS}{MATRA}\u0985-\u0994][A-Za-z]+[{CONS}{MATRA}]|[A-Za-z][{MATRA}]")


LEGACY_LATIN = {"o": "ণ", "i": "ট", "t": "ত", "r": "ন্ড", "c": "জ", "l": "ড", "e": "ঞ্চ"}
_BENG_CHAR = "\u0980-\u09FF"
_LATIN_GLUED = re.compile(f"(?<=[{_BENG_CHAR}])[oitrcle](?=[{_BENG_CHAR}])|(?<=[{_BENG_CHAR}])[oitrcle](?![A-Za-z])|(?<![A-Za-z])[oitrcle](?=[{_BENG_CHAR}])")
_REPH_AFTER = re.compile(f"({C})র্([{MATRA}])")  # পাটর্ি -> পার্টি
_PHALA_AFTER_U = re.compile(f"({C})([ুূ])্([যর])")  # টু্যট -> ট্যুট


def repair(text: str) -> str:
    t = unicodedata.normalize("NFC", text)
    t = _ZW.sub("", t)
    if re.search("[A-Za-z]", t):
        t = _LATIN_GLUED.sub(lambda m: LEGACY_LATIN[m.group(0)], t)
    t = _REPH_AFTER.sub(lambda m: "র্" + m.group(1) + m.group(2), t)
    t = _PHALA_AFTER_U.sub(lambda m: m.group(1) + VIRAMA + m.group(3) + m.group(2), t)
    t = _A_AA.sub("আ", t)
    t = _E_AA.sub("ো", t)
    t = _VISARGA_FOR_N.sub("ন্", t)
    t = _ORPHAN_PRE_BASE_AFTER_VIRAMA.sub(lambda m: VIRAMA + m.group(2) + m.group(1), t)
    t = _RA_PHALA_AFTER_MATRA.sub(lambda m: m.group(1) + VIRAMA + m.group(3) + m.group(2), t)
    return unicodedata.normalize("NFC", t)


def has_font_garbage(text: str) -> bool:
    """Latin letters glued inside Bengali words, or orphan vowel signs at word start."""
    if _LATIN_IN_BENG.search(text):
        return True
    if re.search(f"(^|\\s)[{MATRA}\u0982]", text):
        return True
    return False


_BENG_WORD = re.compile("[\u0980-\u09FF]+")


class AuRestorer:
    """Restore vowel sign AU (ৌ) in text whose conversion collapsed it to E (ে).

    Built from a lexicon of *clean* text, i.e. text from blocks where ৌ is present at a normal rate.
    For each word containing ে, every subset of its ে signs (up to 3) is tried as ৌ and the most
    frequent clean form is chosen, but only with clear evidence (>= ratio x and >= min_count).
    """

    def __init__(self, clean_lexicon: Counter, ratio: float = 3.0, min_count: int = 5):
        self.lex = clean_lexicon
        self.ratio = ratio
        self.min_count = min_count
        self._cache: dict[str, str] = {}

    def word(self, w: str) -> str:
        if "ে" not in w:
            return w
        if w in self._cache:
            return self._cache[w]
        idx = [i for i, ch in enumerate(w) if ch == "ে"][:3]
        best, best_f = w, self.lex.get(w, 0)
        for mask in range(1, 1 << len(idx)):
            chars = list(w)
            for b, i in enumerate(idx):
                if mask >> b & 1:
                    chars[i] = "ৌ"
            cand = "".join(chars)
            f = self.lex.get(cand, 0)
            if f >= self.min_count and f > max(best_f, 1) * self.ratio:
                best, best_f = cand, f
        self._cache[w] = best
        return best

    def __call__(self, text: str) -> str:
        return _BENG_WORD.sub(lambda m: self.word(m.group(0)), text)


def flag_au_lossy(texts: list[str], window: int = 400, threshold: float = 0.02) -> list[bool]:
    """Flag sentences inside contiguous blocks where ৌ is (almost) absent.

    Corpus files keep the original order of their sources, so a rolling window over neighbouring
    sentences estimates the per-source AU rate.  Clean Manipuri has ৌ in a large share of
    sentences (it is in very common words such as থৌরম, হৌজিক, তৌবা), so a rate below
    ``threshold`` over a window means the conversion destroyed it.
    """
    n = len(texts)
    has = [1 if ("ৌ" in t) else 0 for t in texts]
    beng = [1 if _BENG_WORD.search(t) else 0 for t in texts]
    pref_h = [0]
    pref_b = [0]
    for h, b in zip(has, beng):
        pref_h.append(pref_h[-1] + h)
        pref_b.append(pref_b[-1] + b)
    flags = []
    half = window // 2
    for i in range(n):
        a, z = max(0, i - half), min(n, i + half)
        nb = pref_b[z] - pref_b[a]
        rate = (pref_h[z] - pref_h[a]) / nb if nb else 1.0
        flags.append(rate < threshold)
    return flags
