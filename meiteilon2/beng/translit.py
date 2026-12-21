"""Bengali-script Manipuri -> Meetei Mayek transliterator.

Why not a 1:1 character table?  Meetei Mayek marks syllable structure that Bengali script leaves
implicit:

* syllable-final consonants use dedicated *lonsum* letters (ꯛ ꯜ ꯝ ꯞ ꯟ ꯠ ꯡ ꯢ).  In Bengali-script
  Manipuri a coda is written either with hasanta (ক্) or, word-finally, as a bare consonant (লৈবাক).
* the velar nasal after the inherent vowel is written with NUNG (ꯀꯪ = kang) but after a vowel sign
  with NGOU LONSUM (ꯃꯁꯤꯡ = masing).  Measured on native Mayek text: 19k vs 150 and 213k vs 0.
* consonants without a lonsum form (s, r, d, g, b, ...) form conjuncts with APUN IYEK (ꯁ꯭ꯇ).
* word-initial clusters are onsets, not codas: প্রদেশ -> ꯄ꯭ꯔꯗꯦꯁ (not ꯞꯔꯗꯦꯁ).

Bengali distinguishes letters that Mayek merges (শ/ষ/স -> ꯁ, ই/ঈ -> ꯏ, ...), so this direction is
deterministic but lossy.  Remaining ambiguities (mid-word bare consonants that are really codas,
spelling conventions) can be resolved with an optional native-Mayek lexicon: candidates are
generated at ambiguous positions and the most frequent attested spelling wins.
"""
from __future__ import annotations

import itertools
import re
import unicodedata
from collections import Counter

from . import script as S

# --- Bengali inventory ------------------------------------------------------
B_VIRAMA = "\u09CD"
B_NUKTA = "\u09BC"
B_ANUSVARA = "\u0982"
B_CANDRABINDU = "\u0981"
B_VISARGA = "\u0983"
B_KHANDA_TA = "\u09CE"
B_AU_LENGTH = "\u09D7"

CONS_MAP = {
    "ক": S.KOK, "খ": S.KHOU, "গ": S.GOK, "ঘ": S.GHOU, "ঙ": S.NGOU,
    "চ": S.CHIL, "ছ": S.CHIL, "জ": S.JIL, "ঝ": S.JHAM, "ঞ": S.NA,
    "ট": S.TIL, "ঠ": S.THOU, "ড": S.DIL, "ঢ": S.DHOU, "ণ": S.NA,
    "ত": S.TIL, "থ": S.THOU, "দ": S.DIL, "ধ": S.DHOU, "ন": S.NA,
    "প": S.PA, "ফ": S.PHAM, "ব": S.BA, "ভ": S.BHAM, "ম": S.MIT,
    "য": S.YANG, "র": S.RAI, "ৰ": S.RAI, "ল": S.LAI, "ৱ": S.WAI,
    "শ": S.SAM, "ষ": S.SAM, "স": S.SAM, "হ": S.HUK,
}
YA_NUKTA = "y~"  # য়: /y/ before a vowel, the i-offglide of a diphthong in coda position
NUKTA_MAP = {"ড": S.RAI, "ঢ": S.RAI, "য": YA_NUKTA}  # ড় ঢ় য়
INDEP_VOWEL_MAP = {
    "অ": S.ATIYA, "আ": S.ATIYA + S.ANAP, "ই": S.I_, "ঈ": S.I_, "উ": S.UN, "ঊ": S.UN,
    "ঋ": S.RAI + S.INAP, "ঌ": S.LAI + S.INAP, "এ": S.ATIYA + S.YENAP, "ঐ": S.ATIYA + S.CHEINAP,
    "ও": S.ATIYA + S.ONAP, "ঔ": S.ATIYA + S.SOUNAP,
}
VSIGN_MAP = {
    "া": S.ANAP, "ি": S.INAP, "ী": S.INAP, "ু": S.UNAP, "ূ": S.UNAP, "ৃ": "R",  # handled specially
    "ে": S.YENAP, "ৈ": S.CHEINAP, "ো": S.ONAP, "ৌ": S.SOUNAP, "ৄ": "R",
}
DIGIT_MAP = {chr(0x09E6 + i): chr(0xABF0 + i) for i in range(10)}

# token kinds
C, V, IV, H, NG, KT, OTHER = "C", "V", "IV", "H", "NG", "KT", "O"


def _tokenize_word(w: str):
    """Bengali word -> list of (kind, value)."""
    toks = []
    i, n = 0, len(w)
    while i < n:
        ch = w[i]
        nxt = w[i + 1] if i + 1 < n else ""
        if ch in CONS_MAP:
            if nxt == B_NUKTA and ch in NUKTA_MAP:
                toks.append((C, NUKTA_MAP[ch]))
                i += 2
                continue
            toks.append((C, CONS_MAP[ch]))
        elif ch in ("ড়", "ঢ়"):
            toks.append((C, S.RAI))
        elif ch == "য়":
            toks.append((C, YA_NUKTA))
        elif ch in VSIGN_MAP:
            toks.append((V, VSIGN_MAP[ch]))
        elif ch == B_AU_LENGTH:
            # stray au length mark: treat as SOUNAP if after e-sign, else drop
            if toks and toks[-1] == (V, S.YENAP):
                toks[-1] = (V, S.SOUNAP)
        elif ch in INDEP_VOWEL_MAP:
            toks.append((IV, INDEP_VOWEL_MAP[ch]))
        elif ch == B_VIRAMA:
            toks.append((H, ""))
        elif ch in (B_ANUSVARA,):
            toks.append((NG, ""))
        elif ch == B_KHANDA_TA:
            toks.append((KT, S.TIL_L))
        elif ch in (B_CANDRABINDU, B_NUKTA, B_VISARGA):
            pass  # no Mayek counterpart in modern orthography
        elif ch in DIGIT_MAP:
            toks.append((OTHER, DIGIT_MAP[ch]))
        else:
            toks.append((OTHER, ch))
        i += 1
    return toks


class Transliterator:
    """Rule-based Bengali -> Meetei Mayek transliterator with optional lexicon reranking.

    Parameters
    ----------
    lexicon : Counter of native Mayek word frequencies (optional).  When given, ambiguous positions
        (bare mid-word consonants that may be codas, ꯏ vs ꯢ after vowels) are resolved by picking
        the attested candidate with the highest frequency.
    digits : Bengali digits always become Mayek digits (native Mayek text uses Mayek digits ~14:1
        over ASCII in IndicCorp).  'all_mayek' also converts ASCII digits; 'keep' leaves ASCII as is.
    """

    def __init__(
        self,
        lexicon: Counter | None = None,
        digits: str = "keep",
        max_candidates: int = 64,
        charlm=None,
        charlm_margin: float = 2.0,
        coda_mode: str = "parse",
        noaa_all: bool = False,
        o_glide: bool = True,
        ba_phala: bool = True,
    ):
        """coda_mode: default for a bare mid-word consonant before a consonant (hasanta omitted):
        'onset' (inherent vowel), 'parse' (right-to-left (C)V(C) syllable parse) or 'after_vsign'
        (syllable parse, but a coda only right after an explicit vowel sign)."""
        self.coda_mode = coda_mode
        self.noaa_all, self.o_glide, self.ba_phala = noaa_all, o_glide, ba_phala
        self.lexicon = lexicon
        self.charlm = charlm
        self.charlm_margin = charlm_margin
        self.digits = digits
        self.max_candidates = max_candidates
        self._cache: dict[str, str] = {}

    # -- core rules ----------------------------------------------------------
    def _render(self, toks, choices: dict[int, str] | None = None) -> tuple[str, list[tuple[int, list[str]]]]:
        """Render tokens to Mayek.  Returns (text, [(position, alternatives), ...]).

        choices maps token index -> alternative decision for ambiguous positions:
          'coda'   : bare mid-word consonant before a consonant: flip the syllable-parse default
                     (onset with inherent vowel <-> lonsum coda)
          'wai'    : ব-phala in a cluster rendered as ꯋ instead of ꯕ (ꯈ꯭ꯋꯥꯏ / ꯈ꯭ꯕꯥꯏ)
          'oatiya' : independent ও after a vowel rendered as ꯑꯣ instead of ꯎ (ꯐꯥꯑꯣꯕ / ꯐꯥꯎꯕ)
          'ilonsum': independent ই (or glide য়) after a vowel rendered as I LONSUM
          'yang': glide য় after a vowel rendered as ꯌ instead of ꯏ
          'noaa': word-final া dropped (ꯍꯥꯏꯅꯥ -> ꯍꯥꯏꯅ, ꯂꯩꯕꯥ -> ꯂꯩꯕ); keyed by the vowel-sign index
        """
        choices = choices or {}
        out: list[str] = []
        amb: list[tuple[int, list[str]]] = []
        n = len(toks)
        pref_coda = self._syllable_codas(toks, self.coda_mode)
        # state: what the previous rendered syllable ended with ('cons' = bare consonant with
        # inherent vowel, 'vowel' = vowel sign / independent vowel, None = start / other)
        prev_end = None
        word_start = True
        i = 0
        while i < n:
            kind, val = toks[i]
            nk = toks[i + 1][0] if i + 1 < n else None
            if kind == C and val == YA_NUKTA:
                prev_tok = toks[i - 1] if i > 0 else None
                after_i = prev_tok is not None and prev_tok[0] == V and prev_tok[1] in (S.INAP, S.YENAP, S.CHEINAP)
                if not word_start and prev_end in ("vowel", "cons") and nk != V and not after_i:
                    # মায়থিবা -> ꯃꯥꯏꯊꯤꯕꯥ, হায় -> ꯍꯥꯏ
                    # native spelling varies between ꯏ (default, ~5x more frequent) and ꯌ
                    # (ꯃꯈꯣꯌꯅꯥ, ꯍꯥꯌꯕꯥ); the lexicon picks per word
                    amb.append((i, ["ilonsum", "yang"]))
                    c = choices.get(i)
                    out.append(S.I_L if c == "ilonsum" else S.YANG if c == "yang" else S.I_)
                    prev_end = "coda"
                    i += 1
                    if nk == H:
                        i += 1
                    continue
                val = S.YANG
            if self.ba_phala and kind == C and val == S.BA and i >= 2 and toks[i - 1][0] == H and toks[i - 2][0] == C:
                # ব-ফলা: native writes both ꯈ꯭ꯋꯥꯏ and ꯈ꯭ꯕꯥꯏ (C+apun+ꯋ 3,955 vs C+apun+ꯕ 3,792 tokens)
                amb.append((i, ["wai"]))
                if choices.get(i) == "wai":
                    val = S.WAI
            if kind == C:
                if nk == V:
                    sign = toks[i + 1][1]
                    if sign == "R":  # vocalic r: C + apun + RAI + INAP
                        out.append(val + S.APUN_IYEK + S.RAI + S.INAP)
                    elif sign == S.ANAP and i + 2 == n and not word_start and (self.noaa_all or val in S.TO_LONSUM):
                        # word-final -া: native text mixes ꯍꯥꯏꯅꯥ / ꯍꯥꯏꯅ, ꯂꯩꯕꯥ / ꯂꯩꯕ (spelling
                        # reform; final ꯕ without ꯥ is 2.4x more frequent); the lexicon picks per word
                        amb.append((i + 1, ["noaa"]))
                        out.append(val if choices.get(i + 1) == "noaa" else val + sign)
                    else:
                        out.append(val + sign)
                    prev_end = "vowel"
                    i += 2
                    word_start = False
                    continue
                if nk == H:
                    after = toks[i + 2][0] if i + 2 < n else None
                    if after == C:
                        nxt_cons = toks[i + 2][1]
                        if word_start or prev_end is None:
                            # onset cluster at word start (প্র, স্ক, ...)
                            out.append(val + S.APUN_IYEK)
                            prev_end = None
                        elif val in S.TO_LONSUM and not (val == S.NGOU and prev_end == "cons"):
                            # coda + onset (native: ꯂꯥꯛꯔꯒꯥ) vs onset cluster (loan: ꯑꯦꯄ꯭ꯔꯤꯜ) is
                            # ambiguous before r/l/y/w; the lexicon decides when available
                            if nxt_cons in (S.RAI, S.LAI, S.WAI) or nxt_cons == YA_NUKTA or nxt_cons == S.YANG:
                                amb.append((i, ["apun"]))
                                if choices.get(i) == "apun":
                                    out.append(val + S.APUN_IYEK)
                                    prev_end = None
                                    i += 2
                                    word_start = False
                                    continue
                            out.append(S.TO_LONSUM[val])
                            prev_end = "coda"
                        elif val == S.NGOU and prev_end == "cons":
                            out.append(S.NUNG)
                            prev_end = "coda"
                        elif val == S.RAI:
                            # reph / r-coda in loanwords: ꯁꯔꯀꯥꯔ
                            out.append(val)
                            prev_end = "coda"
                        elif val == nxt_cons:
                            # geminate of a letter without lonsum form: write it plainly
                            out.append(val + S.APUN_IYEK)
                            prev_end = None
                        else:
                            out.append(val + S.APUN_IYEK)
                            prev_end = None
                        i += 2
                        word_start = False
                        continue
                    # hasanta at word end / before non-consonant
                    out.append(self._coda(val, prev_end))
                    prev_end = "coda"
                    i += 2
                    word_start = False
                    continue
                if nk == NG:
                    out.append(val + S.NUNG)
                    prev_end = "coda"
                    i += 2
                    word_start = False
                    continue
                if nk is None or nk == OTHER:
                    # word-final bare consonant -> coda (লৈবাক -> ꯂꯩꯕꯥꯛ), unless single-letter word
                    if word_start:
                        out.append(val)
                        prev_end = "cons"
                    else:
                        out.append(self._coda(val, prev_end))
                        prev_end = "coda"
                    i += 1
                    word_start = False
                    continue
                # bare consonant before another consonant / vowel: inherent vowel ... usually.
                # Ambiguous if the consonant has a lonsum form, is not word-initial and is followed
                # by a consonant: writers sometimes omit hasanta on codas (পামবা for পাম্বা).
                if (
                    nk == C
                    and not word_start
                    and prev_end in ("vowel", "cons")
                    and val in S.TO_LONSUM
                    and val != S.I_
                ):
                    amb.append((i, ["coda"]))
                    want_coda = i in pref_coda
                    if choices.get(i) == "coda":
                        want_coda = not want_coda
                    if want_coda:
                        out.append(S.TO_LONSUM[val])
                        prev_end = "coda"
                        i += 1
                        continue
                out.append(val)
                prev_end = "cons"
                i += 1
                word_start = False
                continue
            if kind == IV:
                if val == S.I_ and prev_end in ("vowel", "cons") and not word_start:
                    amb.append((i, ["ilonsum"]))
                    out.append(S.I_L if choices.get(i) == "ilonsum" else S.I_)
                    prev_end = "coda"
                elif self.o_glide and val == S.ATIYA + S.ONAP and prev_end in ("vowel", "cons") and not word_start and nk in (C, None):
                    # ও after a vowel is the glide ꯎ in native spelling (ꯐꯥꯎꯕ; V+ꯎ+C 33.5K vs
                    # V+ꯑꯣ+C 16.8K tokens); the lexicon may pick ꯑꯣ per word
                    amb.append((i, ["oatiya"]))
                    out.append(val if choices.get(i) == "oatiya" else S.UN)
                    prev_end = "coda"
                else:
                    out.append(val)
                    prev_end = "vowel" if val != S.ATIYA else "cons"
                    if nk == NG:
                        # native: ꯑꯪ, ꯏꯪ (7.2K tokens vs 159 for ꯏꯡ), ꯎꯪ; but ꯑꯥꯡ, ꯑꯣꯡ
                        out.append(S.NUNG if val in (S.ATIYA, S.I_, S.UN) else S.NGOU_L)
                        prev_end = "coda"
                        i += 1
                word_start = False
                i += 1
                continue
            if kind == V:  # vowel sign without consonant (orphan): attach to ATIYA
                sign = val if val != "R" else S.INAP
                out.append(S.ATIYA + sign)
                prev_end = "vowel"
                i += 1
                word_start = False
                continue
            if kind == NG:
                if prev_end == "cons":
                    out.append(S.NUNG)
                else:
                    out.append(S.NGOU_L)
                prev_end = "coda"
                i += 1
                continue
            if kind == KT:
                out.append(S.TIL_L)
                prev_end = "coda"
                i += 1
                word_start = False
                continue
            if kind == H:  # stray hasanta
                i += 1
                continue
            # OTHER
            out.append(val)
            prev_end = None
            word_start = True
            i += 1
        return "".join(out), amb

    @staticmethod
    def _syllable_codas(toks, mode: str = "parse") -> set[int]:
        """Positions of bare consonants that a (C)V(C) syllable parse makes codas.

        Bengali-script Manipuri usually omits the hasanta on codas (থোকপা = ꯊꯣꯛꯄꯥ, মতমদা = ꯃꯇꯝꯗ).
        Parsing right to left: a consonant directly before an onset is a coda; a consonant directly
        before a coda is an onset with its inherent vowel; the first letter of a word is an onset.
        Only consonants with a lonsum form can be codas.
        """
        n = len(toks)
        codas: set[int] = set()
        if mode == "onset":
            return codas

        def is_coda(j):
            if j in codas:
                return True
            k, v = toks[j]
            if k != C:
                return False
            nxt = toks[j + 1][0] if j + 1 < n else None
            if nxt is None or nxt == OTHER:  # word-final bare consonant
                return True
            if nxt == H:  # explicit hasanta: coda if it has a lonsum form
                return v in S.TO_LONSUM
            return False

        for j in range(n - 2, 0, -1):
            k, v = toks[j]
            if k != C or v == YA_NUKTA or v not in S.TO_LONSUM or v == S.I_:
                continue
            if toks[j + 1][0] != C or toks[j - 1][0] == OTHER:
                continue
            if toks[j - 1] == (IV, S.ATIYA):  # prefix ꯑ-: onset (ꯑꯃꯁꯨꯡ; 92.7K vs 1.3K native tokens)
                continue
            if mode == "after_vsign" and not (toks[j - 1][0] == V or (toks[j - 1][0] == IV and toks[j - 1][1] != S.ATIYA)):
                continue
            if not is_coda(j + 1):
                codas.add(j)
        return codas

    @staticmethod
    def _coda(val: str, prev_end) -> str:
        if val == S.NGOU:
            return S.NUNG if prev_end == "cons" else S.NGOU_L
        return S.TO_LONSUM.get(val, val)

    # -- public API ----------------------------------------------------------
    def word(self, w: str) -> str:
        if w in self._cache:
            return self._cache[w]
        toks = _tokenize_word(w)
        base, amb = self._render(toks)
        best = base
        if (self.lexicon is not None or self.charlm is not None) and amb:
            lex = self.lexicon or {}
            best_f = lex.get(base, 0)
            lm_best = self.charlm.logprob(base) if self.charlm is not None else None
            lm_choice, lm_choice_lp = base, lm_best
            opts_per_pos = [[(p, None)] + [(p, a) for a in alts] for p, alts in amb]
            for combo in itertools.islice(itertools.product(*opts_per_pos), self.max_candidates):
                ch = {p: c for p, c in combo if c}
                if not ch:
                    continue
                cand, _ = self._render(toks, ch)
                f = lex.get(cand, 0)
                if f > best_f * 2 and f >= 3:  # need clear evidence to override the rules
                    best, best_f = cand, f
                if self.charlm is not None:
                    lp = self.charlm.logprob(cand)
                    if lp > lm_choice_lp:
                        lm_choice, lm_choice_lp = cand, lp
            # exact lexicon evidence wins; otherwise trust the char LM only with a clear margin
            if best == base and self.charlm is not None and lm_choice != base:
                if lm_choice_lp - lm_best > self.charlm_margin:
                    best = lm_choice
        if len(self._cache) < 2_000_000:
            self._cache[w] = best
        return best

    _BENG_RUN = re.compile("[\u0980-\u09FF]+")

    _ZW = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")

    def __call__(self, text: str) -> str:
        text = self._ZW.sub("", unicodedata.normalize("NFC", text))
        out = self._BENG_RUN.sub(lambda m: self.word(m.group(0)), text)
        out = out.replace("\u0964", S.CHEIKHEI).replace("\u0965", S.CHEIKHEI)
        if self.digits == "all_mayek":  # also convert ASCII digits
            out = S.to_mayek_digits(out)
        return out


_default = None


def beng_to_mayek(text: str) -> str:
    global _default
    if _default is None:
        _default = Transliterator()
    return _default(text)
