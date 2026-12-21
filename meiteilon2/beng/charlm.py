"""Tiny character n-gram language model (interpolated Witten-Bell) over Mayek words.

Used to choose between transliteration candidates for words that are not in the native lexicon
(e.g. inflected forms): ꯄꯥꯡꯊꯣꯛꯈꯤ vs ꯄꯥꯉꯊꯣꯀꯈꯤ.  Trained on word *types* weighted by frequency,
with word-boundary markers, so it is small and fast enough to run per word.
"""
from __future__ import annotations

import math
import pickle
from collections import Counter, defaultdict

BOS, EOS = "\x02", "\x03"


class CharNgramLM:
    def __init__(self, order: int = 6):
        self.order = order
        self.counts: list[dict[str, Counter]] = [defaultdict(Counter) for _ in range(order)]
        self.vocab: set[str] = set()

    def fit(self, words: Counter, weight_fn=lambda c: 1.0 + math.log(c)) -> "CharNgramLM":
        """words: Counter word -> frequency.  Frequencies are dampened (log) so that a handful of
        very frequent function words do not dominate."""
        for w, c in words.items():
            wt = weight_fn(c)
            s = BOS * (self.order - 1) + w + EOS
            for i in range(self.order - 1, len(s)):
                ch = s[i]
                self.vocab.add(ch)
                for n in range(self.order):  # context length n
                    ctx = s[i - n:i]
                    self.counts[n][ctx][ch] += wt
        # freeze to plain dicts with totals / type counts for Witten-Bell
        self._tot = [{ctx: sum(c.values()) for ctx, c in lvl.items()} for lvl in self.counts]
        self._typ = [{ctx: len(c) for ctx, c in lvl.items()} for lvl in self.counts]
        return self

    def prob(self, ctx: str, ch: str) -> float:
        p = 1.0 / (len(self.vocab) + 1)
        for n in range(self.order):
            c = ctx[len(ctx) - n:] if n else ""
            lvl = self.counts[n].get(c)
            if lvl is None:
                break
            tot, typ = self._tot[n][c], self._typ[n][c]
            lam = tot / (tot + typ)
            p = lam * (lvl.get(ch, 0.0) / tot) + (1 - lam) * p
        return p

    def logprob(self, word: str) -> float:
        s = BOS * (self.order - 1) + word + EOS
        lp = 0.0
        for i in range(self.order - 1, len(s)):
            lp += math.log(self.prob(s[i - self.order + 1:i], s[i]))
        return lp

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"order": self.order, "counts": [dict(l) for l in self.counts], "vocab": self.vocab}, f)

    @classmethod
    def load(cls, path: str) -> "CharNgramLM":
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls(d["order"])
        m.counts = [defaultdict(Counter, l) for l in d["counts"]]
        m.vocab = d["vocab"]
        m._tot = [{ctx: sum(c.values()) for ctx, c in lvl.items()} for lvl in m.counts]
        m._typ = [{ctx: len(c) for ctx, c in lvl.items()} for lvl in m.counts]
        return m
