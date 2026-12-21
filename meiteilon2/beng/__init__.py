"""Bengali-script Manipuri to Meetei Mayek, from the MeiteiLon LLM project (mayek/, Apache-2.0).

IndicTTS Manipuri has Bengali-script transcripts. On Rasa, which gives each sentence in both
scripts, the conversion differs from the Mayek transcript in 3.8 % of characters (WER 0.194), mostly
spelling conventions (ꯅ / ꯅꯥ). The lexicon and character model are built by the LLM project
(translit_lexicon.pkl, translit_charlm.pkl).
"""
from __future__ import annotations

import pickle
from pathlib import Path


def load_transliterator(work_dir: str | Path):
    from .beng_repair import repair
    from .charlm import CharNgramLM
    from .translit import Transliterator
    work = Path(work_dir)
    with open(work / "translit_lexicon.pkl", "rb") as fh:
        lex = pickle.load(fh)
    tr = Transliterator(lexicon=lex, charlm=CharNgramLM.load(str(work / "translit_charlm.pkl")))
    return lambda text: tr(repair(text))
