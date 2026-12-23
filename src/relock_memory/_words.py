"""Words for search: what makes "refunds", "refunded" and "refund" the same word.

:func:`tokenize` splits text into words as written. :func:`search_terms` also brings the forms of an
English word together and splits ``camelCase`` names. Both sides of a search go through the same
function, so a word always matches itself, whatever the language.
"""

from __future__ import annotations

import functools
import re
import unicodedata

# Vowel signs and other marks that belong to their word (Hindi, Arabic, Thai...), which "word
# character" leaves out in Python's regular expressions.
_MARKS = ("\u0300-\u036f\u0591-\u05bd\u05bf-\u05c7\u0610-\u061a\u064b-\u065f\u0670\u0900-\u0963\u0981-\u0d63"
          "\u0d81-\u0df3\u0e31-\u0e3a\u0e47-\u0e4e\u0eb1-\u0ebc\u0ec8-\u0ecd\u102b-\u103e\u17b4-\u17d3")
_TOKEN = re.compile("(?:[^\\W_]|[" + _MARKS + "])+")  # letters and digits; "_" splits, as in get_orders
_ASCII = re.compile("[a-z0-9]+")  # the same for lowercase ASCII text, several times faster
# Scripts written without spaces (Chinese, Japanese, Thai, Lao, Burmese, Khmer), and Korean, whose
# particles are attached to the word: indexed as overlapping pairs of characters.
_UNSPACED = re.compile("([\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af"
                       "\uf900-\ufaff\U00020000-\U0003ffff]+)")

STOPWORDS = frozenset(
    """a an and are as at be by for from has have how i in is it its of on or
    that the this to was were what when where which who will with you your
    do does should must can""".split()
)


def tokenize(text: str) -> list[str]:
    if text.isascii():
        return [t for t in _ASCII.findall(text.lower()) if t not in STOPWORDS]
    out: list[str] = []
    for token in _TOKEN.findall(unicodedata.normalize("NFKC", text).lower()):
        if token.isascii() or not _UNSPACED.search(token):
            out.append(token)
            continue
        for n, run in enumerate(_UNSPACED.split(token)):
            if n % 2 and len(run) > 1:
                out.extend(run[i:i + 2] for i in range(len(run) - 1))
            elif run:
                out.append(run)
    return [t for t in out if t not in STOPWORDS]


_ACCENTS = re.compile("[" + _MARKS[:3] + "]+")
# getOrders, HTTPServer and S3Bucket have humps; GitHub too, so the whole word is kept as well.
_HUMP = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z0-9])(?=[A-Z][a-z]{2})")
_INNER_CAPITAL = re.compile(r"[A-Z](?<=[a-zA-Z0-9][A-Z])")  # a quick test: most text has none


def search_terms(text: str) -> list[str]:
    """The words of ``text`` in the form they are indexed and looked up."""
    if not text.isascii():  # accents are often left out when typing: Café and cafe, für and fur
        text = unicodedata.normalize("NFC", _ACCENTS.sub("", unicodedata.normalize("NFKD", text)))
    words = tokenize(text)
    if _INNER_CAPITAL.search(text):
        for token in _TOKEN.findall(text):
            parts = _HUMP.split(token)
            if len(parts) > 1:
                words += [p for p in (part.lower() for part in parts) if p not in STOPWORDS]
    return list(map(stem, words))


# ---------------------------------------------------------------- English word forms
# The inflections of Porter's algorithm (1980) and the few derivations that keep the meaning:
# deployment, migration, approval, monthly. His other suffixes are left alone. They would make
# "important" the same word as "import", or "internal" the same as "intern".
def _letters(word: str) -> str:
    """``word`` as a string of c (consonant) and v (vowel); y is a vowel after a consonant."""
    out = ""
    for ch in word:
        out += "v" if ch in "aeiou" or (ch == "y" and out[-1:] == "c") else "c"
    return out


def _syllables(word: str) -> int:
    return _letters(word).count("vc")


def _short(word: str) -> bool:
    """Ends like "hop" or "pric": the final e of hope and price belongs to such a word."""
    return _letters(word)[-3:] == "cvc" and word[-1] not in "wxy"


def _inflection(w: str) -> str:
    if w.endswith("sses") or (w.endswith("ies") and len(w) > 4):
        w = w[:-2]
    elif w.endswith("s") and w[-2] not in ("aiosu" if len(w) == 3 else "isu"):
        w = w[:-1]
    if w.endswith("eed"):
        return w[:-1] if _syllables(w[:-3]) else w
    base = w[:-2] if w.endswith("ed") else w[:-3] if w.endswith("ing") else ""
    if "v" not in _letters(base):
        return w
    if base.endswith(("at", "bl", "iz")):
        return base + "e"
    if base[-1:] == base[-2:-1] and base[-1] not in "aeioulsz":
        return base[:-1]
    return base + "e" if _syllables(base) == 1 and _short(base) else base


_TO_ATE = re.compile(r"(?:ational|ation|ator)$")
_TO_IZE = re.compile(r"(?:ization|izer)$")
_ADVERB = re.compile(r"(?:(?<=th)|(?<=ek)|(?<=er)|(?<=al)|(?<=nt))ly$")
_SPECIAL = {"payment": "pay", "shipment": "ship", "daily": "day", "apis": "api"}


@functools.lru_cache(maxsize=1 << 16)
def stem(word: str) -> str:
    """The common form of an English word: "deployments", "deployed" and "deploy" give "deploy".

    It need not be a word itself. Names, codes and words in other scripts come back unchanged.
    """
    if len(word) < 3 or not (word.isascii() and word.isalpha()):
        return word
    w = _inflection(word)
    if w in _SPECIAL:
        return _SPECIAL[w]
    w = _ADVERB.sub("", w)
    if len(w) > 3 and w[-1] == "y" and _letters(w)[-2] == "c":
        w = w[:-1] + "i"
    for suffix, verb in ((_TO_IZE, "ize"), (_TO_ATE, "ate")):
        base = suffix.sub("", w)
        if base != w and _syllables(base):
            w = base + verb
            break
    for end in ("ement", "ment", "ate", "ion", "al"):
        if w.endswith(end):
            base = w[:-len(end)]
            if (_syllables(base) > 1 or base == "creat") and (
                    end not in ("ion", "al") or base[-1] in ("st" if end == "ion" else "vws")):
                w = base
            break
    if w[-1] == "e" and (_syllables(w[:-1]) > 1 or (_syllables(w[:-1]) == 1 and not _short(w[:-1]))):
        w = w[:-1]
    if w.endswith("ll") and _syllables(w) > 1:
        w = w[:-1]
    return w
