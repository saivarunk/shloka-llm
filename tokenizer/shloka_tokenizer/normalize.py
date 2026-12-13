"""Text normalization, applied before both training and tokenizing.

The serialized tokenizer does not do this step itself, so call normalize_text
on any input before encoding it.
"""

import re
import unicodedata

from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

LANGUAGES = ("hi", "te", "en")

_factory = IndicNormalizerFactory()
_INDIC = {lang: _factory.get_normalizer(lang) for lang in ("hi", "te")}

# IndicNLP deletes or rewrites these, so they are kept away from it:
# ZWNJ, ZWJ, colon, pipe, curly and acute quotes, dashes, ellipsis
_PROTECTED = re.compile(
    "([\u200c\u200d:|'\xb4\u2018\u2019\u201a\u201c\u201d\u201e\u2013\u2014\u2026])"
)

# A zero width space between a virama and a consonant keeps two consonants apart
_ZWSP_AFTER_VIRAMA = re.compile("(?<=[\u094d\u0c4d])\u200b(?=[\u0915-\u0939\u0c15-\u0c39])")

# A pipe typed as a danda: attached to a Devanagari character, or ending a line
_PIPE_DANDA = re.compile(r"(?<=[\u0900-\u0963])(?:\|{1,2}(?!\|)| \|{1,2}(?=[ \t]*$))", re.MULTILINE)

# Leftover wiki table rows such as "|-" or "||"
_TABLE_JUNK = re.compile(r"^[ \t]*\|[|\- \t]*$", re.MULTILINE)

# NBSP becomes a space; zero width space, BOM, soft hyphen and word joiner go
_CHARS = str.maketrans({"\xa0": " ", "\u200b": None, "\ufeff": None, "\xad": None, "\u2060": None})


def _indic_normalize(text: str, lang: str) -> str:
    parts = _PROTECTED.split(text)  # protected characters land at the odd indices
    return "".join(part if i % 2 else _INDIC[lang].normalize(part) for i, part in enumerate(parts))


def normalize_text(text: str, lang: str) -> str:
    """Normalize text written in `lang` ("hi", "te" or "en")."""
    if lang not in LANGUAGES:
        raise ValueError(f"unsupported language: {lang!r}")

    text = _ZWSP_AFTER_VIRAMA.sub("\u200c", text)
    text = text.replace("\r\n", "\n").translate(_CHARS)
    text = unicodedata.normalize("NFC", text)

    if lang in _INDIC:
        text = _indic_normalize(text, lang)

    text = _TABLE_JUNK.sub("", text)
    if lang == "hi":
        text = _PIPE_DANDA.sub(lambda m: m.group().replace("|", "\u0964"), text)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # IndicNLP decomposes a few nukta letters, so finish in NFC
    return unicodedata.normalize("NFC", text.strip())
