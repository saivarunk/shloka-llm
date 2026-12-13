"""Shloka tokenizer: a byte-level BPE for Hindi, Telugu and English."""

from .normalize import LANGUAGES, normalize_text
from .train import SPECIAL_TOKENS, build_tokenizer, train_tokenizer

__all__ = [
    "LANGUAGES",
    "SPECIAL_TOKENS",
    "build_tokenizer",
    "normalize_text",
    "train_tokenizer",
]
