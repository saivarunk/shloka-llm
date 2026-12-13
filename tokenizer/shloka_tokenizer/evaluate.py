"""Fertility and characters-per-token measurements."""

from collections.abc import Callable, Iterable


def measure(encode: Callable[[str], list], texts: Iterable[str]) -> dict:
    """Totals over the whole set, so articles are weighted by their length.

    fertility is tokens per whitespace-separated word (lower is better).
    """
    tokens = words = chars = 0
    for text in texts:
        tokens += len(encode(text))
        words += len(text.split())
        chars += len(text)
    if not tokens or not words:
        raise ValueError("nothing to measure")
    return {"tokens": tokens, "fertility": tokens / words, "chars_per_token": chars / tokens}
