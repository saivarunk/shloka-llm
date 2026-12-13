import pytest

from shloka_tokenizer.evaluate import measure


def test_measure_counts_tokens_words_and_characters():
    result = measure(list, ["ab cd", "ef"])  # one token per character
    assert result["tokens"] == 7
    assert result["fertility"] == pytest.approx(7 / 3)
    assert result["chars_per_token"] == 1


def test_measure_rejects_empty_input():
    with pytest.raises(ValueError):
        measure(list, [])
