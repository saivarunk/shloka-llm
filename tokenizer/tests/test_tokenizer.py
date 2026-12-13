import pytest
from tokenizers import decoders

from shloka_tokenizer import SPECIAL_TOKENS, build_tokenizer, train_tokenizer

TEXT = "हिन्दी भाषा। తెలుగు భాష, क\u200dक 2026  ok\n\nbye"


def chunks(text):
    decoder = decoders.ByteLevel()
    pieces = build_tokenizer().pre_tokenizer.pre_tokenize_str(text)
    return [decoder.decode([piece]) for piece, _ in pieces]


@pytest.fixture(scope="module")
def tokenizer():
    return train_tokenizer([TEXT] * 10, vocab_size=400, show_progress=False)


def test_indic_words_stay_whole():
    assert chunks("हिन्दी భాష") == ["हिन्दी", " భాష"]


def test_joiners_stay_inside_words():
    assert chunks("क\u200dक") == ["क\u200dक"]


def test_digits_are_grouped_by_three():
    assert chunks("123456") == ["123", "456"]


@pytest.mark.parametrize("text", [TEXT, "unseen: ஆ 🙂 x\t\ty", ""])
def test_round_trip(tokenizer, text):
    ids = tokenizer.encode(text).ids
    assert tokenizer.decode(ids, skip_special_tokens=False) == text


def test_special_tokens_come_first(tokenizer):
    assert [tokenizer.token_to_id(t) for t in SPECIAL_TOKENS] == list(range(len(SPECIAL_TOKENS)))
