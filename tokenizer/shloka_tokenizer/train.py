"""Byte-level BPE whose word splitting respects Indic combining marks."""

from collections.abc import Iterable

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

VOCAB_SIZE = 48_000
MIN_FREQUENCY = 2
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<|user|>", "<|assistant|>"]

# The default byte-level pattern treats vowel signs and virama as non-letters,
# which breaks Indic words apart before BPE can merge them. \p{M} fixes that.
PATTERN = (
    " ?[\\p{L}\\p{M}\u200c\u200d]+"  # words, including vowel signs and joiners
    "| ?\\p{N}{1,3}"  # digits in groups of up to 3
    "| ?[^\\s\\p{L}\\p{M}\\p{N}\u200c\u200d]+"  # punctuation and symbols
    "|\\s+(?!\\S)|\\s+"  # whitespace
)


def build_tokenizer() -> Tokenizer:
    """An untrained tokenizer with the Shloka pre-tokenizer and decoder."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def train_tokenizer(
    texts: Iterable[str],
    vocab_size: int = VOCAB_SIZE,
    min_frequency: int = MIN_FREQUENCY,
    show_progress: bool = True,
) -> Tokenizer:
    tokenizer = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer
