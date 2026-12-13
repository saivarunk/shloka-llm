"""Train the tokenizer on the prepared data and check that it round-trips."""

import argparse
from pathlib import Path

from shloka_tokenizer.corpus import iter_texts
from shloka_tokenizer.normalize import LANGUAGES
from shloka_tokenizer.train import MIN_FREQUENCY, VOCAB_SIZE, train_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--min-frequency", type=int, default=MIN_FREQUENCY)
    args = parser.parse_args()

    tokenizer = train_tokenizer(
        iter_texts(args.data, "train", LANGUAGES), args.vocab_size, args.min_frequency
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.out))
    print(f"saved {args.out} with {tokenizer.get_vocab_size():,} tokens")

    failures = sum(
        tokenizer.decode(tokenizer.encode(text).ids, skip_special_tokens=False) != text
        for text in iter_texts(args.data, "eval", LANGUAGES)
    )
    if failures:
        raise SystemExit(f"{failures} eval articles did not round-trip")
    print("eval round trip OK")


if __name__ == "__main__":
    main()
