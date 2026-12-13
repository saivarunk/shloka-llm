"""Download a Wikipedia sample, normalize it and split it into train and eval."""

import argparse
from pathlib import Path

from shloka_tokenizer.corpus import sample_corpus, stream_wikipedia
from shloka_tokenizer.normalize import LANGUAGES

DEFAULT_CHARS = {"hi": 100_000_000, "te": 100_000_000, "en": 50_000_000}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    parser.add_argument("--chars", type=int, help="training characters per language")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for lang in args.languages:
        target = args.chars or DEFAULT_CHARS[lang]
        stats = sample_corpus(stream_wikipedia(lang, args.seed), lang, target, args.out)
        print(lang, stats)


if __name__ == "__main__":
    main()
