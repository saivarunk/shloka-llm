"""Compare a tokenizer with others on the held-out eval articles."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from shloka_tokenizer.corpus import iter_texts
from shloka_tokenizer.evaluate import measure
from shloka_tokenizer.normalize import LANGUAGES

PUBLISHED = "waxsum8/shloka-tokenizer"
TIKTOKEN = {"gpt-4": "cl100k_base", "gpt-4o": "o200k_base"}
# Gated on Hugging Face: accept the licence and run `hf auth login` to include them
HUB_BASELINES = {"llama-3.2": "meta-llama/Llama-3.2-1B", "gemma-3": "google/gemma-3-270m"}


def from_hub(repo: str) -> Tokenizer:
    return Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))


def encoder(tokenizer: Tokenizer):
    return lambda text: tokenizer.encode(text, add_special_tokens=False).ids


def load_encoders(path: Path | None) -> dict:
    ours = Tokenizer.from_file(str(path)) if path else from_hub(PUBLISHED)
    encoders = {"shloka": encoder(ours)}

    try:
        import tiktoken

        for name, encoding in TIKTOKEN.items():
            encoders[name] = tiktoken.get_encoding(encoding).encode_ordinary
    except ImportError:
        print("tiktoken not installed (uv sync --extra eval): skipping GPT baselines")

    for name, repo in HUB_BASELINES.items():
        try:
            encoders[name] = encoder(from_hub(repo))
        except Exception as error:
            print(f"skipping {name}: {type(error).__name__}")

    return encoders


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--tokenizer", type=Path, help=f"default: {PUBLISHED}")
    args = parser.parse_args()

    encoders = load_encoders(args.tokenizer)
    print(f"\n{'tokenizer':<12}{'lang':<6}{'tokens/word':>12}{'chars/token':>13}")
    for lang in LANGUAGES:
        texts = list(iter_texts(args.data, "eval", [lang]))
        for name, encode in encoders.items():
            result = measure(encode, texts)
            print(
                f"{name:<12}{lang:<6}{result['fertility']:>12.2f}{result['chars_per_token']:>13.2f}"
            )


if __name__ == "__main__":
    main()
