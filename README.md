<p align="center">
  <img src="assets/shloka-logo.png" alt="Shloka" width="320">
</p>

<h1 align="center">Shloka</h1>

<p align="center">Open language tooling for Indian languages (श्लोक · శ్లోకం)</p>

<p align="center">
  <a href="https://github.com/saivarunk/shloka-llm/actions/workflows/tests.yml"><img src="https://github.com/saivarunk/shloka-llm/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://huggingface.co/waxsum8/shloka-tokenizer"><img src="https://img.shields.io/badge/%F0%9F%A4%97-tokenizer-yellow" alt="Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License"></a>
</p>

## Components

| Component | What it is |
|---|---|
| [`tokenizer/`](tokenizer/) | A 48k byte-level BPE tokenizer for Hindi, Telugu and English |

## Tokenizer at a glance

Tokens per word on held-out Wikipedia articles (lower is better):

| Tokenizer | Hindi | Telugu | English |
|---|---|---|---|
| **Shloka 48k** | **1.45** | **1.79** | 1.60 |
| Gemma 3 270M | 1.58 | 3.11 | 1.47 |
| GPT-4o | 1.83 | 3.30 | 1.41 |
| Llama 3.2 | 2.84 | 12.94 | 1.43 |
| GPT-4 | 5.27 | 12.94 | 1.43 |

See the [tokenizer README](tokenizer/) to use it or rebuild it.

## Contributing

Issues and pull requests are welcome. Before opening one, from `tokenizer/`:

```bash
uv run ruff check .
```

```bash
uv run pytest
```

## License

Code is released under [Apache 2.0](LICENSE). The tokenizer is trained on
[Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) text (CC BY-SA 4.0).
