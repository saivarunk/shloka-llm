# Shloka tokenizer

A byte-level BPE tokenizer with 48,000 tokens for Hindi, Telugu and English.
The trained files are on [Hugging Face](https://huggingface.co/waxsum8/shloka-tokenizer).

## Use it

Install [uv](https://docs.astral.sh/uv/), then from this folder:

```bash
uv sync
```

```python
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from shloka_tokenizer import normalize_text

tokenizer = Tokenizer.from_file(hf_hub_download("waxsum8/shloka-tokenizer", "tokenizer.json"))
ids = tokenizer.encode(normalize_text("भारत एक विशाल देश है।", "hi")).ids
```

Always normalize first: the tokenizer was trained on normalized text.

## Rebuild it

The full run uses 100M characters each of Hindi and Telugu and 50M of English.
Add `--chars 1000000` to the first command for a quick trial.

```bash
uv run python scripts/prepare_data.py
```

```bash
uv run python scripts/train.py
```

```bash
uv run --extra eval python scripts/evaluate.py --tokenizer artifacts/tokenizer.json
```

The Llama and Gemma baselines are gated on Hugging Face. Accept their licences and
run `uv run hf auth login` to include them; otherwise they are skipped.

## Design

**Normalization** applies Unicode NFC, then
[IndicNLP](https://github.com/anoopkunchukuttan/indic_nlp_library) script normalization
for Hindi and Telugu. Zero width joiners and punctuation are shielded from IndicNLP,
which would otherwise delete or rewrite them.

**Word splitting** keeps vowel signs and virama attached to their letters. The default
byte-level pattern treats them as separators, so BPE could never merge across them.
Digits are split into groups of up to three.

## Layout

| Path | Contents |
|---|---|
| `shloka_tokenizer/` | normalization, sampling, training and metrics |
| `scripts/` | command line entry points |
| `tests/` | offline tests |

## Limitations

- Trained on Wikipedia only, so informal and code-mixed text may tokenize less efficiently.
- URLs are not removed and cost many tokens.
- Some wiki markup remains in the training text.
