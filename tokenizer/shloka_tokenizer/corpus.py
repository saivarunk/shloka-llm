"""Sample Wikipedia text and split it into train and eval sets."""

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from tqdm.auto import tqdm

from .normalize import normalize_text

WIKIPEDIA_SNAPSHOT = "20231101"
SPLITS = ("train", "eval")


def is_eval(article_id: str, eval_percent: int = 1) -> bool:
    """Stable split: the same article always lands on the same side."""
    digest = hashlib.md5(article_id.encode("utf-8")).hexdigest()
    return int(digest, 16) % 100 < eval_percent


def stream_wikipedia(lang: str, seed: int = 42) -> Iterable[dict]:
    """Stream shuffled Wikipedia articles without downloading the whole dump."""
    from datasets import load_dataset

    dataset = load_dataset(
        "wikimedia/wikipedia", f"{WIKIPEDIA_SNAPSHOT}.{lang}", split="train", streaming=True
    )
    return dataset.shuffle(seed=seed, buffer_size=10_000)


def sample_corpus(
    articles: Iterable[dict],
    lang: str,
    target_chars: int,
    out_dir: Path,
    min_chars: int = 200,
) -> dict:
    """Write normalized {lang}_train.jsonl and {lang}_eval.jsonl files.

    Stops once the training articles add up to `target_chars` characters,
    counted before normalization.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {split: {"articles": 0, "chars": 0} for split in SPLITS}
    files = {s: open(out_dir / f"{lang}_{s}.jsonl", "w", encoding="utf-8") for s in SPLITS}

    try:
        with tqdm(total=target_chars, desc=lang, unit="char", unit_scale=True) as progress:
            for article in articles:
                text = article["text"].strip()
                if len(text) < min_chars:
                    continue

                split = "eval" if is_eval(article["id"]) else "train"
                record = {"id": article["id"], "text": normalize_text(text, lang)}
                files[split].write(json.dumps(record, ensure_ascii=False) + "\n")

                stats[split]["articles"] += 1
                stats[split]["chars"] += len(text)
                if split == "train":
                    progress.update(len(text))
                    if stats["train"]["chars"] >= target_chars:
                        break
    finally:
        for file in files.values():
            file.close()

    return stats


def iter_texts(data_dir: Path, split: str, langs: Iterable[str]) -> Iterator[str]:
    """Yield article texts one at a time, so files never have to fit in memory."""
    for lang in langs:
        with open(data_dir / f"{lang}_{split}.jsonl", encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)["text"]
