from shloka_tokenizer.corpus import is_eval, iter_texts, sample_corpus


def articles(count, text="word " * 50):
    return [{"id": str(i), "text": text} for i in range(count)]


def test_split_is_stable_and_about_one_percent():
    ids = [str(i) for i in range(20_000)]
    first = [is_eval(i) for i in ids]
    assert first == [is_eval(i) for i in ids]
    assert 0.005 < sum(first) / len(ids) < 0.015


def test_sampling_stops_at_the_target(tmp_path):
    stats = sample_corpus(articles(1000), "en", target_chars=1000, out_dir=tmp_path)
    length = len(("word " * 50).strip())
    assert 1000 <= stats["train"]["chars"] < 1000 + length


def test_short_articles_are_skipped(tmp_path):
    stats = sample_corpus(articles(5, "too short"), "en", target_chars=100, out_dir=tmp_path)
    assert stats["train"]["articles"] == stats["eval"]["articles"] == 0


def test_written_text_is_normalized(tmp_path):
    sample_corpus(articles(3, "a\xa0 b " * 50), "en", target_chars=10**6, out_dir=tmp_path)
    texts = [t for split in ("train", "eval") for t in iter_texts(tmp_path, split, ["en"])]
    assert len(texts) == 3
    assert all("\xa0" not in t and "  " not in t for t in texts)


def test_train_and_eval_do_not_overlap(tmp_path):
    rows = [{"id": str(i), "text": f"article number {i} " * 20} for i in range(500)]
    sample_corpus(rows, "en", target_chars=10**9, out_dir=tmp_path)
    train = set(iter_texts(tmp_path, "train", ["en"]))
    held_out = set(iter_texts(tmp_path, "eval", ["en"]))
    assert held_out and not train & held_out
