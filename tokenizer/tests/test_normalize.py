import pytest

from shloka_tokenizer.normalize import normalize_text


def test_nbsp_and_repeated_spaces_collapse():
    assert normalize_text("a\xa0 b\t\tc", "en") == "a b c"


def test_blank_lines_are_limited_to_one():
    assert normalize_text("a \n \n\n\nb", "en") == "a\n\nb"


@pytest.mark.parametrize(("lang", "text"), [("te", "క\u200cక"), ("hi", "क\u200dक")])
def test_joiners_are_preserved(lang, text):
    assert normalize_text(text, lang) == text


@pytest.mark.parametrize("lang", ["hi", "te"])
def test_punctuation_is_preserved(lang):
    text = "‘a’ “b” – — … ''c'' d: e"
    assert normalize_text(text, lang) == text


def test_colon_after_indic_letter_is_not_turned_into_visarga():
    assert normalize_text("वह: यह", "hi") == "वह: यह"


def test_composed_and_decomposed_nukta_forms_match():
    assert normalize_text("क़", "hi") == normalize_text("क़", "hi")


def test_output_is_nfc_for_composable_nukta_letters():
    assert normalize_text("ऱ", "hi") == "ऱ"


def test_zero_width_space_after_virama_becomes_zwnj():
    assert normalize_text("స్\u200bస", "te") == "స్\u200cస"


@pytest.mark.parametrize(("raw", "expected"), [("है|", "है।"), ("है||", "है।।"), ("है |", "है ।")])
def test_pipe_typed_as_danda(raw, expected):
    assert normalize_text(raw, "hi") == expected


def test_pipe_inside_a_line_is_kept():
    assert normalize_text("नाम | उम्र", "hi") == "नाम | उम्र"


def test_table_leftovers_are_removed():
    assert normalize_text("क\n|-\n||\nख", "hi") == "क\n\nख"


@pytest.mark.parametrize(("lang", "text"), [("hi", "हिन्दी  भाषा|"), ("te", "తెలుగు\n\n\n\nభాష")])
def test_normalizing_twice_changes_nothing(lang, text):
    once = normalize_text(text, lang)
    assert normalize_text(once, lang) == once


def test_unknown_language_is_rejected():
    with pytest.raises(ValueError):
        normalize_text("bonjour", "fr")
