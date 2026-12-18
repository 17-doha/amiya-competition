"""Unit tests with small fixed strings: an Egyptian sentence, an MSA sentence, an English sentence, an empty string."""

import pytest

from conftest import EGYPTIAN_SENTENCE, EMPTY_SENTENCE, ENGLISH_SENTENCE, MSA_SENTENCE
from evalkit.diagnostics import (
    contains_latin_letters,
    count_msa_markers,
    is_empty,
    is_english_fallback,
    is_parroting,
    is_repetitive,
    ngram_overlap,
    output_diagnostics,
)
from evalkit.scoring import corpus_chrf


# ------------------------------------------------------------------ diagnostics (no models needed)
def test_latin_letters():
    assert contains_latin_letters(ENGLISH_SENTENCE)
    assert not contains_latin_letters(EGYPTIAN_SENTENCE)
    assert not contains_latin_letters(EMPTY_SENTENCE)


def test_latin_inside_code_is_ignored():
    text = "اتفضل الكود:\n```python\nprint('hi')\n```\nويا سلام `x = 1`"
    assert not contains_latin_letters(text)


def test_english_fallback():
    assert is_english_fallback(ENGLISH_SENTENCE)
    assert not is_english_fallback(EGYPTIAN_SENTENCE)
    assert not is_english_fallback(EMPTY_SENTENCE)


def test_msa_markers():
    assert count_msa_markers(MSA_SENTENCE) >= 2  # "هذا", "ليس"
    assert count_msa_markers(EGYPTIAN_SENTENCE) == 0
    assert count_msa_markers("ولذلك قررت") == 1  # conjunction prefix
    assert count_msa_markers("أريد أن أذهب") == 1  # hamza spelling is normalised
    assert count_msa_markers(EMPTY_SENTENCE) == 0


def test_parroting():
    prompt = "أعد صياغة الجملة دي: أنا مش عارف أروح الشغل النهاردة عشان تعبان أوي"
    assert is_parroting(EGYPTIAN_SENTENCE, prompt)
    assert not is_parroting("طيب خد بالك من نفسك وارتاح شوية في البيت", prompt)
    assert ngram_overlap(EMPTY_SENTENCE, prompt) == 0.0
    assert not is_parroting("تمام", "تمام")  # too short to judge


def test_empty_and_repetitive():
    assert is_empty(EMPTY_SENTENCE) and is_empty("  \n ")
    assert not is_empty(EGYPTIAN_SENTENCE)
    assert is_repetitive("ايوه " * 30)
    assert is_repetitive("يا باشا ده كلام يا باشا ده كلام " * 6)
    assert not is_repetitive(EGYPTIAN_SENTENCE)


def test_output_diagnostics_on_empty_output():
    row = output_diagnostics(EMPTY_SENTENCE, "any prompt")
    assert row["empty"] == 1.0 and row["length_words"] == 0.0 and row["parroting"] == 0.0


# ------------------------------------------------------------------------------------------ chrF++
def test_chrf_plus_plus_perfect_and_empty():
    assert corpus_chrf([EGYPTIAN_SENTENCE], [EGYPTIAN_SENTENCE], word_order=2) == pytest.approx(100.0)
    assert corpus_chrf([EMPTY_SENTENCE], [EGYPTIAN_SENTENCE], word_order=2) == pytest.approx(0.0)
    related = corpus_chrf([MSA_SENTENCE], [EGYPTIAN_SENTENCE], word_order=2)
    assert 0.0 < related < 100.0


# ------------------------------------------------------------ ADI2 (downloads ALDi/NADI/fastText once)
@pytest.fixture(scope="module")
def adi2_scorer():
    from evalkit.vendor.alqasida_adi2 import ADI2Scorer

    return ADI2Scorer(target_country="egy")


@pytest.mark.slow
def test_adi2_ordering(adi2_scorer):
    egyptian = adi2_scorer.score_text(EGYPTIAN_SENTENCE)
    msa = adi2_scorer.score_text(MSA_SENTENCE)
    assert egyptian["lid"] == 1
    assert 0.0 <= egyptian["score"] <= 1.0
    assert egyptian["score"] > msa["score"]  # Egyptian text is more Egyptian than MSA


@pytest.mark.slow
def test_adi2_zero_for_english_and_empty(adi2_scorer):
    for text in (ENGLISH_SENTENCE, EMPTY_SENTENCE):
        scores = adi2_scorer.score_text(text)
        assert scores["score"] == 0.0 and scores["lid"] == 0
