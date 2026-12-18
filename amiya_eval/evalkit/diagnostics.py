"""Cheap text diagnostics that need no models.

They answer "is a high dialect score hiding a useless output?": Latin-script
leakage, English fallback, MSA markers, copying the prompt, empty or looping output.
"""

import re
from collections import Counter
from typing import Dict, List, Optional

# Starter list of common MSA markers (from the task description).
MSA_MARKERS = ["الذي", "هذا", "ليس", "لذلك", "أيضا", "الآن", "أريد", "هكذا", "فقط"]

# Thresholds (named constants so they are easy to find and change).
ENGLISH_FALLBACK_LATIN_RATIO = 0.5  # share of letters that are Latin for an output to count as English
PARROT_OVERLAP_THRESHOLD = 0.5  # share of output n-grams found in the prompt to count as parroting
PARROT_NGRAM_SIZE = 4
PARROT_MIN_WORDS = 3  # shorter outputs are too short to judge
REPEAT_DOMINANT_WORD_SHARE = 0.5
REPEAT_UNIQUE_BIGRAM_RATIO = 0.3
REPEAT_MIN_WORDS = 10

_CODE_BLOCK_PATTERN = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_PATTERN = re.compile(r"`[^`\n]*`")
_LATIN_LETTER_PATTERN = re.compile(r"[A-Za-z]")
_ARABIC_LETTER_PATTERN = re.compile(r"[ء-يٱ-ۓ]")
_DIACRITICS_PATTERN = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_WORD_PATTERN = re.compile(r"[\wء-ي]+", re.UNICODE)
_ALEF_VARIANTS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})


def remove_code(text: str) -> str:
    """Drop fenced code blocks and inline code, so code is not counted as Latin text."""
    without_blocks = _CODE_BLOCK_PATTERN.sub(" ", text)
    return _INLINE_CODE_PATTERN.sub(" ", without_blocks)


def normalize_arabic(text: str) -> str:
    """Remove diacritics and tatweel, and unify alef variants."""
    return _DIACRITICS_PATTERN.sub("", text).translate(_ALEF_VARIANTS)


def split_words(text: str) -> List[str]:
    """Words after Arabic normalisation and lower-casing."""
    return _WORD_PATTERN.findall(normalize_arabic(text).lower())


def contains_latin_letters(text: str) -> bool:
    """True if the text has A-Z letters outside code."""
    return bool(_LATIN_LETTER_PATTERN.search(remove_code(text)))


def latin_letter_ratio(text: str) -> Optional[float]:
    """Latin letters / (Latin + Arabic letters), ignoring code. None if there are no letters."""
    clean_text = remove_code(text)
    latin_count = len(_LATIN_LETTER_PATTERN.findall(clean_text))
    arabic_count = len(_ARABIC_LETTER_PATTERN.findall(clean_text))
    total = latin_count + arabic_count
    if total == 0:
        return None
    return latin_count / total


def is_english_fallback(text: str) -> bool:
    """Heuristic: the answer is mostly Latin letters, i.e. the model answered in English."""
    ratio = latin_letter_ratio(text)
    return ratio is not None and ratio >= ENGLISH_FALLBACK_LATIN_RATIO


def count_msa_markers(text: str) -> int:
    """Number of MSA marker words. A leading و or ف (and, so) is allowed: ولذلك, فهذا."""
    normalized_markers = {normalize_arabic(marker) for marker in MSA_MARKERS}
    count = 0
    for word in split_words(text):
        if word in normalized_markers:
            count += 1
        elif len(word) > 2 and word[0] in "وف" and word[1:] in normalized_markers:
            count += 1
    return count


def ngram_overlap(output: str, prompt: str, ngram_size: int = PARROT_NGRAM_SIZE) -> float:
    """Share of the output's word n-grams that also occur in the prompt (0 for very short outputs)."""
    output_words = split_words(output)
    if len(output_words) < PARROT_MIN_WORDS:
        return 0.0
    size = min(ngram_size, len(output_words))
    prompt_words = split_words(prompt)
    prompt_ngrams = {tuple(prompt_words[i:i + size]) for i in range(len(prompt_words) - size + 1)}
    output_ngrams = [tuple(output_words[i:i + size]) for i in range(len(output_words) - size + 1)]
    shared = sum(1 for ngram in output_ngrams if ngram in prompt_ngrams)
    return shared / len(output_ngrams)


def is_parroting(output: str, prompt: str) -> bool:
    return ngram_overlap(output, prompt) >= PARROT_OVERLAP_THRESHOLD


def is_empty(output: str) -> bool:
    return not output.strip()


def is_repetitive(output: str) -> bool:
    """Degenerate loops: one word dominates, or very few distinct word pairs."""
    words = split_words(output)
    if len(words) < REPEAT_MIN_WORDS:
        return False
    most_common_count = Counter(words).most_common(1)[0][1]
    if most_common_count / len(words) >= REPEAT_DOMINANT_WORD_SHARE:
        return True
    bigrams = [tuple(words[i:i + 2]) for i in range(len(words) - 1)]
    return len(set(bigrams)) / len(bigrams) < REPEAT_UNIQUE_BIGRAM_RATIO


def output_diagnostics(output: str, prompt: str) -> Dict[str, float]:
    """All per-output diagnostics as numbers (booleans become 0/1)."""
    word_count = len(split_words(output))
    return {
        "has_latin": float(contains_latin_letters(output)),
        "english_fallback": float(is_english_fallback(output)),
        "has_msa_marker": float(count_msa_markers(output) > 0),
        "msa_markers_per_100_words": (100.0 * count_msa_markers(output) / word_count) if word_count else 0.0,
        "parroting": float(is_parroting(output, prompt)),
        "empty": float(is_empty(output)),
        "repetitive": float(is_repetitive(output)),
        "length_words": float(word_count),
        "length_chars": float(len(output)),
    }
