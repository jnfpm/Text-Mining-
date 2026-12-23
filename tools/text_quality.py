"""Unicode-safe lyric normalization."""

from collections import Counter
from functools import lru_cache
import re
import unicodedata as ud


_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_PUNCTUATION = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-",
    "…": "...",
})


_FORMAT = str.maketrans({
    "\u200b": " ", "\ufeff": "", "\u00ad": "", "\u2060": "",
    **{chr(cp): "" for cp in (0x200E, 0x200F, *range(0x202A, 0x202F),
                              *range(0x2066, 0x206A))},
})


_CYRILLIC_IE = str.maketrans({"е": "e", "Е": "E"})
_C1 = {}
for _cp in range(0x80, 0xA0):
    try:
        _C1[_cp] = bytes([_cp]).decode("cp1252")
    except UnicodeDecodeError:
        _C1[_cp] = " "

_C1[0x85] = "\n"


@lru_cache(maxsize=8192)
def character_kind(char):
    """ Categorizes a character by its Unicode type, such as Latin letter, punctuation, symbol, or whitespace."""
    category = ud.category(char)
    if char in "\ufffd\ufffc":
        return "replacement_or_object"
    if char.isspace():
        return "whitespace"
    if category.startswith("L"):
        name = ud.name(char, "")
        if "LATIN" in name:
            return "latin_letter"
        if "CYRILLIC" in name:
            return "cyrillic_letter"
        return "other_script_letter"
    return {"P": "punctuation", "M": "combining_mark", "S": "symbol",
            "N": "number", "C": "control_or_format"}.get(category[0], "other")


def _repair_mixed_word(match):
    "Converts Cyrillic “е” to Latin “e” in qualifying mostly-Latin words"
    word = match.group()
    if "е" not in word and "Е" not in word:
        return word
    latin = sum(character_kind(c) == "latin_letter" for c in word)

    if latin and latin * 2 >= len(word) and all(
        character_kind(c) == "latin_letter" or c in "еЕ" for c in word
    ):
        return word.translate(_CYRILLIC_IE)
    return word


def normalize_lyrics(text, *, repair_mixed_script=False, preserve_lines=True):
    """Normalize text without ASCII conversion, language filtering or case changes.

    Uses NFC, regular spaces, consistent quotes/dashes and LF line endings.
    Known Windows-1252 C1 punctuation is recovered before other control codes
    become spaces. Suspected mojibake and U+FFFD remain visible for review.
    Accents, non-Latin scripts, emoji and meaningful joiners are preserved.

    ``repair_mixed_script=True`` opts into a corpus-specific heuristic: Cyrillic
    е/Е becomes Latin e/E in majority/half-Latin words, only in documents with
    at least 90% Latin letters. It is not language detection. Default is off.
    None/NaN/pd.NA pass through; non-missing non-strings raise TypeError.
    """
    if not isinstance(text, str):
        import pandas as pd
        if pd.api.types.is_scalar(text) and pd.isna(text):
            return text
        raise TypeError("lyrics must be a string or a missing scalar")
    text = ud.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))

    text = text.translate(_C1).translate(_PUNCTUATION)


    def inside_latin_word(match):
        left, right = match.group(1), match.string[match.end()]
        if character_kind(left) == character_kind(right) == "latin_letter":
            return left
        return left + " "
    text = re.sub(r"([^\W\d_])\u200b(?=[^\W\d_])", inside_latin_word, text)
    text = text.translate(_FORMAT)
    if repair_mixed_script and ("е" in text or "Е" in text):
        letters = Counter(character_kind(c) for c in text if c.isalpha())
        if letters["latin_letter"] >= 0.9 * sum(letters.values()):
            text = _WORD.sub(_repair_mixed_word, text)
    replacements = {}
    for c in set(text):
        if c in "\n\u2028\u2029\x85":
            replacements[ord(c)] = "\n" if preserve_lines else " "
        elif c.isspace() or ud.category(c) == "Cc" or c == "\ufffc":
            replacements[ord(c)] = " "
    text = text.translate(replacements)
    text = re.sub(r" +", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return ud.normalize("NFC", text.strip())
