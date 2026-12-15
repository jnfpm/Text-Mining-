# Text quality - fix broken unicode in the lyrics and describe unusual characters
#
# The files are UTF-8. ISO-8859-14 (Latin-8) compatibility is only reported,
# it is never used to detect a language or to throw a song away.

import re
import unicodedata
from collections import Counter
from functools import lru_cache

import pandas as pd

# Every character that exists in the Latin-8 code page
LATIN8_CHARACTERS = frozenset(bytes(range(256)).decode("iso8859_14"))

WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

# Typical signs of text decoded with the wrong code page ("Ã©" instead of "é")
MOJIBAKE = re.compile(r"â[€\x80-\x9f]|Ã[\x80-\xbf]|Â[\x80-\xbf]|ï»¿|ï¿½|ðŸ")

# Curly quotes, long dashes and the ellipsis become plain characters
PUNCTUATION = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-",
    "…": "...",
})

# Invisible formatting characters. Zero-width joiners are kept because they
# matter for emoji; a zero-width space becomes a normal space.
INVISIBLE_CHARACTERS = {"​": " ", "﻿": "", "­": "", "⁠": ""}
for code in [0x200E, 0x200F] + list(range(0x202A, 0x202F)) + list(range(0x2066, 0x206A)):
    INVISIBLE_CHARACTERS[chr(code)] = ""
FORMAT = str.maketrans(INVISIBLE_CHARACTERS)

# In this corpus the Cyrillic letter "е" often hides inside English words
CYRILLIC_IE = str.maketrans({"е": "e", "Е": "E"})

# Control codes 0x80-0x9F are usually Windows-1252 punctuation saved by mistake
WINDOWS_CONTROL_CODES = {}
for code in range(0x80, 0xA0):
    try:
        WINDOWS_CONTROL_CODES[code] = bytes([code]).decode("cp1252")
    except UnicodeDecodeError:
        WINDOWS_CONTROL_CODES[code] = " "
WINDOWS_CONTROL_CODES[0x85] = "\n"     # NEL is a real line ending, not an ellipsis

CATEGORY_KINDS = {"P": "punctuation", "M": "combining_mark", "S": "symbol",
                  "N": "number", "C": "control_or_format"}


@lru_cache(maxsize=8192)
def character_kind(char):
    """Name the kind of a character: latin_letter, cyrillic_letter, punctuation, symbol, ..."""
    category = unicodedata.category(char)
    if char in "�￼":
        return "replacement_or_object"
    if char.isspace():
        return "whitespace"
    if category.startswith("L"):
        name = unicodedata.name(char, "")
        if "LATIN" in name:
            return "latin_letter"
        if "CYRILLIC" in name:
            return "cyrillic_letter"
        return "other_script_letter"
    return CATEGORY_KINDS.get(category[0], "other")


def repair_mixed_word(match):
    """Write a Cyrillic "е" as a Latin "e" inside a word that is at least half Latin."""
    word = match.group()
    if "е" not in word and "Е" not in word:
        return word

    latin_letters = 0
    only_latin_or_ie = True
    for char in word:
        if character_kind(char) == "latin_letter":
            latin_letters = latin_letters + 1
        elif char not in "еЕ":
            only_latin_or_ie = False

    if latin_letters > 0 and latin_letters * 2 >= len(word) and only_latin_or_ie:
        return word.translate(CYRILLIC_IE)
    return word


def remove_zero_width_space(match):
    """Delete a zero-width space between two Latin letters, otherwise leave a space."""
    left = match.group(1)
    right = match.string[match.end()]
    if character_kind(left) == "latin_letter" and character_kind(right) == "latin_letter":
        return left
    return left + " "


def is_mostly_latin(text):
    """True when at least 90% of the letters of the text are Latin letters."""
    letter_kinds = Counter()
    for char in text:
        if char.isalpha():
            letter_kinds[character_kind(char)] += 1
    return letter_kinds["latin_letter"] >= 0.9 * sum(letter_kinds.values())


def normalize_lyrics(text, *, repair_mixed_script=False, preserve_lines=True):
    """Clean the characters of one song without changing its words or its case.

    Fixes line endings, Windows punctuation codes, curly quotes, dashes and invisible
    characters. Accents, other alphabets and emoji are kept.
    repair_mixed_script=True also writes a Cyrillic "е" as "e" in mostly Latin songs.
    Missing values are returned as they are.
    """
    if not isinstance(text, str):
        if pd.api.types.is_scalar(text) and pd.isna(text):
            return text
        raise TypeError("lyrics must be a string or a missing value")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    text = text.translate(WINDOWS_CONTROL_CODES).translate(PUNCTUATION)
    text = re.sub(r"([^\W\d_])​(?=[^\W\d_])", remove_zero_width_space, text)
    text = text.translate(FORMAT)

    if repair_mixed_script and ("е" in text or "Е" in text):
        if is_mostly_latin(text):
            text = WORD.sub(repair_mixed_word, text)

    # Line separators become "\n" (or a space), other spaces and controls become " "
    replacements = {}
    for char in set(text):
        if char in "\n  \x85":
            if preserve_lines:
                replacements[ord(char)] = "\n"
            else:
                replacements[ord(char)] = " "
        elif char.isspace() or unicodedata.category(char) == "Cc" or char == "￼":
            replacements[ord(char)] = " "
    text = text.translate(replacements)

    text = re.sub(r" +", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return unicodedata.normalize("NFC", text.strip())


def count_letter_kinds(counts):
    """Count the letters of a song by kind, from a Counter of its characters."""
    letters = Counter()
    for char, number in counts.items():
        if char.isalpha():
            letters[character_kind(char)] += number
    return letters


def count_mixed_script_words(text):
    """Count the words that mix Latin letters with letters of another alphabet."""
    mixed_words = 0
    for word in WORD.findall(text):
        if word.isascii():
            continue
        has_latin = False
        has_other = False
        for char in word:
            kind = character_kind(char)
            if kind == "latin_letter":
                has_latin = True
            if kind == "cyrillic_letter" or kind == "other_script_letter":
                has_other = True
        if has_latin and has_other:
            mixed_words = mixed_words + 1
    return mixed_words


def describe_song_characters(text):
    """Return the character checks of one song as a dictionary of flags and counts."""
    counts = Counter(text)
    non_ascii = []
    for char in counts:
        if ord(char) > 127:
            non_ascii.append(char)

    letters = count_letter_kinds(counts)
    non_latin = letters["cyrillic_letter"] + letters["other_script_letter"]
    total_letters = sum(letters.values())
    non_latin_ratio = 0.0
    if total_letters > 0:
        non_latin_ratio = non_latin / total_letters

    latin8_compatible = True
    has_format_controls = False
    has_c1_controls = False
    has_unexpected_controls = False
    for char in counts:
        category = unicodedata.category(char)
        if char not in LATIN8_CHARACTERS:
            latin8_compatible = False
        if category == "Cf":
            has_format_controls = True
        if "\x80" <= char <= "\x9f":
            has_c1_controls = True
        if category == "Cc" and char not in "\n\r\t":
            has_unexpected_controls = True

    has_unicode_punctuation = False
    has_unicode_whitespace = False
    for char in non_ascii:
        if character_kind(char) == "punctuation":
            has_unicode_punctuation = True
        if char.isspace():
            has_unicode_whitespace = True

    return {
        "is_text": True,
        "latin8_compatible": latin8_compatible,
        "has_non_ascii": len(non_ascii) > 0,
        "has_unicode_punctuation": has_unicode_punctuation,
        "has_unicode_whitespace": has_unicode_whitespace,
        "has_format_controls": has_format_controls,
        "has_c1_controls": has_c1_controls,
        "has_unexpected_controls": has_unexpected_controls,
        "has_replacement": "�" in counts,
        "has_object_placeholder": "￼" in counts,
        "mojibake_suspected": MOJIBAKE.search(text) is not None,
        "has_non_latin_letters": non_latin > 0,
        "has_other_script_letters": letters["other_script_letter"] > 0,
        "has_cyrillic_letters": letters["cyrillic_letter"] > 0,
        "mixed_script_words": count_mixed_script_words(text),
        "latin_letters": letters["latin_letter"],
        "non_latin_letters": non_latin,
        "letter_count": total_letters,
        "non_latin_letter_ratio": non_latin_ratio,
    }


ROW_COLUMNS = ["is_text", "latin8_compatible", "has_non_ascii",
               "has_unicode_punctuation", "has_unicode_whitespace",
               "has_format_controls", "has_c1_controls", "has_unexpected_controls",
               "has_replacement", "has_object_placeholder", "mojibake_suspected",
               "has_non_latin_letters", "has_other_script_letters", "has_cyrillic_letters",
               "mixed_script_words", "latin_letters", "non_latin_letters", "letter_count",
               "non_latin_letter_ratio"]
CHARACTER_COLUMNS = ["character", "escaped", "codepoint", "name", "category",
                     "kind", "latin8_compatible", "occurrences", "rows"]


def audit_lyrics(lyrics):
    """Check the characters of every song in a Series. Nothing is changed.

    returns (one row of flags per song, one row per non-ASCII character with its counts)
    """
    records = []
    occurrences = Counter()     # how often each character appears in total
    row_counts = Counter()      # in how many songs each character appears
    for text in lyrics:
        if not isinstance(text, str):
            if not (pd.api.types.is_scalar(text) and pd.isna(text)):
                raise TypeError("lyrics must contain strings or missing values")
            records.append({"is_text": False})
            continue
        for char, number in Counter(text).items():
            if ord(char) > 127:
                occurrences[char] += number
                row_counts[char] += 1
        records.append(describe_song_characters(text))

    rows = pd.DataFrame(records, index=lyrics.index, columns=ROW_COLUMNS)
    for column in ROW_COLUMNS:
        is_flag = column.startswith("has_") or column in ("is_text", "latin8_compatible",
                                                           "mojibake_suspected")
        if is_flag:
            rows[column] = rows[column].astype("boolean")

    character_rows = []
    for char, number in occurrences.items():
        character_rows.append({
            "character": char,
            "escaped": ascii(char),
            "codepoint": f"U+{ord(char):04X}",
            "name": unicodedata.name(char, "UNNAMED"),
            "category": unicodedata.category(char),
            "kind": character_kind(char),
            "latin8_compatible": char in LATIN8_CHARACTERS,
            "occurrences": number,
            "rows": row_counts[char],
        })
    characters = pd.DataFrame(character_rows, columns=CHARACTER_COLUMNS)
    characters = characters.sort_values(["rows", "codepoint"], ascending=[False, True])
    characters = characters.reset_index(drop=True)
    return rows, characters
