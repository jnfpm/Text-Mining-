# Text quality - fix broken unicode in the lyrics and describe unusual characters
#
# The files are UTF-8. ISO-8859-14 (Latin-8) compatibility is only reported,
# it is never used to detect a language or to throw a song away.

import re
import unicodedata
from collections import Counter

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


def character_kind(char):
    """name the kind of a character: latin_letter, cyrillic_letter, punctuation, symbol, ..."""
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
    """write a cyrillic "е" as a latin "e" inside a word that is at least half latin."""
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
    """delete a zero-width space between two latin letters, otherwise leave a space."""
    left = match.group(1)
    right = match.string[match.end()]
    if character_kind(left) == "latin_letter" and character_kind(right) == "latin_letter":
        return left
    return left + " "


def is_mostly_latin(text):
    """true when at least 90% of the letters of the text are latin letters."""
    letter_kinds = Counter()
    for char in text:
        if char.isalpha():
            letter_kinds[character_kind(char)] += 1
    return letter_kinds["latin_letter"] >= 0.9 * sum(letter_kinds.values())


def normalize_lyrics(text, *, repair_mixed_script=False, preserve_lines=True):
    """clean the characters of one song without changing its words or its case.

    fixes line endings, windows punctuation codes, curly quotes, dashes and invisible
    characters. accents, other alphabets and emoji are kept.
    repair_mixed_script=true also writes a cyrillic "е" as "e" in mostly latin songs.
    missing values are returned as they are.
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
    """count the letters of a song by kind, from a counter of its characters."""
    letters = Counter()
    for char, number in counts.items():
        if char.isalpha():
            letters[character_kind(char)] += number
    return letters


def count_mixed_script_words(text):
    """count the words that mix latin letters with letters of another alphabet."""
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


def check_control_characters(counts):
    """flags about the characters of a song: latin-8 compatible, format and control codes."""
    flags = {
        "latin8_compatible": True,
        "has_format_controls": False,
        "has_c1_controls": False,
        "has_unexpected_controls": False,
    }
    for char in counts:
        category = unicodedata.category(char)
        if char not in LATIN8_CHARACTERS:
            flags["latin8_compatible"] = False
        if category == "Cf":
            flags["has_format_controls"] = True
        if "\x80" <= char <= "\x9f":
            flags["has_c1_controls"] = True
        if category == "Cc" and char not in "\n\r\t":
            flags["has_unexpected_controls"] = True
    return flags


def check_non_ascii(counts):
    """flags about the non-ascii characters of a song: any at all, punctuation, spaces."""
    flags = {
        "has_non_ascii": False,
        "has_unicode_punctuation": False,
        "has_unicode_whitespace": False,
    }
    for char in counts:
        if ord(char) <= 127:
            continue
        flags["has_non_ascii"] = True
        if character_kind(char) == "punctuation":
            flags["has_unicode_punctuation"] = True
        if char.isspace():
            flags["has_unicode_whitespace"] = True
    return flags


def check_letters(text, counts):
    """counts of latin and other letters, and the words that mix alphabets."""
    letters = count_letter_kinds(counts)
    non_latin = letters["cyrillic_letter"] + letters["other_script_letter"]
    total_letters = sum(letters.values())
    non_latin_ratio = 0.0
    if total_letters > 0:
        non_latin_ratio = non_latin / total_letters
    return {
        "has_non_latin_letters": non_latin > 0,
        "has_other_script_letters": letters["other_script_letter"] > 0,
        "has_cyrillic_letters": letters["cyrillic_letter"] > 0,
        "mixed_script_words": count_mixed_script_words(text),
        "latin_letters": letters["latin_letter"],
        "non_latin_letters": non_latin,
        "letter_count": total_letters,
        "non_latin_letter_ratio": non_latin_ratio,
    }


def describe_song_characters(text):
    """return the character checks of one song as a dictionary of flags and counts."""
    counts = Counter(text)
    checks = {"is_text": True}
    checks.update(check_control_characters(counts))
    checks.update(check_non_ascii(counts))
    checks["has_replacement"] = "\ufffd" in counts
    checks["has_object_placeholder"] = "\ufffc" in counts
    checks["mojibake_suspected"] = MOJIBAKE.search(text) is not None
    checks.update(check_letters(text, counts))
    return checks


ROW_COLUMNS = ["is_text", "latin8_compatible", "has_non_ascii",
               "has_unicode_punctuation", "has_unicode_whitespace",
               "has_format_controls", "has_c1_controls", "has_unexpected_controls",
               "has_replacement", "has_object_placeholder", "mojibake_suspected",
               "has_non_latin_letters", "has_other_script_letters", "has_cyrillic_letters",
               "mixed_script_words", "latin_letters", "non_latin_letters", "letter_count",
               "non_latin_letter_ratio"]
FLAG_COLUMNS = ["is_text", "latin8_compatible", "mojibake_suspected"]
CHARACTER_COLUMNS = ["character", "escaped", "codepoint", "name", "category",
                     "kind", "latin8_compatible", "occurrences", "rows"]


def character_table(occurrences, row_counts):
    """one row per non-ascii character: its code, name, kind and how often it appears."""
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
    return characters.reset_index(drop=True)


def audit_lyrics(lyrics):
    """check the characters of every song in a series. nothing is changed.

    returns (one row of flags per song, one row per non-ascii character with its counts)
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

    # The yes/no columns use pandas' "boolean" type, which allows missing values
    rows = pd.DataFrame(records, index=lyrics.index, columns=ROW_COLUMNS)
    for column in ROW_COLUMNS:
        if column.startswith("has_") or column in FLAG_COLUMNS:
            rows[column] = rows[column].astype("boolean")
    return rows, character_table(occurrences, row_counts)
