# Preprocessing pipeline - cleans the lyrics before a transformer reads them
#
# Only the lyrics are used: artist, year, title and features never reach the model,
# even though some names may still appear in the lyrics. Frozen settings use the original order.

import re
from classification.config import ANNOTATIONS
from tools.lyric_cleaning import BRACKETS, SECTION, SECTION_NAME, UNKNOWN, PRODUCTION, is_performer_credit
from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException
from tqdm import tqdm
from unidecode import unidecode

from tools.lyric_cleaning import (
    clean_brackets,
    clean_unbracketed_headers,
    deduplicate_lines,
    remove_snippet_notice,
    shorten_elongations,
)
from tools.song_structure import clean_roles
from tools.text_quality import LATIN8_CHARACTERS, normalize_lyrics

# langdetect guesses with random numbers; a fixed seed gives the same answer every run
DetectorFactory.seed = 0
CHARACTERS_FOR_LANGUAGE = 1000      # limit detection to a short prefix for speed

# Unicode code points used by emojis: pictographs, symbols, dingbats, flags,
# skin tones, the joiner that glues emojis together and the emoji style selectors
EMOJI_RANGES = [
    (0x1F000, 0x1FAFF),     # faces, hands, animals, food, flags, skin tones ...
    (0x2600, 0x27BF),       # sun, heart, music notes and other dingbats
    (0x2B00, 0x2BFF),       # stars and arrows used as emojis
    (0xFE00, 0xFE0F),       # selectors that ask for the emoji style of a character
    (0x200D, 0x200D),       # zero width joiner, glues emojis into one picture
    (0x20E3, 0x20E3),       # keycap, as in 1️⃣
    (0xE0020, 0xE007F),     # tags used by some flags
]


def is_emoji(character):
    """true when the character is inside one of the emoji ranges."""
    code = ord(character)
    for start, end in EMOJI_RANGES:
        if start <= code <= end:
            return True
    return False


def remove_emojis(text):
    """remove every emoji from the lyrics of one song."""
    kept_characters = []
    for character in text:
        if not is_emoji(character):
            kept_characters.append(character)
    return "".join(kept_characters)


def squeeze_spaces(text):
    """replace two or more spaces in a row by one space (left behind by removed emojis)."""
    while "  " in text:
        text = text.replace("  ", " ")
    return text


def convert_to_latin8(text):
    """write every character with the latin-8 (iso-8859-14) alphabet.

    characters of latin-8 stay as they are (a, é, ŵ, ...). every other character is
    written with latin letters by unidecode: "привет" -> "privet", "ă" -> "a".
    """
    converted = []
    for character in text:
        if character in LATIN8_CHARACTERS:
            converted.append(character)
        else:
            converted.append(unidecode(character))
    return "".join(converted)


def handle_annotations(text, strategy):
    """Keep sung words. Remove unknown markers, likely names and production credits."""
    if strategy not in ANNOTATIONS:
        raise ValueError("Unknown annotation strategy")

    def header(section):
        if strategy == "drop":
            return " "
        role = section["header"].lower()
        if strategy == "generic_role":
            role = re.match(SECTION_NAME, role).group()
        return "[" + role + "]"

    def bracket(match):
        content = match[1].strip()
        section = SECTION.fullmatch(content)
        if section:
            return header(section)
        if PRODUCTION.fullmatch(content) or UNKNOWN.fullmatch(content):
            return " "
        if "\n" not in content and is_performer_credit(content):
            return " "
        return content

    lines = []
    for line in BRACKETS.sub(bracket, text).splitlines():
        content = line.strip()
        if PRODUCTION.fullmatch(content):
            continue
        section = SECTION.fullmatch(content)
        if section:
            line = header(section)
            payload = section["payload"]
            if payload and not is_performer_credit(payload):
                line += " " + payload
        if line.strip():
            lines.append(line)
    return "\n".join(lines)


class PreprocessingPipeline:
    """cleans song lyrics. each option switches one cleaning step on or off.

    nothing is learned from the data, so the same cleaning can be used on the
    training, validation and test songs without any leakage.
    """

    def __init__(self, section_roles=False, remove_section_headers=False,
                 remove_repeated_lines=False, remove_sung_brackets=False,
                 remove_unknown_markers=True, shorten_elongations=False,
                 remove_snippet_notice=True, lowercase=False, annotation=None):
        """store which cleaning steps are switched on."""
        self.annotation = annotation
        self.section_roles = section_roles
        self.remove_section_headers = remove_section_headers
        self.remove_repeated_lines = remove_repeated_lines
        self.remove_sung_brackets = remove_sung_brackets
        self.remove_unknown_markers = remove_unknown_markers
        self.shorten_elongations = shorten_elongations
        self.remove_snippet_notice = remove_snippet_notice
        self.lowercase = lowercase

    def clean_song(self, text):
        """run every switched-on cleaning step, in order, on the lyrics of one song."""
        # Fix broken accents, curly quotes and invisible characters first
        text = normalize_lyrics(text, preserve_lines=True)

        # Always done: no emojis, and every character written in the latin-8 alphabet
        text = remove_emojis(text)
        text = convert_to_latin8(text)
        text = squeeze_spaces(text)

        # "Lyrics from Snippet" is a note from the website, not part of the song
        if self.remove_snippet_notice:
            text = remove_snippet_notice(text)

        # "ooooooh" and "oooh" become the same word
        if self.shorten_elongations:
            text = shorten_elongations(text)

        if self.annotation is not None:
            text = handle_annotations(text, self.annotation)
        else:
            # Historical two-pass cleaner. Preserve exact inputs to the fitted weights.
            # [Verse 1: Drake] becomes [verse]: the structure stays, the artist name goes
            if self.section_roles:
                text = clean_roles(text)

            # Remove recognized performer and production credits. Unmarked names can remain.
            text = clean_brackets(
                text,
                remove_section_headers=self.remove_section_headers,
                remove_performer_names=True,
                remove_production_credits=True,
                remove_unknown_markers=self.remove_unknown_markers,
                remove_sung_brackets=self.remove_sung_brackets,
            )
            text = clean_unbracketed_headers(text, remove_section_headers=self.remove_section_headers)

        # A chorus sung four times is read only once, leaving room for other lines
        if self.remove_repeated_lines:
            text = deduplicate_lines(text)
        if self.lowercase:
            text = text.lower()
        return text

    def transform(self, lyrics):
        """clean a list (or series) of lyrics and return a list of cleaned texts."""
        cleaned = []
        for text in tqdm(list(lyrics), desc="Cleaning lyrics", disable=len(lyrics) < 2000):
            cleaned.append(self.clean_song(text))
        return cleaned


def make_cleaning(options):
    """build the pipeline from a dictionary of options, e.g. the "cleaning" part of the settings."""
    if "annotation" in options:
        conflicting = {"section_roles", "remove_section_headers", "remove_sung_brackets",
                       "remove_unknown_markers"}
        if conflicting.intersection(options):
            raise ValueError("Choose one annotation strategy without historical switches.")
    return PreprocessingPipeline(**options)


def is_english(text):
    """true when langdetect thinks the lyrics are written in english."""
    try:
        language = detect(text[:CHARACTERS_FOR_LANGUAGE])
    except LangDetectException:
        # songs with no letters at all cannot be detected; they are kept
        return True
    return language == "en"


def drop_non_english(songs):
    """keep only the english songs of a table of labelled songs (clean_train + clean_val).

    the test songs are never dropped, because every one of them needs a prediction.
    """
    keep = []
    for text in tqdm(songs["lyrics"], desc="Detecting the language"):
        keep.append(is_english(text))
    english_songs = songs[keep]
    print(f"Non-english songs dropped: {len(songs) - len(english_songs):,} of {len(songs):,}")
    return english_songs
