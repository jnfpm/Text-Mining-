# Lyric cleaning - functions that clean brackets, headers, credits and punctuation

import re
import unicodedata

# Names of song sections, e.g. "verse", "pre-chorus", "guitar solo"
SECTION_NAME = (
    r"(?:pre[ -]?(?:chorus|hook|drop)|post[ -]?(?:chorus|hook)|"
    r"verse|chorus|hook|refrain|bridge|intro|outro|interlude|"
    r"instrumental(?:[ -](?:break|intro|outro|bridge))?|"
    r"guitar[ -]solo|solo|breakdown|break|drop|spoken(?:[ -]word)?)"
)

# A full section header: a name, an optional number ("Verse 2"), an optional
# repeat count ("Chorus x2") and an optional text after a colon ("Verse 1: Drake")
SECTION = re.compile(
    rf"(?P<header>{SECTION_NAME}(?:\s*(?:\d+|one|two|three|four|five|six|[ivx]+))?"
    r"(?:\s*(?:[x×]\s*\d+|\d+\s*[x×]))?)(?:\s*:\s*(?P<payload>.*))?",
    re.IGNORECASE,
)

# Credits like "Produced by Metro Boomin" or "Lyrics: John Smith"
PRODUCTION = re.compile(
    r"(?:produced\s+by|prod\.?\s+by|written\s+by|lyrics\s+by|music\s+by|"
    r"translated\s+by|performed\s+by|vocals\s+by|"
    r"(?:producer|production|songwriter|lyrics|music|vocals)\s*:)\s*\S.*",
    re.IGNORECASE,
)

# Markers for words the transcriber could not understand: [?], [...], [inaudible]
UNKNOWN = re.compile(r"(?:[?*.…]+|inaudible|unintelligible|unknown)", re.IGNORECASE)

# Anything written between square brackets
BRACKETS = re.compile(r"\[([^\[\]]*)\]")

# "Lyrics from Snippet": only part of the song was heard, the note is not a lyric
SNIPPET_NOTICE = re.compile(
    r"^[\s\[\(\*]*lyrics\s+from\b[^\n]{0,40}?\bsnippets?\b[^\n]{0,40}$",
    re.IGNORECASE | re.MULTILINE,
)

# The same letter three or more times in a row ("ooooh", "yeaaah")
STRETCHED_LETTERS = re.compile(r"([^\W\d_])\1{2,}")

APOSTROPHES = "'’"
JOINERS = "‌‍"
LINE_ENDINGS = "\r\n\v\f\x85  "
NAME_CONNECTORS = {"and", "with", "the", "of", "de", "del", "la", "feat.", "ft.", "&", "/", "+"}
GROUP_WORDS = {"all", "both", "choir", "company"}


def check_text(text):
    """stop with a clear message when the lyrics are not a string."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")


def is_performer_credit(text):
    """return true when the text looks like a list of names, e.g. "drake & future"."""
    words = text.split()
    if len(words) == 0 or len(words) > 12 or len(text) > 120:
        return False
    if not re.fullmatch(r"[\w\s.,'’&/+()–—-]+", text):
        return False

    # Every word that is not a connector must be capitalised, like a name
    names = []
    for word in words:
        if word.casefold() not in NAME_CONNECTORS:
            names.append(word)
    if len(names) == 0:
        return False
    for word in names:
        has_capital = False
        for char in word:
            if char.isupper():
                has_capital = True
        if not has_capital and word.casefold() not in GROUP_WORDS:
            return False
    return True


def keep_or_remove(original, remove):
    """a removed bracket becomes a space, a kept bracket stays as it was."""
    if remove:
        return " "
    return original


def clean_header_bracket(original, section, options):
    """clean a section header like [chorus] or [verse 1: drake]."""
    header = section.group("header")
    payload = section.group("payload")
    if payload and header.casefold().startswith("spoken"):
        return keep_or_remove(original, options["remove_sung_brackets"])

    performer = False
    if payload:
        performer = is_performer_credit(payload)
    if payload and not performer:
        # [Chorus: I love you] keeps the sung words when the header is removed
        if options["remove_section_headers"]:
            return f"[{payload}]"
        return original

    removes_performer = performer and options["remove_performer_names"]
    if not options["remove_section_headers"] and not removes_performer:
        return original

    # Keep only the parts that were not switched off
    kept_parts = []
    if not options["remove_section_headers"]:
        kept_parts.append(header)
    if not options["remove_performer_names"] and payload:
        kept_parts.append(payload)
    if len(kept_parts) == 0:
        return " "
    return "[" + ": ".join(kept_parts) + "]"


def clean_one_bracket(original, content, options):
    """decide what replaces one [bracket]. options is a dict of the switches."""
    if content == "" or UNKNOWN.fullmatch(content):
        return keep_or_remove(original, options["remove_unknown_markers"])

    # A bracket that spans several lines is sung text (backing vocals)
    for char in content:
        if char in LINE_ENDINGS:
            return keep_or_remove(original, options["remove_sung_brackets"])

    if PRODUCTION.fullmatch(content):
        return keep_or_remove(original, options["remove_production_credits"])

    section = SECTION.fullmatch(content)
    if section is None:
        # Not a header and not a credit, so it is sung text like [Oh yeah]
        return keep_or_remove(original, options["remove_sung_brackets"])
    return clean_header_bracket(original, section, options)


def clean_brackets(text, remove_section_headers=False, remove_performer_names=True,
                   remove_production_credits=True, remove_unknown_markers=True,
                   remove_bracket_symbols=False, remove_sung_brackets=False):
    """clean every [bracket] of a song: headers, performer names, credits and markers."""
    check_text(text)
    options = {
        "remove_section_headers": remove_section_headers,
        "remove_performer_names": remove_performer_names,
        "remove_production_credits": remove_production_credits,
        "remove_unknown_markers": remove_unknown_markers,
        "remove_sung_brackets": remove_sung_brackets,
    }

    # Rebuild the song piece by piece: text between brackets, then the cleaned bracket
    pieces = []
    last_end = 0
    for match in BRACKETS.finditer(text):
        pieces.append(text[last_end:match.start()])
        content = match.group(1).strip()
        pieces.append(clean_one_bracket(match.group(), content, options))
        last_end = match.end()
    pieces.append(text[last_end:])
    result = "".join(pieces)

    if remove_bracket_symbols:
        result = result.replace("[", "").replace("]", "")
    if result == text:
        return text
    return result.strip()


def clean_unbracketed_headers(text, remove_section_headers=False, remove_production_credits=True):
    """clean headers written without brackets, like a line "chorus:" or "produced by x"."""
    check_text(text)
    output = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip(LINE_ENDINGS)
        ending = line[len(body):]
        content = body.strip()
        if remove_production_credits and PRODUCTION.fullmatch(content):
            continue
        section = None
        if remove_section_headers:
            section = SECTION.fullmatch(content)
        if section is None:
            output.append(line)
        elif section.group("payload"):
            # "Chorus: I love you" keeps the lyrics after the colon
            output.append(section.group("payload") + ending)
    result = "".join(output)
    if result != text and result.strip() == "":
        return ""
    return result


def deduplicate_lines(text):
    """keep only the first copy of every repeated line (case and spaces ignored)."""
    check_text(text)
    output = []
    seen = set()
    for line in text.splitlines(keepends=True):
        key = " ".join(unicodedata.normalize("NFC", line).split()).casefold()
        if key != "" and key in seen:
            continue
        if key != "":
            seen.add(key)
        output.append(line)
    return "".join(output)


def is_word_character(char):
    """letters, digits and accents belong to words."""
    return char.isalnum() or unicodedata.category(char).startswith("M")


def is_inside_word(text, position):
    """true when the character at position has word characters on both sides (don't, rock'n'roll)."""
    if position == 0 or position == len(text) - 1:
        return False
    return is_word_character(text[position - 1]) and is_word_character(text[position + 1])


def remove_punctuation(text):
    """replace punctuation and symbols with spaces, but keep apostrophes inside words."""
    check_text(text)
    output = []
    for position, char in enumerate(text):
        category = unicodedata.category(char)
        if char in APOSTROPHES + JOINERS:
            if is_inside_word(text, position):
                output.append(char)
            else:
                output.append(" ")
        elif category.startswith("P") or category.startswith("S"):
            output.append(" ")
        elif category.startswith("M"):
            # An accent is kept only when it sits on a letter
            if len(output) > 0 and (is_word_character(output[-1]) or output[-1] in JOINERS):
                output.append(char)
            else:
                output.append(" ")
        else:
            output.append(char)
    result = re.sub(r"[ \t]+", " ", "".join(output))
    result = re.sub(r" *([\r\n]) *", r"\1", result)
    return result.strip(" ")


def remove_snippet_notice(text):
    """remove the "lyrics from snippet" notice lines and keep the rest of the song."""
    check_text(text)
    cleaned = SNIPPET_NOTICE.sub("", text)
    if cleaned == text:
        return text
    return cleaned.strip()


def shorten_elongations(text):
    """write stretched words with two letters: "ooooooh" -> "ooh", "yeaaah" -> "yeaah".

    stretched words use many tokens for the same sound. digits are not touched.
    """
    check_text(text)
    return STRETCHED_LETTERS.sub(r"\1\1", text)
