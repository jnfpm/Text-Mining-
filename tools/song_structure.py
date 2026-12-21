# Song structure - short section markers and controlled word edits for the explanations

import re

from tools.lyric_cleaning import SECTION, shorten_elongations

# Word lists for the edit experiments of the explainable AI part
SWEAR_WORDS = {"fuck", "fucking", "fucked", "shit", "bitch", "bitches", "damn",
               "motherfucker", "motherfuckers", "ass", "asshole", "hoe", "hoes"}
SLURS = {"nigga", "niggas", "nigger", "niggers"}
EXPLICIT_WORDS = SWEAR_WORDS | SLURS
SLANG = {"gonna": "going to", "wanna": "want to", "gotta": "have to",
         "tryna": "trying to", "ain't": "is not", "ya": "you", "lemme": "let me"}
ROMANCE_WORDS = {"love", "baby", "darling", "kiss", "heart", "lover", "honey"}
PLACES = {"london", "paris", "atlanta", "chicago", "brooklyn", "california"}
SUBSTITUTIONS = {"truck": "car", "whiskey": "drink", "highway": "road",
                 "lonely": "alone", "dollar": "money", "boulevard": "street"}

WORD = re.compile(r"\b[\w']+\b")
BRACKET = re.compile(r"\[([^\]\n]*)\]")


def role_of_header(header):
    """turn a header like "verse 2" or "chorus x2" into a short role like "verse"."""
    role = header.lower().split()[0]
    role = re.sub(r"\d+$", "", role)
    return role


def clean_roles(text):
    """replace every section header by a short role marker such as [verse] or [chorus].

    performer names and numbers are removed, so the model sees the structure of the
    song but never the artist. brackets that are not headers are deleted.
    """
    # Bracketed headers: [Verse 1: Drake] -> [verse]
    pieces = []
    last_end = 0
    for match in BRACKET.finditer(text):
        pieces.append(text[last_end:match.start()])
        section = SECTION.fullmatch(match.group(1).strip())
        if section is None:
            pieces.append(" ")
        else:
            pieces.append("[" + role_of_header(section["header"]) + "]")
        last_end = match.end()
    pieces.append(text[last_end:])
    cleaned = "".join(pieces)

    # Headers written without brackets: "Chorus: I love you" -> "[chorus]" + "I love you"
    lines = []
    for line in cleaned.split("\n"):
        section = SECTION.fullmatch(line.strip())
        if section is not None and ":" in line:
            lines.append("[" + role_of_header(section["header"]) + "]")
            payload = section["payload"]
            if payload:
                lines.append(payload)
        else:
            lines.append(line)
    return "\n".join(lines)


def edit_one_word(word, edit):
    """return the replacement of one word for the chosen edit."""
    lower_word = word.lower()
    if edit == "slang":
        return SLANG.get(lower_word, word)
    if edit == "substitute":
        return SUBSTITUTIONS.get(lower_word, word)
    if edit == "romance" and lower_word in ROMANCE_WORDS:
        return ""
    if edit == "places" and lower_word in PLACES:
        return ""
    if edit == "explicit" and lower_word in EXPLICIT_WORDS:
        return ""
    return word


def edit_words(text, edit):
    """make one controlled change to a song, used to test what the model relies on.

    edit: "shorten", "slang", "substitute", "romance", "places" or "explicit"
    """
    if edit == "shorten":
        return shorten_elongations(text)

    # Whole words only, so parts of innocent words stay intact
    pieces = []
    last_end = 0
    for match in WORD.finditer(text):
        pieces.append(text[last_end:match.start()])
        pieces.append(edit_one_word(match.group(), edit))
        last_end = match.end()
    pieces.append(text[last_end:])
    return "".join(pieces)
