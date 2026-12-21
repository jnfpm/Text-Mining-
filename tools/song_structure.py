# Lyrics - preserve section roles and measure changes between four-line blocks

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from lyric_features import SLURS, SWEAR_WORDS, count_in, find_words
from tools.lyric_cleaning import _SECTION, shorten_elongations

SLANG = {"gonna": "going to", "wanna": "want to", "gotta": "have to",
         "tryna": "trying to", "ain't": "is not", "ya": "you", "lemme": "let me"}
ROMANCE = {"love", "baby", "darling", "kiss", "heart", "lover", "honey"}
PLACES = {"london", "paris", "atlanta", "chicago", "brooklyn", "california"}
SUBSTITUTIONS = {"truck": "car", "whiskey": "drink", "highway": "road",
                 "lonely": "alone", "dollar": "money", "boulevard": "street"}
EXPLICIT = SWEAR_WORDS | SLURS
WORD = re.compile(r"\b[\w']+\b")


def clean_roles(text):
    """Keep approved roles without any name, numbering or original bracket content."""
    def replace_header(match):
        """Return a short section marker or remove the bracket."""
        section = _SECTION.fullmatch(match.group(1).strip())
        if not section:
            return " "
        role = section["header"].lower().split()[0]
        role = re.sub(r"\d+$", "", role)
        return f"[{role}]"

    cleaned = re.sub(r"\[([^\]\n]*)\]", replace_header, text)
    lines = []
    for line in cleaned.split("\n"):
        section = _SECTION.fullmatch(line.strip())
        if section and ":" in line:
            line = f"[{section['header'].split()[0].lower()}]"
        lines.append(line)
    return "\n".join(lines)


def edit_words(text, edit):
    """Make one controlled change to a song, for training or sensitivity checks."""
    if edit == "shorten":
        return shorten_elongations(text)

    def replace_word(match):
        """Use whole words so that parts of innocent words stay intact."""
        word = match.group().lower()
        if edit == "slang":
            return SLANG.get(word, match.group())
        if edit == "substitute":
            return SUBSTITUTIONS.get(word, match.group())
        if edit == "romance" and word in ROMANCE:
            return ""
        if edit == "places" and word in PLACES:
            return ""
        if word in EXPLICIT and edit == "mask":
            return "masked"
        if word in EXPLICIT and edit == "explicit":
            return ""
        return match.group()

    return WORD.sub(replace_word, text)


def add_style_features(text):
    """Measure vocabulary and approximate rhyme by repeated line endings."""
    lines = [line.strip().lower() for line in text.splitlines() if line.strip()]
    words = find_words(text)
    distinct = find_words(" ".join(dict.fromkeys(lines)))
    endings = [word[-3:] for word in re.findall(r"[a-z]+(?=\W*$)", text.lower(), re.M)]
    return {
        "slang_rate": count_in(words, SLANG) / max(1, len(words)),
        "swear_variety": len(set(words) & SWEAR_WORDS),
        "swear_unique_lines": count_in(distinct, SWEAR_WORDS) / max(1, len(distinct)),
        "ending_repeat": (len(endings) - len(set(endings))) / max(1, len(endings)),
    }


def split_blocks(text):
    """Group successive nonempty lines in fours."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return [" ".join(lines[i:i + 4]) for i in range(0, len(lines), 4)]


class DiscourseFeatures:
    """Compare nearby passages using the training vocabulary."""

    def fit(self, texts):
        """Learn the word weights from training blocks."""
        blocks = []
        for text in texts:
            blocks.extend(split_blocks(text))
        self.vectorizer = TfidfVectorizer(max_features=30000, dtype=np.float32)
        self.vectorizer.fit(blocks)
        return self

    def transform(self, texts):
        """Summarise adjacent cosine similarities and line-initial connectives."""
        rows = []
        for text in texts:
            blocks = split_blocks(text)
            similarities = np.zeros(1)
            if len(blocks) > 1:
                vectors = self.vectorizer.transform(blocks)
                # TF-IDF rows have unit length, so their dot product is cosine similarity.
                products = vectors[:-1].multiply(vectors[1:])
                similarities = np.asarray(products.sum(axis=1)).ravel()
            row = {"topic_mean": similarities.mean(), "topic_min": similarities.min(),
                   "topic_std": similarities.std(), "short": int(len(blocks) < 2)}
            for word in ("then", "because", "but"):
                row[word] = len(re.findall(rf"^\s*{word}\b", text, re.M | re.I))
            rows.append(row)
        return pd.DataFrame(rows, dtype=np.float32)
