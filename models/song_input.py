# Lyrics - give skorch one row per song, even when it contains several passages

import re
from collections import Counter

import numpy as np
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from config import CHECKPOINTS
from models.transformer import split_into_pieces, truncate_ids

VOCABULARY_SIZE = 30000
SECTION = re.compile(r"(\[[a-z-]+\])", re.I)


def separate_sections(text):
    """Return pairs of section roles and lyrics in the original order."""
    parts = SECTION.split(text)
    sections = [("other", parts[0])]
    for i in range(1, len(parts), 2):
        role = parts[i][1:-1].lower()
        if role in ("hook", "refrain"):
            role = "chorus"
        sections.append((role, parts[i + 1]))
    return [(role, words) for role, words in sections if words.strip()]


def reserve_chorus(roles, passages, limit):
    """Reserve one third for one hook. Share verse space between early and late lines."""
    if not roles:
        return truncate_ids(passages[0], limit, "head_tail"), False
    all_ids = []
    verses = []
    hook = []
    for role, passage in zip(roles, passages):
        positions = list(range(len(all_ids), len(all_ids) + len(passage)))
        all_ids.extend(passage)
        if role == "chorus" and not hook:
            hook = positions
        if role == "verse":
            verses.extend(positions)
    eligible = bool(verses and hook)
    if len(all_ids) <= limit or not eligible:
        return truncate_ids(all_ids, limit, "head_tail"), eligible

    chosen = set(hook[:limit // 3])
    room = limit - len(chosen)
    chosen.update(verses[:room // 2])
    chosen.update(verses[-(room - room // 2):])
    # Fill leftover space from the rest of the chorus, then from other sections.
    for position in hook + list(range(len(all_ids))):
        if len(chosen) == limit:
            break
        chosen.add(position)
    return [all_ids[i] for i in sorted(chosen)], eligible


def choose_units(text, mode):
    """Return lines, distinct lines with counts, sections or the entire song."""
    if mode in ("sections", "verse_chorus"):
        sections = separate_sections(text)
        if sections:
            return [words for role, words in sections], [role for role, words in sections]
    if mode in ("lines", "line_attention", "distinct", "counts"):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            return lines, []
    return [text], []


def collapse_lines(lines):
    """Keep the original spelling of the first occurrence and count later copies."""
    first = {}
    counts = Counter()
    for line in lines:
        key = " ".join(line.lower().split())
        first.setdefault(key, line)
        counts[key] += 1
    return list(first.values()), list(counts.values())


def make_pieces(passages, roles, mode, width, maximum):
    """Return visible pieces, whether tokens were lost and verse/chorus eligibility."""
    ids = passages[0]
    if mode == "verse_chorus":
        chosen, eligible = reserve_chorus(roles, passages, width)
        return [chosen], sum(len(part) for part in passages) > width, eligible
    if mode in ("head", "head_tail"):
        return [truncate_ids(ids, width, mode)], len(ids) > width, False
    if mode == "overlap":
        pieces = []
        for start in range(0, max(1, len(ids)), width * 3 // 4):
            pieces.append(ids[start:start + width])
            if start + width >= len(ids) or len(pieces) == maximum:
                break
        return pieces, start + width < len(ids), False
    if mode in ("chunks", "attention", "mean", "multihead"):
        return split_into_pieces(ids, width, maximum), len(ids) > width * maximum, False

    lost = len(passages) > maximum or any(len(part) > width for part in passages)
    return [part[:width] for part in passages[:maximum]], lost, False


class SongReader:
    """Learn a vocabulary or load a checkpoint's tokenizer, and scale numeric columns."""

    def __init__(self, settings):
        """Store dimensions and reserve zero for padding in word models."""
        self.settings = settings
        self.mode = settings["reading"]
        self.maximum = settings["pieces"]
        self.length = settings["length"]
        self.pad = 0
        self.tokenizer = None
        self.vocabulary = {}
        self.scaler = None

    def fit(self, table):
        """Use only the training lyrics for all fitted quantities."""
        name = self.settings["model"]
        if name in CHECKPOINTS:
            from transformers import AutoTokenizer

            checkpoint = self.settings["checkpoint"]
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
            except OSError:
                self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
            self.pad = self.tokenizer.pad_token_id
            self.start, self.end = self.tokenizer("")["input_ids"]
        else:
            words = Counter()
            for text in table.iloc[:, 0]:
                words.update(text.split())
            for word, count in words.most_common(VOCABULARY_SIZE):
                self.vocabulary[word] = len(self.vocabulary) + 2
        if table.shape[1] > 1:
            self.scaler = StandardScaler().fit(table.iloc[:, 1:])
        return self

    def tokenize(self, units):
        """Turn passages into token IDs before truncating them."""
        if self.tokenizer is not None:
            result = self.tokenizer(units, add_special_tokens=False, verbose=False)
            return result["input_ids"]
        passages = []
        for unit in units:
            passages.append([self.vocabulary.get(word, 1) for word in unit.split()])
        return passages

    def encode_song(self, text):
        """Return the excerpt actually read and its coverage information."""
        units, roles = choose_units(text, self.mode)
        repeats = [1] * len(units)
        if self.mode in ("distinct", "counts"):
            units, repeats = collapse_lines(units)
        passages = self.tokenize(units)
        width = self.length
        if self.tokenizer is not None:
            width -= 2
        pieces, lost, eligible = make_pieces(passages, roles, self.mode, width, self.maximum)
        if self.tokenizer is not None:
            pieces = [[self.start] + piece + [self.end] for piece in pieces]
        elif not pieces[0]:
            pieces[0] = [1]
        tokens = sum(len(part) for part in passages)
        return pieces, repeats, (tokens, lost, eligible)

    def transform(self, table):
        """Return padded PyTorch inputs plus per-song token and truncation records."""
        shape = (len(table), self.maximum, self.length)
        ids = np.full(shape, self.pad, dtype=np.int32)
        counts = np.zeros(shape[:2], dtype=np.float32)
        numbers = np.empty((len(table), 0), dtype=np.float32)
        if self.scaler is not None:
            numbers = self.scaler.transform(table.iloc[:, 1:]).astype(np.float32)
        coverage = []
        texts = tqdm(table.iloc[:, 0], desc="Tokenizing", disable=len(table) < 500)
        for row, text in enumerate(texts):
            pieces, repeats, record = self.encode_song(text)
            coverage.append(record)
            for column, piece in enumerate(pieces):
                ids[row, column, :len(piece)] = piece
                if self.mode == "counts":
                    counts[row, column] = np.log1p(repeats[column])
        inputs = {"ids": ids, "counts": counts, "numbers": numbers}
        return inputs, np.array(coverage, dtype=int)
