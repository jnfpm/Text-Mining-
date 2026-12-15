# Lyrics - keep alternate versions and songs by one artist together

import re
from collections import defaultdict
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import DisjointSet
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from tools.lyric_cleaning import deduplicate_lines
from tools.text_quality import normalize_lyrics

NEAR_COPY = 0.78


def normalize_song(text):
    """Ignore bracket annotations, punctuation, casing and extra repeated lines."""
    text = normalize_lyrics(text, repair_mixed_script=True).casefold()
    text = re.sub(r"\[[^\]\n]*\]", " ", text)
    text = re.sub(r"[^\w\n]+", " ", text)
    return " ".join(deduplicate_lines(text).split())


def fingerprint(text):
    """Return a compact sorted set of three-word sequences for one song."""
    words = text.split()
    codes = set()
    for i in range(len(words) - 2):
        phrase = " ".join(words[i:i + 3])
        codes.add(crc32(phrase.encode("utf-8")))
    return np.array(sorted(codes), dtype=np.uint32)


def join_near_copies(groups, fingerprints):
    """Use shared rare phrases to find candidates and check their Jaccard similarity."""
    # A match must share at least 78% of each set. Even the rarest 23% must
    # contain a shared phrase. Sort all sets in the same order for prefix matching.
    codes = np.concatenate(fingerprints)
    values, inverse, counts = np.unique(codes, return_inverse=True, return_counts=True)
    order = np.argsort(counts, kind="stable")
    ranks = np.empty(len(values), dtype=np.int32)
    ranks[order] = np.arange(len(values))
    ranked = ranks[inverse]
    del inverse, values, order, ranks, codes
    postings = defaultdict(list)
    start = 0
    for row, phrases in enumerate(tqdm(fingerprints, desc="Checking similar lyrics")):
        size = len(phrases)
        stop = start + size
        length = size - int(np.ceil(NEAR_COPY * size)) + 1
        prefix = np.sort(ranked[start:stop])[:length]
        start = stop
        candidates = set()
        for code in prefix:
            candidates.update(postings[code])
            postings[code].append(row)
        for other in candidates:
            previous = fingerprints[other]
            if min(size, len(previous)) < NEAR_COPY * max(size, len(previous)):
                continue
            if groups.connected(row, other):
                continue
            same = len(np.intersect1d(phrases, previous, assume_unique=True))
            if same >= NEAR_COPY * (size + len(previous) - same):
                groups.merge(row, other)


def song_groups(frame, by_artist=True):
    """Join copies transitively, even for covers released by different artists."""
    groups = DisjointSet(range(len(frame)))
    first_copy = {}
    first_artist = {}
    fingerprints = []
    for row, song in enumerate(tqdm(frame.itertuples(), total=len(frame), desc="Grouping")):
        artist = str(getattr(song, "artist", "")).casefold().strip()
        if by_artist and artist not in ("", "unknown", "nan", "<na>"):
            groups.merge(row, first_artist.setdefault(artist, row))
        key = normalize_song(song.lyrics)
        if key and key in first_copy:
            groups.merge(row, first_copy[key])
            fingerprints.append(np.array([], dtype=np.uint32))
        else:
            first_copy[key] = row
            fingerprints.append(fingerprint(key))
    join_near_copies(groups, fingerprints)
    return np.array([groups[row] for row in range(len(frame))])


def grouped_folds(frame, count, seed):
    """Number the folds without splitting a group."""
    splitter = StratifiedGroupKFold(count, shuffle=True, random_state=seed)
    folds = np.empty(len(frame), dtype=int)
    for i, (_, rows) in enumerate(splitter.split(frame, frame.tag, frame.group)):
        folds[rows] = i
    return folds


def make_split(frame, seed, by_artist=True):
    """Use 80/10/10 partitions and fix five validation folds for decision fitting."""
    frame = frame.copy().reset_index(drop=True)
    frame["lyrics"] = frame.lyrics.fillna("")
    frame["group"] = song_groups(frame, by_artist)
    folds = grouped_folds(frame, 10, seed)
    frame["split"] = np.select([folds == 0, folds == 1],
                               ["holdout", "validation"], default="train")
    frame["screen"] = folds == 2
    frame["fold"] = -1
    valid = frame.split == "validation"
    frame.loc[valid, "fold"] = grouped_folds(frame[valid], 5, seed)
    counts = pd.crosstab(frame.split, frame.tag)
    print(counts)
    if len(counts) != 3 or (counts == 0).any().any():
        raise ValueError("A genre is missing in a split. Use more independent songs.")
    return frame
