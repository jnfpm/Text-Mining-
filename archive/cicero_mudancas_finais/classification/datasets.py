# Datasets - load the lyrics, keep copies and artists together in one split, save the submission

import hashlib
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

# Two songs are "near copies" when they share at least 78% of their three-word phrases
NEAR_COPY = 0.78
UNKNOWN_ARTISTS = ["", "unknown", "nan", "<na>"]


def load_datasets(data_folder):
    """read the lyrics cleaned by the preprocessing notebook and the submission template.

    only the id, lyrics and tag columns are read: title, artist, year, views and features
    never enter the tables used for training, validation and testing.
    clean_train.csv and clean_val.csv are joined into one table of labelled songs: the
    classifier uses a separate artist and lyric grouped split.
    """
    columns = ["id", "lyrics", "tag"]
    clean_train = pd.read_csv(data_folder / "clean_train.csv", usecols=columns, encoding="utf-8")
    clean_val = pd.read_csv(data_folder / "clean_val.csv", usecols=columns, encoding="utf-8")
    train = pd.concat([clean_train, clean_val], ignore_index=True)
    test = pd.read_csv(data_folder / "clean_test.csv", usecols=["id", "lyrics"], encoding="utf-8")
    template = pd.read_csv(data_folder / "sample_submission.csv", encoding="utf-8")

    # Songs without lyrics become empty strings, so every function gets text
    train["lyrics"] = train["lyrics"].fillna("")
    test["lyrics"] = test["lyrics"].fillna("")

    if set(test["id"]) != set(template["id"]):
        raise ValueError("The test ids and the sample submission ids must be the same.")
    return train, test, template


def read_artists(data_folder):
    """return a dictionary song id -> artist, used only to group the songs for the split.

    the artist never goes into a table that a model reads; only the group numbers are kept.
    """
    artists = {}
    for file_name in ["clean_train.csv", "clean_val.csv"]:
        table = pd.read_csv(data_folder / file_name, usecols=["id", "artist"], encoding="utf-8")
        for song_id, artist in zip(table["id"], table["artist"]):
            artists[song_id] = artist
    return artists


def load_excluded_ids(excluded_file):
    """read the ids of training songs that are not songs (adverts, articles).

    the first word of each line is the id. empty lines and lines starting with # are skipped.
    """
    excluded_ids = set()
    if not excluded_file.exists():
        return excluded_ids
    with open(excluded_file, encoding="utf-8") as text_file:
        for line in text_file:
            line = line.strip()
            if line == "" or line.startswith("#"):
                continue
            excluded_ids.add(int(line.split()[0]))
    return excluded_ids


def normalize_song(text):
    """lyrics without brackets, punctuation, casing and repeated lines, to compare songs."""
    text = normalize_lyrics(text, repair_mixed_script=True).casefold()
    text = re.sub(r"\[[^\]\n]*\]", " ", text)
    text = re.sub(r"[^\w\n]+", " ", text)
    text = deduplicate_lines(text)
    return " ".join(text.split())


def fingerprint(text):
    """return the sorted set of three-word phrases of a song, as numbers (hashes)."""
    words = text.split()
    codes = set()
    for i in range(len(words) - 2):
        phrase = " ".join(words[i:i + 3])
        codes.add(crc32(phrase.encode("utf-8")))
    return np.array(sorted(codes), dtype=np.uint32)


def join_near_copies(groups, fingerprints):
    """join songs that share at least near_copy of their phrases (covers, remixes).

    comparing every pair of 135,000 songs is too slow. two songs that share 78% of
    their phrases must also share one of their rarest 23% phrases, so each song is
    only compared with the earlier songs that contain one of its rare phrases.
    """
    # Rank every phrase by how many songs use it (rank 0 = the rarest phrase)
    all_codes = np.concatenate(fingerprints)
    values, inverse, counts = np.unique(all_codes, return_inverse=True, return_counts=True)
    order = np.argsort(counts, kind="stable")
    ranks = np.empty(len(values), dtype=np.int32)
    ranks[order] = np.arange(len(values))
    phrase_ranks = ranks[inverse]

    songs_with_phrase = defaultdict(list)
    start = 0
    for row in tqdm(range(len(fingerprints)), desc="Checking similar lyrics"):
        phrases = fingerprints[row]
        size = len(phrases)
        stop = start + size
        rare_count = size - int(np.ceil(NEAR_COPY * size)) + 1
        rare_phrases = np.sort(phrase_ranks[start:stop])[:rare_count]
        start = stop

        # Earlier songs that share one of the rare phrases are the candidates
        candidates = set()
        for phrase in rare_phrases:
            candidates.update(songs_with_phrase[phrase])
            songs_with_phrase[phrase].append(row)

        for other in candidates:
            other_phrases = fingerprints[other]
            if min(size, len(other_phrases)) < NEAR_COPY * max(size, len(other_phrases)):
                continue
            if groups.connected(row, other):
                continue
            shared = len(np.intersect1d(phrases, other_phrases, assume_unique=True))
            union = size + len(other_phrases) - shared
            if shared >= NEAR_COPY * union:
                groups.merge(row, other)


def song_groups(frame, artists):
    """give one group number to songs by the same artist and to copies of the same lyrics.

    a group never gets split between train and validation, so the model
    cannot score well just by remembering an artist or a copy of a song.
    """
    groups = DisjointSet(range(len(frame)))
    first_song_of_artist = {}
    first_copy = {}
    fingerprints = []
    for row in tqdm(range(len(frame)), desc="Grouping songs"):
        artist = str(artists.get(frame["id"].iloc[row], "")).casefold().strip()
        if artist not in UNKNOWN_ARTISTS:
            if artist not in first_song_of_artist:
                first_song_of_artist[artist] = row
            groups.merge(row, first_song_of_artist[artist])

        key = normalize_song(frame["lyrics"].iloc[row])
        if key != "" and key in first_copy:
            # An exact copy: join it and skip the slower near-copy check
            groups.merge(row, first_copy[key])
            fingerprints.append(np.array([], dtype=np.uint32))
        else:
            first_copy[key] = row
            fingerprints.append(fingerprint(key))

    join_near_copies(groups, fingerprints)
    group_numbers = []
    for row in range(len(frame)):
        group_numbers.append(groups[row])
    return np.array(group_numbers)


def grouped_folds(frame, number_of_folds, seed):
    """number the folds with stratifiedgroupkfold: genres balanced, groups never split."""
    splitter = StratifiedGroupKFold(number_of_folds, shuffle=True, random_state=seed)
    folds = np.empty(len(frame), dtype=int)
    fold_number = 0
    for _, rows in splitter.split(frame, frame["tag"], frame["group"]):
        folds[rows] = fold_number
        fold_number = fold_number + 1
    return folds


def make_split(train, artists, seed):
    """split the labelled songs once into 80% training and 20% validation, balanced by genre.

    the test songs of the competition (test.csv) are the final check, so no holdout is kept.
    stratifiedgroupkfold keeps the share of every genre the same on both sides (the genres
    are very unbalanced) and keeps every artist and copy of a song on one side.
    adds the columns group, split and pilot (a small training sample used to compare
    models quickly).
    """
    frame = train.copy().reset_index(drop=True)
    frame["group"] = song_groups(frame, artists)

    # Cut the songs into five balanced parts of 20%: one part is validation,
    # the other four are training. This is a single split, not cross-validation
    folds = grouped_folds(frame, 5, seed)
    frame["split"] = "train"
    frame.loc[folds == 0, "split"] = "validation"

    # The pilot is one eighth of the training songs, about 13,400 songs
    frame["pilot"] = False
    is_train = frame["split"] == "train"
    frame.loc[is_train, "pilot"] = grouped_folds(frame[is_train], 8, seed) == 0

    return frame


def build_submission(test_ids, predictions, template):
    """put the predicted genres in the order of sample_submission.csv."""
    if test_ids.duplicated().any() or template.id.duplicated().any() or set(test_ids) != set(template.id):
        raise ValueError("Expected one prediction per template ID.")
    predicted_by_id = pd.Series(list(predictions), index=list(test_ids))
    submission = template[["id"]].copy()
    submission["tag"] = submission["id"].map(predicted_by_id)
    if submission["tag"].isna().any():
        raise ValueError("Some test songs have no prediction.")
    return submission


def verify_files(folder, hashes):
    for name, expected in hashes.items():
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}. Extract the full submission ZIP.")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        # Windows CSV exports can change record terminators without changing any field.
        if actual != expected and name in {"clean_train.csv", "clean_val.csv", "clean_test.csv"}:
            actual = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        # Git may check out small text files with LF instead of Windows CRLF.
        if actual != expected and path.suffix in {".json", ".txt"}:
            windows = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            actual = hashlib.sha256(windows).hexdigest()
        if actual != expected:
            raise ValueError(f"{name} differs from the verified run. Check the dataset and model.")


def saved_split(train, saved):
    if not saved.id.isin(train.id).all() or not set(saved.split) == {"train", "validation"}:
        raise ValueError("Incompatible split IDs or partitions.")
    if saved.groupby("group").split.nunique().max() > 1:
        raise ValueError("A group crosses the split.")
    return train.merge(saved, on="id", validate="one_to_one")


def align_scores(frame, order, scores, classes):
    """Match scores by ID even if the caller changed the row order."""
    if order.id.duplicated().any() or frame.id.duplicated().any() or set(order.id) != set(frame.id):
        raise ValueError("Prediction IDs and data must match one to one.")
    if scores.shape != (len(order), len(classes)) or not np.isfinite(scores).all():
        raise ValueError("Invalid probability array.")
    positions = pd.Index(order.id).get_indexer(frame.id)
    if "tag" in order and not np.array_equal(order.tag.to_numpy()[positions], frame.tag):
        raise ValueError("Validation labels changed.")
    return scores[positions]
