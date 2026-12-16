# TF-IDF baseline - two lyrics-only linear models on exactly the same split as the submitted RoBERTa
#
# Run it from the project folder (CPU only, about 3 minutes, no test data used):
#   python -m classification.tfidf_baseline
#
# It saves the validation predictions in data/final_model/tfidf_validation.npz, which
# python -m classification.contributions compares with RoBERTa song by song.

import argparse
import json
import re
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from transformers import AutoTokenizer

from classification.config import DATA_FOLDER, MODEL_FOLDER
from classification.preprocessing import make_cleaning

# --- Settings (fixed in advance, never tuned on the validation songs) ---
WORD_PATTERN = r"(?u)\b\w+(?:'\w+)*\b"     # a word, keeping contractions like don't together
SGD_PASSES = 25
SGD_ALPHA = 1e-5
SEED = 39
OUTPUT_FILE = MODEL_FOLDER / "tfidf_validation.npz"


# --- Step 1: the same songs as the submitted model ---

def read_excluded_ids():
    """the ids of the reviewed non-songs that never enter training."""
    excluded = set()
    for line in (DATA_FOLDER / "excluded_ids.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            excluded.add(int(line.split()[0]))
    return excluded


def load_songs():
    """training and validation songs of the saved grouped split.

    the validation songs come in the same order as the saved roberta predictions.
    """
    columns = ["id", "tag", "lyrics"]
    first = pd.read_csv(DATA_FOLDER / "clean_train.csv", usecols=columns, encoding="utf-8")
    second = pd.read_csv(DATA_FOLDER / "clean_val.csv", usecols=columns, encoding="utf-8")
    songs = pd.concat([first, second], ignore_index=True)
    split = pd.read_csv(MODEL_FOLDER / "splits.csv", encoding="utf-8")
    songs = songs.merge(split, on="id", validate="one_to_one")
    excluded = read_excluded_ids()
    training = songs[(songs["split"] == "train") & ~songs["id"].isin(excluded)].copy()
    validation = songs[songs["split"] == "validation"].copy()
    # An artist or a copy of a song must never be on both sides
    if not set(training["group"]).isdisjoint(validation["group"]):
        raise ValueError("A group appears in both training and validation.")
    return training, validation


def remove_annotations(text):
    """drop square-bracket annotations and obvious production credit lines."""
    text = re.sub(r"\[[^\]\n]*\]", " ", text)
    return re.sub(r"(?im)^\s*(?:produced by|written by|lyrics from snippet)\b.*$", " ", text)


# --- Step 2: the two kinds of features, fitted on training songs only ---

def word_features(train_texts, valid_texts):
    """word and two-word tf-idf; the vocabulary and idf come from the training songs."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=180000,
                                 token_pattern=WORD_PATTERN, sublinear_tf=True, dtype=np.float32)
    return vectorizer.fit_transform(train_texts), vectorizer.transform(valid_texts)


def character_features(train_texts, valid_texts):
    """3 to 5 letter pieces inside words, counted once per training word and summed by song."""
    words = CountVectorizer(token_pattern=WORD_PATTERN, dtype=np.float32)
    train_counts = words.fit_transform(train_texts)
    valid_counts = words.transform(valid_texts)
    vocabulary = words.get_feature_names_out()
    # Words that never appear in training give no letter pieces
    pieces = CountVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                             max_features=120000, dtype=np.float32)
    word_pieces = pieces.fit_transform(vocabulary)
    tfidf = TfidfTransformer(sublinear_tf=True)
    train_features = tfidf.fit_transform(train_counts @ word_pieces)
    valid_features = tfidf.transform(valid_counts @ word_pieces)
    return train_features, valid_features


def fit_and_score(train_features, valid_features, training_tags):
    """a balanced linear model trained with sgd; returns its margins and genre order."""
    model = SGDClassifier(loss="log_loss", class_weight="balanced", alpha=SGD_ALPHA,
                          max_iter=SGD_PASSES, tol=None, random_state=SEED, n_jobs=3)
    model.fit(train_features, training_tags)
    return model.decision_function(valid_features), model.classes_.astype(str)


# --- Step 3: how many tokens each validation song has after the model's own cleaning ---

def token_lengths(validation):
    """number of roberta tokens of each cleaned validation song (more than 824 means it was cut)."""
    settings = json.loads((MODEL_FOLDER / "final_settings.json").read_text(encoding="utf-8"))
    cleaning = make_cleaning(settings["cleaning"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_FOLDER / "encoder")
    lengths = []
    for text in validation["lyrics"].fillna(""):
        tokens = tokenizer(cleaning.clean_song(text), add_special_tokens=False, verbose=False)
        lengths.append(len(tokens["input_ids"]))
    return np.array(lengths)


def main():
    parser = argparse.ArgumentParser(description="TF-IDF baselines on the saved grouped split")
    parser.add_argument("--output", default=str(OUTPUT_FILE), help="where to save the predictions")
    arguments = parser.parse_args()

    start = time.time()
    training, validation = load_songs()
    print(f"Training songs: {len(training):,}   validation songs: {len(validation):,}")
    train_texts = training["lyrics"].fillna("").map(remove_annotations)
    valid_texts = validation["lyrics"].fillna("").map(remove_annotations)

    scores = {}
    for name in ["word", "char"]:
        if name == "word":
            train_features, valid_features = word_features(train_texts, valid_texts)
        else:
            train_features, valid_features = character_features(train_texts, valid_texts)
        scores[name], classes = fit_and_score(train_features, valid_features, training["tag"])
        predicted = classes[scores[name].argmax(axis=1)]
        macro_f1 = f1_score(validation["tag"], predicted, average="macro")
        print(f"{name} TF-IDF macro F1 {macro_f1:.4f}   ({time.time() - start:.0f} s so far)")

    np.savez_compressed(arguments.output, ids=validation["id"].to_numpy(),
                        tags=validation["tag"].to_numpy(dtype=str),
                        groups=validation["group"].to_numpy(), classes=classes,
                        word_scores=scores["word"].astype(np.float32),
                        char_scores=scores["char"].astype(np.float32),
                        token_lengths=token_lengths(validation))
    print(f"Saved {arguments.output} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
