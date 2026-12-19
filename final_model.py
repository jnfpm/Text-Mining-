import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted

from tools.lyric_cleaning import clean_brackets, clean_unbracketed_headers
from tools.text_quality import normalize_lyrics

SEED = 42
GENRES = ["country", "misc", "pop", "rap", "rb", "rock"]


def clean_song(text):
    text = clean_brackets(
        text,
        remove_section_headers=False,
        remove_performer_names=True,
        remove_production_credits=True,
        remove_unknown_markers=False,
        remove_bracket_symbols=False,
        remove_sung_brackets=False,
    )
    return clean_unbracketed_headers(
        text, remove_section_headers=False, remove_production_credits=True
    )


def make_text_model():
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        lowercase=False,
        sublinear_tf=True,
        min_df=5,
        max_df=0.9,
        max_features=1_500_000,
        dtype=np.float32,
    )
    svm = LinearSVC(C=0.1, class_weight="balanced", random_state=SEED)
    return Pipeline([("tfidf", vectorizer), ("svm", svm)])


def song_layout(text):
    body = re.sub(r"\[[^\]\n]*\]", " ", text)
    lines = []
    for line in body.splitlines():
        if line.strip():
            lines.append(line.strip())
    words = body.lower().split()
    number_of_lines = max(1, len(lines))
    number_of_words = max(1, len(words))

    total_length = 0
    punctuated_ends = 0
    for line in lines:
        total_length = total_length + len(line)
        if line[-1] in ".,!?;:":
            punctuated_ends = punctuated_ends + 1

    non_ascii = 0
    for character in body:
        if ord(character) > 127:
            non_ascii = non_ascii + 1

    return {
        "punctuated end": punctuated_ends / number_of_lines,
        "non-ASCII share": non_ascii / max(1, len(body)),
        "blank breaks": text.count("\n\n"),
        "characters per line": total_length / number_of_lines,
        "verse markers": text.lower().count("[verse"),
        "words": len(words),
        "repeated line share": (len(lines) - len(set(lines))) / number_of_lines,
        "distinct word share": len(set(words)) / number_of_words,
    }


def genre_weights(labels, scores):
    guesses = np.array(GENRES)[scores.argmax(axis=1)]
    genre_f1 = f1_score(labels, guesses, labels=GENRES, average=None)
    weight_per_genre = {}
    for genre, score in zip(GENRES, genre_f1):
        weight_per_genre[genre] = 1 / max(score, 0.1)
    return labels.map(weight_per_genre).to_numpy()


def normalize_songs(texts):
    if isinstance(texts, pd.DataFrame):
        raise TypeError("Pass only the lyrics column to the classifier.")
    normalized = []
    for text in texts:
        if pd.isna(text):
            text = ""
        normalized.append(normalize_lyrics(text))
    return normalized


def clean_songs(texts):
    cleaned = []
    for text in texts:
        cleaned.append(clean_song(text))
    return cleaned


def layout_table(texts):
    rows = []
    for text in texts:
        rows.append(song_layout(text))
    return pd.DataFrame(rows)


def make_inputs(scores, layout):
    inputs = pd.DataFrame(scores, columns=[f"svm {genre}" for genre in GENRES])
    for column in layout.columns:
        inputs[column] = layout[column].to_numpy()
    return inputs


def make_folds(texts, labels):
    folds = StratifiedKFold(3, shuffle=True, random_state=SEED)
    splits = []
    for inside, outside in folds.split(texts, labels):
        held_out = set(texts[outside])
        kept = []
        for index in inside:
            if texts[index] not in held_out:
                kept.append(index)
        splits.append((np.array(kept, dtype=int), outside))
    return splits


class GenreStack(ClassifierMixin, BaseEstimator):
    def __init__(self, tree_settings, layout_columns, weighting="inverse_f1"):
        self.tree_settings = tree_settings
        self.layout_columns = layout_columns
        self.weighting = weighting

    def fit(self, texts, labels):
        texts = np.asarray(texts, dtype=object)
        labels = pd.Series(labels).reset_index(drop=True)
        self.text_model_ = make_text_model()
        print(f"Generating three-fold training scores for {len(texts):,} songs.", flush=True)
        self.train_scores_ = cross_val_predict(
            self.text_model_, texts, labels, cv=make_folds(texts, labels),
            method="decision_function", n_jobs=1,
        )
        print("Fitting the text pipeline on all training songs.", flush=True)
        self.text_model_.fit(texts, labels)
        self.classes_ = self.text_model_.classes_
        assert list(self.classes_) == GENRES
        layout = layout_table(texts)[self.layout_columns]
        self.train_inputs_ = make_inputs(self.train_scores_, layout)
        self.train_weights_ = None
        if self.weighting == "inverse_f1":
            self.train_weights_ = genre_weights(labels, self.train_scores_)
        elif self.weighting != "uniform":
            raise ValueError("Tree weighting must be uniform or inverse_f1.")
        self.trees_ = HistGradientBoostingClassifier(**self.tree_settings)
        self.trees_.fit(self.train_inputs_, labels, sample_weight=self.train_weights_)
        print(f"Tree fit completed after {self.trees_.n_iter_} boosting rounds.", flush=True)
        return self

    def predict(self, texts):
        check_is_fitted(self, "trees_")
        scores = self.text_model_.decision_function(texts)
        layout = layout_table(texts)[self.layout_columns]
        inputs = make_inputs(scores, layout)
        return self.trees_.predict(inputs)

    def predict_proba(self, texts):
        check_is_fitted(self, "trees_")
        scores = self.text_model_.decision_function(texts)
        layout = layout_table(texts)[self.layout_columns]
        inputs = make_inputs(scores, layout)
        return self.trees_.predict_proba(inputs)


def make_classifier(settings):
    classifier = GenreStack(
        tree_settings=settings["settings"],
        layout_columns=settings["columns"],
        weighting=settings["weighting"],
    )
    return make_pipeline(
        FunctionTransformer(normalize_songs),
        FunctionTransformer(clean_songs),
        classifier,
    )
