"""Text and layout features. There are no imports from the other search jobs."""

import json
import re
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from tools.lyric_cleaning import deduplicate_lines
from .stack_de_svmss import DEDUPLICATE, VIEWS, STRIP_HEADERS, NB, model_for


def layout_features(text):
    """Same 16 measurements, in the same order as the reference character stack."""
    body = re.sub(r"\[[^\]\n]*\]", " ", text)
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    words = body.lower().split()
    n = max(1, len(lines))
    return [
        len(words), sum(map(len, lines)) / n, len(set(words)) / max(1, len(words)),
        (len(lines) - len(set(lines))) / n, text.count("\n\n"),
        sum(line[0].isupper() for line in lines) / n,
        sum(line[-1] in ".,!?;:" for line in lines) / n,
        text.count("["), text.lower().count("[verse"), text.lower().count("[hook"),
        text.lower().count("[chorus"), len(re.findall(r"[^\x00-\x7f]", body)) / max(1, len(body)),
        body.count("?") / n, body.count("!") / n, body.count(".") / n, body.count(",") / n,
    ]


def clean_texts(texts, view):
    if view in DEDUPLICATE:
        texts = [deduplicate_lines(text) for text in texts]
    if view in STRIP_HEADERS:
        return [re.sub(r"\[[^\]\n]*\]", " ", text) for text in texts]
    return texts


def count_terms(texts, view, vocabulary=None):
    """Store counts only. No global maximum frequency, feature cap or IDF."""
    texts = clean_texts(texts, view)
    settings = VIEWS[view].copy()
    for key in ("max_df", "max_features", "sublinear_tf"):
        settings.pop(key, None)
    # An absolute minimum is safe here. A subset cannot contain more documents.
    if not isinstance(settings["min_df"], int):
        raise ValueError("Use an integer min_df for cached counts")
    counter = CountVectorizer(dtype=np.float32, **settings)
    counts = counter.fit_transform(texts)
    if vocabulary is not None:
        with vocabulary.open("w", encoding="utf8") as file:
            json.dump(counter.get_feature_names_out().tolist(), file, ensure_ascii=False)
    return counts


class FoldTfidf(TransformerMixin, BaseEstimator):
    """Learn the vocabulary thresholds and IDF on a training slice of raw counts."""

    def __init__(self, settings, min_df=None):
        self.settings = settings
        self.min_df = min_df

    def fit(self, X, y=None):
        start = perf_counter()
        df = np.bincount(X.indices, minlength=X.shape[1])
        columns = np.flatnonzero((df >= (self.min_df or self.settings["min_df"])) &
                                 (df <= self.settings["max_df"] * X.shape[0]))
        limit = self.settings.get("max_features")
        if limit and len(columns) > limit:
            frequency = np.asarray(X.sum(axis=0)).ravel()
            top = (-frequency[columns]).argsort()[:limit]
            columns = np.sort(columns[top])
        self.columns_ = columns
        self.tfidf_ = TfidfTransformer(sublinear_tf=self.settings.get("sublinear_tf", False))
        self.tfidf_.fit(X[:, columns])
        self.fit_seconds_ = perf_counter() - start
        return self

    def transform(self, X):
        start = perf_counter()
        result = self.tfidf_.transform(X[:, self.columns_], copy=False)
        self.transform_seconds_ = perf_counter() - start
        return result


def text_pipeline(view, model):
    # Raw counts are shared. Both learned steps are fitted on the training rows.
    return Pipeline([("vect", FoldTfidf(VIEWS[view])), ("clf", model)])


def fold_tfidf(counts, train, test, settings):
    vectorizer = FoldTfidf(settings)
    x = vectorizer.fit_transform(counts[train])
    return x, vectorizer.transform(counts[test])


class Features:
    """Save large matrices separately from predictions so only changed steps rerun."""

    def __init__(self, texts, labels, cache):
        self.texts = texts
        self.labels = labels
        self.cache = cache / sha256(Path(__file__).read_bytes()).hexdigest()[:12]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.times = []
        self.benchmarks = []
        self.layout = self.cached("layout", (), lambda: np.array(
            [layout_features(t) for t in texts]))

    def cached(self, stage, key, build):
        path = self.cache / (stage + "-" + joblib.hash(key) + ".joblib")
        start = perf_counter()
        hit = path.exists()
        if not hit:
            print("  Building", stage, path.stem[-8:], flush=True)
            temp = path.with_suffix(".tmp")
            joblib.dump(build(), temp)
            temp.replace(path)
        result = joblib.load(path, mmap_mode="r")
        self.times.append(dict(stage=stage, cached=hit, seconds=perf_counter() - start))
        return result

    def config(self, view):
        cleaning_hash = None
        if view in DEDUPLICATE:
            cleaning_hash = sha256(Path(deduplicate_lines.__code__.co_filename).read_bytes()).hexdigest()
        return VIEWS[view], view in STRIP_HEADERS, view in DEDUPLICATE, cleaning_hash

    def vocabulary(self, view):
        return self.cache / ("terms-" + joblib.hash(self.config(view)) + ".json")

    def counts(self, view):
        def build():
            start = perf_counter()
            counts = count_terms(self.texts, view, self.vocabulary(view))
            return counts, perf_counter() - start
        counts, self.count_seconds = self.cached("counts", self.config(view), build)
        return counts

    def scores(self, name, train, test, persist_matrix, include_train=False):
        view = "D" if name in NB else name
        key = (self.config(view), train, test)
        model = model_for(name)

        def matrices():
            counts = self.counts(view)
            return fold_tfidf(counts, train, test, VIEWS[view])

        def fit_predict():
            if persist_matrix:  # Older exploratory modes cache the actual fold matrices.
                x, z = self.cached("tfidf", key, matrices)
                pipeline = model
            else:
                counts = self.counts(view)
                x, z = counts[train], counts[test]
                del counts
                pipeline = text_pipeline(view, model)

            start = perf_counter()
            pipeline.fit(x, self.labels[train])
            fit_time = perf_counter() - start
            benchmark = {}
            if not persist_matrix:
                vectorizer = pipeline["vect"]
                vector_time = vectorizer.fit_seconds_ + vectorizer.transform_seconds_
                fit_time -= vector_time
                benchmark = dict(view=view, train_rows=len(train), validation_rows=len(test),
                                 features=int(model.n_features_in_), count_s=self.count_seconds,
                                 tfidf_train_s=vector_time, fit_s=fit_time)

            predict = pipeline.predict_log_proba if name in NB else pipeline.decision_function
            start = perf_counter()
            validation = predict(z).astype(np.float32)
            prediction_time = perf_counter() - start
            del z
            if benchmark:
                prediction_time -= vectorizer.transform_seconds_
                benchmark.update(tfidf_valid_s=vectorizer.transform_seconds_, predict_s=prediction_time)
                if hasattr(model, "coef_"):
                    benchmark["coefficient_density"] = float(np.count_nonzero(model.coef_) / model.coef_.size)
                # Retain training predictions for learning curves only on outer fits.
                if include_train:
                    x = vectorizer.transform(x)
                    benchmark["matrix_density"] = x.nnz / (x.shape[0] * x.shape[1])
                    if hasattr(model, "coef_"):
                        means = np.asarray(x.mean(axis=0)).ravel()
                        effects = [vectorizer.columns_[(weights * means).argsort()[-5:][::-1]].tolist()
                                   for weights in model.coef_]
                        benchmark["terms"] = effects
            fitted = None
            if include_train:
                direct = model.predict_log_proba if name in NB else model.decision_function
                fitted = direct(x).astype(np.float32)
            return validation, fitted, fit_time, prediction_time, benchmark

        valid, fitted, fit_time, prediction_time, benchmark = self.cached(
            "scores", (key, model, include_train, persist_matrix), fit_predict)
        if benchmark and include_train:
            self.benchmarks.append(benchmark)
        self.times.append(dict(stage="fit", seconds=fit_time))
        self.times.append(dict(stage="predict", seconds=prediction_time))
        return (valid, fitted) if include_train else valid
