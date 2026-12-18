"""Small reproducibility checks. No project data or model files required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score, f1_score
from .classifier import submission_table
from .comparison import version
from .diagnostics import training_subset
from .evaluation import metrics
from .preprocessing import clean_texts
from .evaluation import folds, paired_interval, split
from .preprocessing import Features, count_terms, fold_tfidf, layout_features
from .stack_de_svmss import VIEWS, calibrate, vote


class ClassifierTests(unittest.TestCase):
    def test_class_reports(self):
        actual = np.tile(np.arange(6), 10)
        pred = actual.copy()
        pred[pred == 4] = 2
        data = metrics(actual, np.eye(6)[pred], pred)
        self.assertAlmostEqual(data["macro_f1"], f1_score(actual, pred, average="macro"))
        self.assertAlmostEqual(data["accuracy"], accuracy_score(actual, pred))
        self.assertEqual(data["rb_precision"], 0)
        self.assertEqual(data["rb_support"], 10)
        self.assertEqual(data["one_vs_rest"][4], [[50, 0], [10, 0]])
        self.assertEqual(np.sum(data["confusion"]), len(actual))
        np.testing.assert_allclose(np.sum(data["normalized"], axis=1), 1)

    def test_saved_recipes(self):
        lines = ["[Verse]\nSay hi\nsay HI\n"]
        self.assertEqual(clean_texts(lines, "R"), ["[Verse]\nSay hi\n"])
        self.assertEqual(clean_texts(lines, "A"), lines)
        self.assertEqual(version("M04")["inputs"]["A"]["tfidf"],
                         version("M08")["inputs"]["R"]["tfidf"])
        self.assertEqual(version("M06")["members"], ["M04", "M07"])
        self.assertTrue(version("M07")["inputs"]["B"]["remove_headers"])

    def test_identical_outer_folds(self):
        y = np.tile(np.arange(6), 100)
        texts = np.array([str(i // 2) for i in range(len(y))])
        dev, hold, _, _ = split(texts, y)
        partitions = list(folds(dev, texts, y, 5))
        np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in partitions])),
                                      np.sort(dev))
        for train, valid in partitions:
            for fraction in [0.1, 0.25, 0.5, 0.75, 1]:
                a = training_subset(train, y, fraction)
                self.assertTrue(set(a) <= set(train))
                self.assertFalse(set(texts[a]) & set(texts[valid]))
                self.assertFalse(set(a) & set(hold))
                self.assertEqual(len(set(y[a])), 6)

    def test_submission_alignment(self):
        ids = pd.Series(np.arange(33742))
        template = pd.DataFrame({"id": ids[::-1].to_numpy(), "tag": ""})
        predictions = np.eye(6)[ids % 6]
        result = submission_table(template, ids, predictions)
        self.assertTrue(result.id.equals(template.id))
        self.assertEqual(result.tag.iloc[-1], "country")
        self.assertEqual(result.tag.iloc[0], "rap")
        with self.assertRaises(ValueError):
            submission_table(template, ids + 1, predictions)

    def test_vote_matches_sklearn(self):
        rng = np.random.default_rng(42)
        x = rng.random((60, 10))
        y = np.tile(np.arange(6), 10)
        estimators = [(str(i), MultinomialNB(alpha=a)) for i, a in enumerate([0.01, 1, 10])]
        for method in ["soft", "hard"]:
            for weights in [(1, 1, 1), (6, 3, 1), (2, 1, 1)]:
                model = VotingClassifier(estimators, voting=method, weights=weights).fit(x, y)
                p = vote([m.predict_proba(x) for m in model.estimators_], method, weights)
                np.testing.assert_array_equal(p.argmax(1), model.predict(x))
                if method == "soft":
                    np.testing.assert_allclose(p, model.predict_proba(x))

    def test_fold_vocabulary_and_idf(self):
        train = [f"love song {i % 3}" for i in range(24)]
        valid = ["alien song 1"] * 9
        for view, settings in VIEWS.items():
            counts = count_terms(train + valid, view)
            a, b = fold_tfidf(counts, np.arange(24), np.arange(24, 33), settings)
            reference = TfidfVectorizer(dtype=np.float32, **settings)
            expected = reference.fit_transform(train)
            np.testing.assert_allclose(a.toarray(), expected.toarray(), atol=1e-6)
            np.testing.assert_allclose(b.toarray(), reference.transform(valid).toarray(), atol=1e-6)

    def test_duplicates(self):
        y = np.tile(np.arange(6), 60)
        texts = np.array([str(i // 2) for i in range(len(y))])
        dev, hold, a, b = split(texts, y)
        for train, test in [(dev, hold), (a, b), *folds(dev, texts, y, 3)]:
            self.assertFalse(set(texts[train]) & set(texts[test]))
        self.assertEqual(paired_interval(y, y, y), [0, 0])

    def test_cache(self):
        y = np.tile(np.arange(6), 10)
        texts = np.array([f"word {i} song" for i in y])
        a, b = np.arange(48), np.arange(48, 60)
        with tempfile.TemporaryDirectory() as folder:
            f = Features(texts, y, Path(folder))
            expected = f.scores("A", a, b, True).copy()
            with patch("sklearn.svm.LinearSVC.fit", side_effect=AssertionError):
                np.testing.assert_array_equal(expected, f.scores("A", a, b, True))
            self.assertTrue(next(t["cached"] for t in reversed(f.times) if t["stage"] == "scores"))
            del f

    def test_probabilities(self):
        scores = np.random.default_rng(42).normal(size=(60, 6))
        p = calibrate(scores, np.tile(np.arange(6), 10), scores)
        np.testing.assert_allclose(p.sum(1), 1)
        np.testing.assert_array_equal(p.argmax(1), scores.argmax(1))
        self.assertEqual(len(layout_features("")), 16)


if __name__ == "__main__":
    unittest.main()
