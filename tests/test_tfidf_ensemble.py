# TF-IDF Ensemble Tests - quick checks with tiny examples, no training on the real songs

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from classification.config import GENRES
from classification.tfidf_ensemble import (NaiveBayesSVM, cross_fit, fit_and_save,
                                           fit_combiner, predict_scores, softmax,
                                           song_structure)


class TfidfEnsembleTests(unittest.TestCase):

    def test_song_structure(self):
        raw_text = "[Chorus: Someone]\nla la\nla la\n[Pre-Chorus]\nhook me up\nChorus"
        clean_text = "la la\nla la\nhook me up"
        numbers = song_structure(raw_text, clean_text)
        self.assertEqual(numbers[0], 7)                 # words
        self.assertEqual(numbers[1], 3)                 # lines
        self.assertAlmostEqual(numbers[4], 1 / 3)       # one of the three lines is repeated
        # The pre-chorus and the sung line "hook me up" are not choruses
        self.assertEqual(numbers[6], 2)

    def test_empty_song(self):
        self.assertEqual(song_structure("", ""), [0] * 8)

    def test_softmax(self):
        scores = softmax(np.array([[1000.0, 0.0], [0.0, 0.0]]))
        np.testing.assert_allclose(scores, [[1, 0], [0.5, 0.5]])

    def test_columns_follow_genres(self):
        # Each tiny song has its own genre, so the biggest score must be on the diagonal
        labels = np.arange(len(GENRES))
        model = LinearSVC(C=100).fit(np.eye(len(GENRES)), labels)
        scores = predict_scores(model, np.eye(len(GENRES)))
        np.testing.assert_array_equal(scores.argmax(axis=1), labels)

    def test_naive_bayes_svm(self):
        # Every genre has its own word, so the model must find the right genre
        labels = np.tile(np.arange(len(GENRES)), 20)
        features = csr_matrix(np.eye(len(GENRES))[labels])
        scores = predict_scores(NaiveBayesSVM().fit(features, labels), features)
        np.testing.assert_array_equal(scores.argmax(axis=1), labels)

    def test_training_scores_are_out_of_fold(self):
        # The labels are random and the nearest neighbour memorises its training songs.
        # It would get 100% if it were scored on songs that it learned from
        random_generator = np.random.default_rng(0)
        features = random_generator.random((300, 3))
        labels = random_generator.integers(len(GENRES), size=300)
        folds = np.arange(300) % 5
        with tempfile.TemporaryDirectory() as folder:
            fit_and_save("memory", KNeighborsClassifier(1), features, labels, folds,
                         features, features, Path(folder))
            train_scores = np.load(Path(folder) / "memory_train.npy")
        self.assertLess((train_scores.argmax(axis=1) == labels).mean(), 0.5)

    def test_combiners_prefer_the_good_model(self):
        # The first model is always right and the second one always says "country"
        labels = np.tile(np.arange(len(GENRES)), 50)
        good_model = np.eye(len(GENRES))[labels] * 0.5 + 0.5 / len(GENRES)
        bad_model = np.zeros_like(good_model)
        bad_model[:, 0] = 1
        scores = np.array([good_model, bad_model])
        weights = fit_combiner("greedy", scores, labels)
        self.assertGreater(weights[0], weights[1])

        folds = np.arange(len(labels)) // len(GENRES) % 5
        for method in ["greedy", "stacking"]:
            plain, _ = cross_fit(method, scores, labels, folds)
            np.testing.assert_array_equal(plain, labels)


if __name__ == "__main__":
    unittest.main()
