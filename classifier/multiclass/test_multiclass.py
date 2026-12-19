import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from .__main__ import load_scores, record, summarize
from .fit import class_scores, strategies
from .report import write_report


class TestMulticlass(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.y = np.repeat(np.arange(6), [10, 12, 14, 16, 18, 20])
        self.X = csr_matrix(rng.normal(size=(len(self.y), 30)))

    def test_decoding_matches_sklearn(self):
        with threadpool_limits(1):
            for name, model in strategies().items():
                with self.subTest(name=name):
                    model.fit(self.X[:85], self.y[:85])
                    self.assertEqual(len(model.estimators_), {"OvR": 6, "OvO": 15, "ECOC": 12}[name])
                    scores = class_scores(model, self.X[85:])
                    self.assertEqual(scores.shape, (5, 6))
                    np.testing.assert_array_equal(scores.argmax(1), model.predict(self.X[85:]))

    def test_duplicate_codes_rejected(self):
        model = strategies()["ECOC"].fit(self.X, self.y)
        model.code_book_[2] = model.code_book_[4]
        with self.assertRaises(ValueError):
            class_scores(model, self.X)

    def test_reordered_validation_rows_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            np.savez(Path(temp) / "fold1.npz", valid=[1, 2])
            with self.assertRaises(ValueError):
                load_scores(Path(temp), "fold1", np.array([2, 1]))

    def test_stage_specific_comparisons(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / "figures").mkdir()
            correct = np.eye(6)[self.y]
            wrong = np.roll(correct, 1, axis=1)
            output = {level: {"native": wrong if level == "word" else correct,
                              "OvR": correct, "OvO": wrong, "ECOC": correct}
                      for level in ("word", "stack", "vote")}
            oof = record(run, "oof", self.y, output)
            rows = [dict(row, stage=f"fold{i}") for i in range(1, 6) for row in oof]
            summary = summarize(rows, run)
            self.assertEqual(summary.loc[("word", "OvR"), "wins"], 5)
            self.assertEqual(summary.loc[("vote", "OvR"), "delta"], 0)
            self.assertEqual(summary.loc[("stack", "OvO"), "delta"], -1)
            write_report(summary, oof, run)
            self.assertTrue((run / "figures" / "folds.png").exists())
