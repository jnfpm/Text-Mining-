import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from ..evaluation import folds
from ..nb_trials import ROOT
from ..stack_de_svmss import GENRES
from .check_m08 import crossfit_tree
from .submissions import fit_part, models, write_submission


class TestSubmissions(unittest.TestCase):
    def test_strategies_and_score_order(self):
        rng = np.random.default_rng(42)
        y = np.arange(240) % 6
        x = csr_matrix(rng.integers(0, 2, size=(240, 40)).astype(np.float32))
        with tempfile.TemporaryDirectory() as temp, threadpool_limits(1):
            folder = Path(temp)
            for view in ["R", "B"]:
                fit_part(x, y, view, np.arange(200), np.arange(200, 240), folder, view)
                for name in models(view):
                    with np.load(folder / f"{view}_{name}.npz") as result:
                        self.assertEqual(result["scores"].shape, (40, 6))
                        np.testing.assert_array_equal(result["valid"], np.arange(200, 240))

    def test_submission_in_template_order(self):
        template = pd.read_csv(ROOT / "data/sample_submission.csv")
        ids = template.id.iloc[::-1].reset_index(drop=True)
        labels = np.arange(len(ids)) % len(GENRES)
        p = np.eye(len(GENRES))[labels]
        with tempfile.TemporaryDirectory() as temp:
            write_submission(Path(temp), "check", ids, p)
            result = pd.read_csv(Path(temp) / "check.csv")
            self.assertTrue(result.id.equals(template.id))
            np.testing.assert_array_equal(result.tag, np.array(GENRES)[labels[::-1]])
            with self.assertRaises(ValueError):
                write_submission(Path(temp), "bad", ids, p * 2)

    def test_tree_validation(self):
        rows = np.arange(300)
        labels = rows % 6
        scores = np.eye(6)[labels]
        layout = np.zeros((300, 16))
        splits = list(folds(rows, rows.astype(str), labels, 5))
        with threadpool_limits(1):
            p = crossfit_tree(scores, layout, labels, splits)
            np.testing.assert_allclose(p.sum(1), 1)
            with self.assertRaises(ValueError):
                crossfit_tree(scores, layout, labels, [(rows, rows)])
