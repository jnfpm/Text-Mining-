"""CPU regression checks. No checkpoint downloads or model training."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import optuna
import pandas as pd
from classification import search
from classification.config import GENRES, MODEL_FOLDER
from classification.datasets import align_scores, saved_split, verify_files, build_submission
from classification.preprocessing import handle_annotations, make_cleaning
from classification.training import load_json, save_model
from classification.evaluation import evaluate, intervals


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({"id": range(6), "tag": GENRES, "group": range(6)})
        self.scores = np.eye(6)

    def test_alignment(self):
        reversed_rows = self.rows.iloc[::-1]
        scores = align_scores(reversed_rows, self.rows, self.scores, GENRES)
        np.testing.assert_array_equal(scores, self.scores[::-1])
        result = build_submission(self.rows.id, GENRES, reversed_rows)
        self.assertEqual(list(result.tag), GENRES[::-1])

    def test_incompatible_inputs(self):
        for frame in [self.rows.iloc[1:], self.rows.assign(id=0),
                      self.rows.assign(tag="pop"), self.rows.assign(id=self.rows.id+1)]:
            with self.assertRaises(ValueError):
                align_scores(frame, self.rows, self.scores, GENRES)
        with self.assertRaises(ValueError):
            align_scores(self.rows, self.rows, self.scores[:, :-1], GENRES)
        with self.assertRaises(ValueError):
            verify_files(MODEL_FOLDER, {"final_settings.json": "wrong hash"})
        with self.assertRaises(ValueError):
            save_model({}, MODEL_FOLDER)

    def test_windows_csv(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            hashes = {"clean_val.csv": hashlib.sha256(b"id,tag\n1,pop\n").hexdigest()}
            path = folder / "clean_val.csv"
            path.write_bytes(b"id,tag\r\n1,pop\r\n")
            verify_files(folder, hashes)
            path.write_bytes(b"id,tag\r\n1,rock\r\n")
            with self.assertRaises(ValueError):
                verify_files(folder, hashes)

    def test_split_integrity(self):
        saved = self.rows[["id", "group"]].copy()
        saved["split"] = ["validation", "train"] * 3
        with self.assertRaises(ValueError):
            saved_split(self.rows.iloc[:-1], saved)
        with self.assertRaises(ValueError):
            saved_split(self.rows, saved.assign(group=0))

    def test_annotations(self):
        text = "[Verse 2: Ada]\n[Produced by Ada]\n[?]\n[sing\nagain]\n[oh yeah]"
        for mode, header in [("drop", ""), ("generic_role", "[verse]"),
                             ("anonymized_header", "[verse 2]")]:
            actual = handle_annotations(text, mode)
            self.assertEqual(actual, (header + "\nsing\nagain\noh yeah").strip())
        with self.assertRaises(ValueError):
            make_cleaning(dict(annotation="drop", section_roles=True))
        with self.assertRaises(ValueError):
            handle_annotations("abc", "unsupported")

    def test_future_space(self):
        params = dict(lr=1e-5, dropout=0.1, reading="overlap", annotation="drop")
        config = search.suggest_settings(optuna.trial.FixedTrial(params), self.settings())
        self.assertEqual(config["cleaning"], {"annotation": "drop"})
        self.assertEqual(config["optimizer"], "adamw")
        self.assertEqual(config["epochs"], 3)
        self.assertEqual(config["pieces"], 4)

    def settings(self):
        return load_json(MODEL_FOLDER / "final_settings.json")

    def test_tiny_sample(self):
        summary, predicted = evaluate(self.rows, self.scores)
        self.assertIsNone(summary["attempted_macro_f1"])
        self.assertEqual(summary["validation"]["f1_macro"], 1)
        np.testing.assert_array_equal(predicted, range(6))
        np.testing.assert_array_equal(intervals(self.rows, predicted, 20),
                                      intervals(self.rows, predicted, 20))

    def test_timeout_is_not_complete(self):
        fake = {"complete": False, "history": [{"epoch": 1, "validation_f1_macro": .1}]}
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(search, "experiment_folder", return_value=Path(folder)), \
                 patch.object(search, "train_candidate", return_value=fake):
                with self.assertRaisesRegex(RuntimeError, "No complete trials"):
                    search.run_search(self.settings(), self.rows, self.rows, "cpu", 1, trials=1)
                storage = "sqlite:///" + (Path(folder) / "study.db").as_posix()
                trial = optuna.load_study(study_name=None, storage=storage).trials[0]
                self.assertEqual(trial.state, optuna.trial.TrialState.PRUNED)
                self.assertTrue(trial.user_attrs["timeout"])
                self.assertEqual(trial.user_attrs["completed_epochs"], 1)
                self.assertEqual(trial.user_attrs["planned_epochs"], 3)
                # Release SQLite handles before removing the temporary folder on Windows.
                import gc
                gc.collect()



class ContributionTests(unittest.TestCase):
    def test_model_against_itself_gains_nothing(self):
        """the paired interval of a model compared with itself is exactly zero."""
        from classification.contributions import paired_difference
        labels = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5])
        predicted = np.array([0, 1, 2, 3, 4, 0, 0, 2, 2, 3, 5, 5])
        groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        result = paired_difference(labels, predicted, predicted, groups)
        self.assertEqual(result, {"difference": 0.0, "low": 0.0, "high": 0.0})

    def test_better_model_has_positive_difference(self):
        """a model that is always right beats one that is sometimes wrong."""
        from classification.contributions import paired_difference
        labels = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5])
        wrong = np.array([0, 1, 2, 3, 4, 0, 0, 2, 2, 3, 5, 5])
        groups = np.arange(12)
        result = paired_difference(labels, labels, wrong, groups)
        self.assertGreater(result["difference"], 0)
        self.assertGreaterEqual(result["low"], 0)


if __name__ == "__main__":
    unittest.main()
