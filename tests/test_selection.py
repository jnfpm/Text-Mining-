# Lyrics - check data separation, input budgets, learning objectives and frozen choices

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from experiments.genre_scores import cross_fit, decision_scores, load_json
from experiments.hidden_labels import choose_cutoffs
from experiments.song_splits import make_split, song_groups
from models.song_input import SongReader, collapse_lines, make_pieces, reserve_chorus
from preprocessing_pipeline import PreprocessingPipeline, select_model_columns
from tools.song_structure import clean_roles, edit_words


class SelectionTests(unittest.TestCase):
    """The same artist or version of a song must not leak into another partition."""

    def test_duplicates_connect_artists(self):
        """One small lyric edit should not put a cover in another split."""
        words = [f"word{i}" for i in range(90)]
        original = " ".join(words)
        cover = original.replace("word45", "changed")
        frame = pd.DataFrame({
            "artist": ["A", "B", "B", "C", "D"],
            "lyrics": [original, cover, "unrelated song by B", "[Chorus]\n" + original,
                       "different words completely"],
        })
        groups = song_groups(frame)
        self.assertEqual(len(set(groups[:4])), 1)
        self.assertNotEqual(groups[0], groups[-1])

    def test_groups_in_only_one_partition(self):
        """Keep validation calibration folds and the holdout independent."""
        frame = pd.DataFrame({"lyrics": [f"unique{i} song number{i}" for i in range(200)],
                              "artist": [f"artist{i // 2}" for i in range(200)],
                              "tag": ["rock", "pop"] * 100})
        split = make_split(frame, 39)
        self.assertEqual(split.groupby("group").split.nunique().max(), 1)
        self.assertEqual(split.groupby("group").fold.nunique().max(), 1)
        self.assertEqual(set(split[split.screen].split), {"train"})

    def test_structure_is_train_only(self):
        """Do not learn new words or style clusters on validation lyrics."""
        cleaner = PreprocessingPipeline(section_roles=True, number_discourse=True,
                                        number_style=True, style_clusters=2)
        training = ["then one\ntwo\nthree\nfour\nbut five", "because six", "another word"]
        clone(cleaner).fit(training)
        cleaner.fit(training)
        vocab = cleaner.discourse_.vectorizer.vocabulary_.copy()
        result = cleaner.transform(["unseenword\nextra"])
        self.assertEqual(vocab, cleaner.discourse_.vectorizer.vocabulary_)
        self.assertNotIn("unseenword", vocab)
        self.assertEqual(result.number_short.iloc[0], 1)
        self.assertIn("number_distance_1", result)
        self.assertTrue(np.isfinite(select_model_columns(result).iloc[:, 1:]).all().all())

    def test_role_safety_and_edits(self):
        """Strip all bracket payloads and keep word boundaries when masking."""
        lyric = "[Verse 2: singer]\nHello\n[Produced by Name]\n[Chorus: someone]"
        self.assertEqual(clean_roles(lyric).strip(), "[verse]\nHello\n \n[chorus]")
        self.assertEqual(edit_words("ass class", "mask"), "masked class")
        self.assertEqual(collapse_lines(["Hello", "B", "hello"]), (["Hello", "B"], [2, 1]))

    def test_budget_and_fallback(self):
        """Keep the original order and both ends of a long verse."""
        passages = [list(range(10)), [10, 11], list(range(12, 20))]
        ids, eligible = reserve_chorus(["verse", "chorus", "verse"], passages, 9)
        self.assertTrue(eligible)
        self.assertEqual(ids, [0, 1, 2, 10, 11, 16, 17, 18, 19])
        ids, eligible = reserve_chorus([], [list(range(10))], 4)
        self.assertFalse(eligible)
        self.assertEqual(ids, [0, 7, 8, 9])
        pieces, lost, _ = make_pieces([list(range(12))], [], "overlap", 8, 2)
        self.assertFalse(lost)
        self.assertEqual(pieces[0][-2:], pieces[1][:2])

    def test_padding_and_truncation(self):
        """Check line and word limits as well as an empty song."""
        reader = SongReader(dict(model="han", reading="lines", pieces=2, length=3))
        frame = pd.DataFrame({"lyrics": ["one two three four\nfive", "", "a\nb\nc"]})
        inputs, coverage = reader.fit(frame).transform(frame)
        self.assertEqual(inputs["ids"].shape, (3, 2, 3))
        self.assertEqual(coverage[:, 1].tolist(), [1, 0, 1])
        self.assertEqual(inputs["ids"][1, 0, 0], 1)

    def test_decisions_and_gate(self):
        """Give every song exactly one tag and reject unreliable pseudo-labels."""
        labels = np.tile([0, 1, 2], 50)
        probabilities = np.eye(3)[labels]
        scores, rule, chosen = cross_fit(probabilities, labels, np.arange(150) % 5)
        self.assertEqual(scores["raw"], 1)
        np.testing.assert_array_equal(chosen, labels)
        np.testing.assert_array_equal(decision_scores(probabilities, rule).argmax(1), labels)
        self.assertTrue((choose_cutoffs(probabilities, labels) <= 1).all())
        self.assertTrue((choose_cutoffs(np.ones_like(probabilities) / 3, labels) > 1).all())


class NetworkTests(unittest.TestCase):
    """Exercise all PyTorch options on local data without downloading weights."""

    def test_objectives(self):
        """Each loss must be differentiable and finite."""
        import torch
        from models.song_network import GenreLoss

        targets = torch.tensor([0, 1, 2])
        for method in ["ce", "weighted", "ldam", "focal", "rdrop", "two_pass"]:
            shape = (3, 3)
            if method in ("rdrop", "two_pass"):
                shape = (2, 3, 3)
            scores = torch.randn(shape, requires_grad=True)
            loss = GenreLoss(method, torch.tensor([2, 5, 10]))(scores, targets)
            loss.backward()
            self.assertTrue(torch.isfinite(scores.grad).all())

    def test_han_ignores_padding(self):
        """Nonexistent lyric lines have no attention mass."""
        import torch
        from models.song_network import HierarchicalAttention

        network = HierarchicalAttention(8, 0)
        songs = torch.tensor([[[2, 3], [0, 0]], [[4, 5], [6, 0]]])
        outputs = network(songs, None)
        self.assertEqual(outputs.shape, (2, 100))
        self.assertEqual(network.lines.weights[0, 1], 0)
        self.assertTrue(torch.allclose(network.lines.weights.sum(1), torch.ones(2)))

    def test_checkpoint_roundtrip(self):
        """Run a short skorch fit and reload the exact validation predictions."""
        from experiments.train_songs import fit_trial, SavedModel

        songs = pd.DataFrame({"id": range(15), "group": range(15),
                              "lyrics": ["one two three"] * 15,
                              "tag": ["country", "pop", "rb"] * 5, "fold": np.arange(15) % 5})
        settings = dict(model="textcnn", seed=39, length=8, pieces=1, filters=8,
                        reading="head", dropout=0.1, batch=4, epochs=2, lr=0.001,
                        cleaning={"number_style": True}, objective="anchor")
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            fit_trial(settings, songs, songs, folder, "cpu", float("inf"))
            restored = SavedModel(folder, "cpu")
            scores, _, _ = restored.predict(songs, float("inf"))
            with np.load(folder / "validation.npz") as saved:
                np.testing.assert_allclose(scores, saved["probabilities"], atol=1e-6)
            self.assertTrue(list((folder / "events").glob("events.*")))
            self.assertIn("chosen_epoch", load_json(folder / "validation.json"))


class SelectionProtocolTests(unittest.TestCase):
    """Check that the search budget and selection protocol survive real trial settings."""

    def test_tpe_uses_all_model_spaces(self):
        """Generate fixed and learned settings for every family without training."""
        import optuna
        from config import SELECTION_MODELS
        from experiments.selection_plan import matched_trial, suggest_settings

        for name in SELECTION_MODELS:
            study = optuna.create_study(
                direction="maximize", sampler=optuna.samplers.TPESampler(seed=39,
                                                                        n_startup_trials=2))
            for number in range(7):
                fixed = matched_trial(name, number)
                if fixed:
                    study.enqueue_trial(fixed)
                trial = study.ask()
                settings = suggest_settings(trial, name)
                clone(PreprocessingPipeline(**settings["cleaning"]))
                if name != "tfidf":
                    self.assertGreater(settings["batch"], 0)
                    self.assertGreater(settings["pieces"], 0)
                study.tell(trial, number / 10)

    def test_missing_checkpoint_is_skipped(self):
        """A timed-out model cannot displace a completed trial."""
        from experiments.selection_search import strongest_trials

        trials = [
            {"score": None, "model": "roberta", "stage": "screen"},
            {"score": 0.53, "model": "tfidf", "stage": "screen"},
            {"score": 0.55, "model": "tfidf", "stage": "screen"},
            {"score": 0.60, "model": "han", "stage": "full"},
        ]
        self.assertEqual(strongest_trials(trials, "screen"), [trials[2]])

    def test_paired_comparisons(self):
        """Count rescued labels and losses on paired groups."""
        from experiments.genre_scores import compare_to_roberta

        frame = pd.DataFrame({"group": [1, 1, 2, 2], "tag": ["pop", "rb", "pop", "rb"]})
        predictions = {"roberta": np.array(["pop"] * 4), "han": frame.tag.to_numpy()}
        report = compare_to_roberta(frame, predictions, np.array(["pop", "rb"]))
        self.assertEqual(report["han"]["rb"]["rescued"], 2)
        self.assertGreater(report["han"]["paired_f1_interval"][0], 0)

    def test_frozen_submission_uses_template_order(self):
        """Confirm that the frozen rule is applied by song ID."""
        from experiments.evaluate_selection import score_candidate

        labels = np.array(["pop", "rock"])
        test = pd.DataFrame({"id": [5, 6]})
        template = pd.DataFrame({"id": [6, 5], "tag": ["", ""]})
        holdout = pd.DataFrame({"id": [1, 2], "lyrics": ["one", "two"], "tag": labels})
        scores = np.eye(2)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            score_candidate(output, "example", {"rule": {"method": "raw"}}, holdout,
                            test, template, labels, (scores, scores, None))
            saved = pd.read_csv(output / "example.csv", encoding="utf-8")
            self.assertEqual(saved.id.tolist(), [6, 5])
            self.assertEqual(saved.tag.tolist(), ["rock", "pop"])
