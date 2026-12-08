# Test pipeline - checks the preprocessing and training pipeline

import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import FunctionTransformer

from classification_model import ClassificationModel, TrainingPipeline
from models import get_model
from preprocessing_pipeline import PreprocessingPipeline, select_processed_text


class CompletedPreprocessingForTests(PreprocessingPipeline):
    def clean_text(self, text):
        for enabled, operation in self.operations():
            if enabled:
                text = operation(text)
        return text


class CompletedClassificationForTests(ClassificationModel):
    def build_pipeline(self):
        return TrainingPipeline([
            ('preprocessing', clone(self.preprocessing)),
            ('text', FunctionTransformer(
                select_processed_text,
                kw_args={'column': self.preprocessing.output_column},
                validate=False,
            )),
            ('features', self.model.build_features()),
            ('classifier', self.model.build_classifier()),
        ], remove_duplicates=self.remove_duplicates)


class PreprocessingInfrastructureTests(unittest.TestCase):
    def test_transform_preserves_raw_source_identifiers_index_and_order(self):
        frame = pd.DataFrame({
            'id': [82, 17, 93],
            'lyrics': ['[Verse 1: Beyoncé]\nCAFÉ!', pd.NA, 'Мир\n漢字'],
            'artist': ['Beyoncé', 'Other', '第三'],
        }, index=pd.Index(['duplicate', 'duplicate', 'last'], name='source_row'))
        original = frame.copy(deep=True)
        preprocessing = CompletedPreprocessingForTests(
            remove_section_headers=True, output_column='prepared',
        )
        result = preprocessing.fit_transform(frame)
        pd.testing.assert_frame_equal(frame, original)
        pd.testing.assert_frame_equal(result[original.columns], original)
        self.assertEqual(result['prepared'].tolist(), ['café!', '', 'мир\n漢字'])
        result.iloc[0, result.columns.get_loc('lyrics')] = 'changed result'
        pd.testing.assert_frame_equal(frame, original)

    def test_flags_preserve_raw_mode_and_line_flattening_runs_last(self):
        raw = " [Verse 1: Beyoncé]\r\nCAFÉ\u2005LOVE \r\n"
        preprocessing = CompletedPreprocessingForTests(
            normalize_unicode=False, remove_performer_names=False,
            remove_production_credits=False, remove_unknown_markers=False,
            remove_unbracketed_headers=False, lowercase=False,
        )
        self.assertEqual(preprocessing.transform([raw])['lyrics_processed'].iloc[0], raw)
        processed = CompletedPreprocessingForTests(
            remove_section_headers=True, remove_repeated_lines=True,
            strip_punctuation=True, preserve_lines=False,
        ).transform(['Chorus\nLOVE!\nlove\nLOVE!'])
        self.assertEqual(processed['lyrics_processed'].iloc[0], 'love love')

    def test_unicode_tokens_and_custom_column_are_exposed(self):
        source = pd.Series(["I’m café мир می\u200cروم क्\u200dष"], index=['song'])
        result = CompletedPreprocessingForTests(output_column='prepared').transform_tokens(source)
        self.assertEqual(result['tokens'].iloc[0], ["i'm", 'café', 'мир', 'می\u200cروم', 'क्\u200dष'])
        pd.testing.assert_index_equal(result.index, source.index)
        self.assertEqual(result['lyrics'].iloc[0], source.iloc[0])

    def test_input_errors_and_source_column_collision_are_clear(self):
        with self.assertRaises(ValueError):
            CompletedPreprocessingForTests().transform(pd.DataFrame({'title': ['song']}))
        with self.assertRaises(ValueError):
            CompletedPreprocessingForTests(output_column='lyrics').transform(['song'])
        with self.assertRaises(TypeError):
            CompletedPreprocessingForTests().transform(['song', 12])

    def test_estimator_cloning_keeps_flags_and_nested_grid_names(self):
        preprocessing = CompletedPreprocessingForTests(
            remove_repeated_lines=True, output_column='prepared',
        )
        copied = clone(preprocessing)
        self.assertIsNot(copied, preprocessing)
        self.assertEqual(copied.get_params(), preprocessing.get_params())
        experiment = CompletedClassificationForTests(
            get_model('multinomial_nb', min_df=1), preprocessing,
            remove_duplicates=True,
        )
        pipeline = clone(experiment.build_pipeline())
        self.assertTrue(pipeline.remove_duplicates)
        for name in ('preprocessing__remove_repeated_lines', 'features__ngram_range',
                     'classifier__alpha', 'remove_duplicates'):
            self.assertIn(name, pipeline.get_params())
        pipeline.set_params(preprocessing__lowercase=False, classifier__alpha=0.25)
        self.assertFalse(pipeline.named_steps['preprocessing'].lowercase)
        self.assertEqual(pipeline.named_steps['classifier'].alpha, 0.25)


class TrainingInfrastructureTests(unittest.TestCase):
    def test_fit_filters_same_label_duplicates_and_never_filters_predictions(self):
        features = pd.DataFrame({
            'id': range(8),
            'lyrics': ['same lyric', 'same lyric', 'same lyric', 'guitar rock',
                       'beats rap', None, '', 'same lyric'],
        }, index=[80, 10, 50, 90, 20, 30, 70, 40])
        targets = pd.Series(['rock', 'rock', 'rap', 'rock', 'rap', 'rock', 'rap', 'rock'],
                            index=range(200, 208))
        original, original_targets = features.copy(deep=True), targets.copy(deep=True)
        classifier = DummyClassifier(strategy='most_frequent')
        with mock.patch.object(classifier, 'fit', wraps=classifier.fit) as fit:
            pipeline = TrainingPipeline([
                ('preprocessing', CompletedPreprocessingForTests(output_column='prepared')),
                ('text', FunctionTransformer(select_processed_text, kw_args={'column': 'prepared'})),
                ('features', CountVectorizer()),
                ('classifier', classifier),
            ], remove_duplicates=True)
            pipeline.fit(features, targets)
            fitted_targets = np.asarray(fit.call_args.args[1])
        self.assertEqual(pipeline.training_rows_, 6)
        self.assertEqual(fitted_targets.tolist(), ['rock', 'rap', 'rock', 'rap', 'rock', 'rap'])
        self.assertEqual(len(pipeline.predict(features)), len(features))
        pd.testing.assert_frame_equal(features, original)
        pd.testing.assert_series_equal(targets, original_targets)


class StudentExerciseAcceptanceTests(unittest.TestCase):
    def test_exercise_one_when_implemented(self):
        preprocessing = PreprocessingPipeline(remove_section_headers=True, preserve_lines=False)
        try:
            result = preprocessing.transform(['[Verse 1: Beyoncé]\nCAFÉ!\nМир'])
        except NotImplementedError as error:
            self.skipTest(str(error))
        self.assertEqual(result['lyrics_processed'].iloc[0], 'café! мир')

    def test_exercise_two_when_implemented(self):
        experiment = ClassificationModel(
            get_model('multinomial_nb', min_df=1), CompletedPreprocessingForTests(),
            remove_duplicates=True,
        )
        try:
            pipeline = experiment.build_pipeline()
        except NotImplementedError as error:
            self.skipTest(str(error))
        self.assertIsInstance(pipeline, TrainingPipeline)
        self.assertEqual(list(pipeline.named_steps), ['preprocessing', 'features', 'classifier'])
        self.assertTrue(pipeline.remove_duplicates)
        frame = pd.DataFrame({'lyrics': ['guitar melody', 'guitar live', 'rap beats', 'rap rhythm']})
        pipeline.fit(frame, ['rock', 'rock', 'rap', 'rap'])
        self.assertEqual(len(pipeline.predict(frame)), len(frame))


if __name__ == '__main__':
    unittest.main()
