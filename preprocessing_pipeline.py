# Preprocessing pipeline - cleans the song lyrics before a model sees them
#
# Only the lyrics are used: the artist, year, title and features columns are
# never given to the models, so they have to guess the genre from the words.

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from tools.lyric_cleaning import (
    clean_brackets,
    clean_unbracketed_headers,
    deduplicate_lines,
    remove_punctuation,
    tokenize_text,
)
from tools.text_quality import normalize_lyrics
from lyric_features import (
    GenreWordShares,
    RobertaEmbedding,
    SongStatistics,
    TfidfEmbedding,
    Word2VecEmbedding,
)

# Below this many songs it is faster to clean on one core than to start processes
MIN_SONGS_FOR_PARALLEL = 2000

ENGLISH_STOPWORDS = set(stopwords.words('english'))   # "the", "and", "is", ...
STEMMER = PorterStemmer()          # "loving" -> "love", "happily" -> "happili"
LEMMATIZER = WordNetLemmatizer()   # "loving" -> "love", "was" -> "be" (real dictionary words)


def change_words(text, remove_stopwords, word_form):
    """Removes stopwords and/or stems or lemmatizes every word, keeping the lines.

    word_form: 'none', 'stem' or 'lemma'.
    """
    new_lines = []
    for line in text.split('\n'):
        new_words = []
        for word in tokenize_text(line):
            if remove_stopwords and word.lower() in ENGLISH_STOPWORDS:
                continue
            if word_form == 'stem':
                word = STEMMER.stem(word)
            elif word_form == 'lemma':
                # try the word as a noun first, then as a verb
                word = LEMMATIZER.lemmatize(LEMMATIZER.lemmatize(word, 'n'), 'v')
            new_words.append(word)
        new_lines.append(' '.join(new_words))
    return '\n'.join(new_lines)


def flatten_lines(text):
    """Joins all the lines of a song into one line of words."""
    return ' '.join(text.split())


def select_processed_text(frame, column='lyrics_processed'):
    """Returns only the cleaned lyrics column (the next pipeline step needs text)."""
    return frame[column]


class PreprocessingPipeline(TransformerMixin, BaseEstimator):
    """Cleans the lyrics column and adds the result as a new column.

    Each option switches one cleaning step on or off, so the grid search
    can try different combinations.
    """

    def __init__(self, normalize_unicode=True, repair_mixed_script=False,
                 remove_section_headers=False, remove_performer_names=True,
                 remove_production_credits=True, remove_unknown_markers=True,
                 remove_bracket_symbols=False, remove_sung_brackets=False,
                 remove_unbracketed_headers=True, remove_repeated_lines=False,
                 lowercase=True, strip_punctuation=False, preserve_lines=True,
                 remove_stopwords=False, word_form='none',
                 n_jobs=1, text_column='lyrics', output_column='lyrics_processed'):
        self.normalize_unicode = normalize_unicode
        self.repair_mixed_script = repair_mixed_script
        self.remove_section_headers = remove_section_headers
        self.remove_performer_names = remove_performer_names
        self.remove_production_credits = remove_production_credits
        self.remove_unknown_markers = remove_unknown_markers
        self.remove_bracket_symbols = remove_bracket_symbols
        self.remove_sung_brackets = remove_sung_brackets
        self.remove_unbracketed_headers = remove_unbracketed_headers
        self.remove_repeated_lines = remove_repeated_lines
        self.lowercase = lowercase
        self.strip_punctuation = strip_punctuation
        self.preserve_lines = preserve_lines
        self.remove_stopwords = remove_stopwords
        self.word_form = word_form
        self.n_jobs = n_jobs
        self.text_column = text_column
        self.output_column = output_column

    def uses_brackets(self):
        """Returns True if at least one of the [bracket] cleaning options is on."""
        bracket_options = [
            self.remove_section_headers,
            self.remove_performer_names,
            self.remove_production_credits,
            self.remove_unknown_markers,
            self.remove_bracket_symbols,
            self.remove_sung_brackets,
        ]
        return any(bracket_options)

    def clean_text(self, text):
        """Runs every cleaning step that is switched on, in order, on one song."""
        # Fix broken accents and strange unicode characters first
        if self.normalize_unicode:
            text = normalize_lyrics(text, repair_mixed_script=self.repair_mixed_script,
                                    preserve_lines=True)

        # Remove things like [Chorus], [Verse 1: Drake] or [Produced by ...]
        if self.uses_brackets():
            text = clean_brackets(
                text,
                remove_section_headers=self.remove_section_headers,
                remove_performer_names=self.remove_performer_names,
                remove_production_credits=self.remove_production_credits,
                remove_unknown_markers=self.remove_unknown_markers,
                remove_bracket_symbols=self.remove_bracket_symbols,
                remove_sung_brackets=self.remove_sung_brackets,
            )

        # The same kind of headers, but written without brackets ("Chorus:")
        if self.remove_unbracketed_headers:
            text = clean_unbracketed_headers(
                text,
                remove_section_headers=self.remove_section_headers,
                remove_production_credits=self.remove_production_credits,
            )

        if self.remove_repeated_lines:
            text = deduplicate_lines(text)
        if self.strip_punctuation:
            text = remove_punctuation(text)
        if self.lowercase:
            text = text.lower()
        if self.remove_stopwords or self.word_form != 'none':
            text = change_words(text, self.remove_stopwords, self.word_form)
        if not self.preserve_lines:
            text = flatten_lines(text)
        return text

    def clean_many(self, texts):
        """Cleans a list of songs, on all CPU cores when the list is big."""
        if self.n_jobs == 1 or len(texts) < MIN_SONGS_FOR_PARALLEL:
            cleaned = []
            for text in texts:
                cleaned.append(self.clean_text(text))
            return cleaned

        # Cleaning the training set takes about 4 minutes on one core,
        # so we split the songs between several processes
        if self.n_jobs == -1:
            number_of_workers = None   # None means "use every core"
        else:
            number_of_workers = self.n_jobs
        with ProcessPoolExecutor(max_workers=number_of_workers) as pool:
            cleaned = list(pool.map(self.clean_text, texts, chunksize=500))
        return cleaned

    def fit(self, X, y=None):
        # Nothing to learn: cleaning works the same way on every song
        return self

    def transform(self, X):
        """Returns a copy of the table with the cleaned lyrics in output_column."""
        # Accept a DataFrame, a Series or a plain list of lyrics
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        elif isinstance(X, pd.Series):
            frame = X.to_frame(name=self.text_column)
        else:
            frame = pd.DataFrame({self.text_column: list(X)})

        if self.text_column not in frame.columns:
            raise ValueError(f'Missing text column: {self.text_column}')
        if self.output_column == self.text_column:
            raise ValueError('Use a separate output column to keep the original lyrics.')

        # Songs without lyrics become empty strings
        lyrics = frame[self.text_column].fillna('').tolist()
        for text in lyrics:
            if not isinstance(text, str):
                raise TypeError('Lyrics must contain strings or missing values.')

        cleaned = self.clean_many(lyrics)
        frame[self.output_column] = pd.Series(cleaned, index=frame.index, dtype=object)
        return frame

    def transform_tokens(self, X):
        """Same as transform, plus a 'tokens' column with the list of words."""
        frame = self.transform(X)
        frame['tokens'] = frame[self.output_column].map(tokenize_text)
        return frame


class LyricsFeatures(TransformerMixin, BaseEstimator):
    """Turns the cleaned lyrics into one table of numbers for the neural network.

    embedding: 'tfidf', 'word2vec' or 'roberta' (how the words become numbers)
    add_statistics: also add the song statistics (word count, swear rate, emotions, ...)
    add_genre_words: also add the share of typical words of each genre
    All columns are scaled (mean 0, standard deviation 1) so no column dominates.
    """

    def __init__(self, embedding='tfidf', add_statistics=True, add_genre_words=True):
        self.embedding = embedding
        self.add_statistics = add_statistics
        self.add_genre_words = add_genre_words

    def make_parts(self):
        """Returns the list of feature makers that are switched on."""
        if self.embedding == 'tfidf':
            parts = [TfidfEmbedding()]
        elif self.embedding == 'word2vec':
            parts = [Word2VecEmbedding()]
        elif self.embedding == 'roberta':
            parts = [RobertaEmbedding()]
        else:
            raise ValueError("embedding must be 'tfidf', 'word2vec' or 'roberta'.")
        if self.add_statistics:
            parts.append(SongStatistics())
        if self.add_genre_words:
            parts.append(GenreWordShares())
        return parts

    def fit(self, X, y=None):
        texts = list(X)
        self.parts_ = self.make_parts()
        columns = []
        for part in self.parts_:
            columns.append(part.fit(texts, y).transform(texts))
        self.scaler_ = StandardScaler().fit(np.hstack(columns))
        return self

    def transform(self, X):
        texts = list(X)
        columns = []
        for part in self.parts_:
            columns.append(part.transform(texts))
        return self.scaler_.transform(np.hstack(columns)).astype(np.float32)
