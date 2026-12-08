# Features - word counts, TF-IDF and Word2Vec settings shared by the classical models

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted

from tools.lyric_cleaning import tokenize_text

# Words with inner apostrophes ("don't", "i'm") stay one token.
TOKEN_PATTERN = r"(?u)\b\w+(?:'\w+)*\b"


class TextModel:
    """Shared count / TF-IDF settings of the classical models."""

    def __init__(self, representation='tfidf', ngram_range=(1, 2), min_df=2,
                 max_df=1.0, max_features=20_000, stop_words=None, sublinear_tf=True):
        self.representation = representation
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.max_features = max_features
        self.stop_words = stop_words
        self.sublinear_tf = sublinear_tf

    def build_features(self):
        """Returns the vectorizer that turns each song into a row of word scores."""
        # lowercase=False: the preprocessing step already decides about lower case
        if self.representation == 'tfidf':
            # TF-IDF: words that appear in every song (like "the") get a low score
            return WordAndCharTfidf(ngram_range=self.ngram_range, min_df=self.min_df,
                                    max_df=self.max_df, max_features=self.max_features,
                                    stop_words=self.stop_words, sublinear_tf=self.sublinear_tf)
        if self.representation == 'count':
            # Plain word counts (what Multinomial Naive Bayes expects)
            return CountVectorizer(ngram_range=self.ngram_range, min_df=self.min_df,
                                   max_df=self.max_df, max_features=self.max_features,
                                   stop_words=self.stop_words, lowercase=False,
                                   token_pattern=TOKEN_PATTERN)
        raise ValueError("representation must be 'tfidf' or 'count' (word2vec only for tfidf model).")


class WordAndCharTfidf(TransformerMixin, BaseEstimator):
    """TF-IDF on words, plus (if char_ngrams is True) TF-IDF on pieces of 3 to 5 letters.

    Letter pieces link spellings of the same word: "nothin'", "nothing" and "nuthin"
    share most of their pieces, so slang still counts even when it is written differently.
    """

    def __init__(self, ngram_range=(1, 2), min_df=2, max_df=1.0, max_features=20_000,
                 stop_words=None, sublinear_tf=True, char_ngrams=False,
                 char_max_features=100_000):
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.max_features = max_features
        self.stop_words = stop_words
        self.sublinear_tf = sublinear_tf
        self.char_ngrams = char_ngrams
        self.char_max_features = char_max_features

    def fit(self, X, y=None):
        # lowercase=False: the preprocessing step already decides about lower case
        self.words_ = TfidfVectorizer(ngram_range=self.ngram_range, min_df=self.min_df,
                                      max_df=self.max_df, max_features=self.max_features,
                                      stop_words=self.stop_words, lowercase=False,
                                      token_pattern=TOKEN_PATTERN,
                                      sublinear_tf=self.sublinear_tf, dtype=np.float32)
        self.words_.fit(X)
        self.vocabulary_ = self.words_.vocabulary_
        self.letters_ = None
        if self.char_ngrams:
            # char_wb: letter pieces are taken inside words only, not across spaces
            self.letters_ = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=5,
                                            max_features=self.char_max_features,
                                            lowercase=False, sublinear_tf=self.sublinear_tf,
                                            dtype=np.float32)
            self.letters_.fit(X)
        return self

    def transform(self, X):
        from scipy.sparse import hstack

        word_scores = self.words_.transform(X)
        if self.letters_ is None:
            return word_scores
        return hstack([word_scores, self.letters_.transform(X)]).tocsr()


def tokenize_corpus(texts):
    """Splits every song into a list of words."""
    return [tokenize_text(text) for text in texts]


class MeanWord2Vec(TransformerMixin, BaseEstimator):
    """Trains Word2Vec on the training lyrics; a song is the mean of its word vectors."""

    def __init__(self, vector_size=100, window=5, min_count=2, epochs=5, random_state=39):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.random_state = random_state

    def fit(self, X, y=None):
        from gensim.models import Word2Vec  # optional dependency

        # Word2Vec learns one vector of numbers per word from the training lyrics
        sentences = [list(tokens) for tokens in X]
        self.model_ = Word2Vec(vector_size=self.vector_size, window=self.window,
                               min_count=self.min_count, workers=1, seed=self.random_state)
        self.model_.build_vocab(sentences)
        if not len(self.model_.wv):
            raise ValueError('No words remain; provide more text or lower min_count.')
        self.model_.train(sentences, total_examples=len(sentences), epochs=self.epochs)
        return self

    def transform(self, X):
        check_is_fitted(self, 'model_')
        sentences = list(X)
        vectors = np.zeros((len(sentences), self.vector_size), dtype=np.float32)
        # A song becomes the average of the vectors of its words.
        # Words never seen in training are skipped; a song with none stays all zeros.
        for index, tokens in enumerate(sentences):
            known_words = [token for token in tokens if token in self.model_.wv]
            if len(known_words) > 0:
                vectors[index] = self.model_.wv[known_words].mean(axis=0)
        return vectors


def build_word2vec_features(vector_size, window, min_count, epochs, random_state):
    """Returns the steps: split into words -> average Word2Vec vector -> scale."""
    return Pipeline([
        ('tokens', FunctionTransformer(tokenize_corpus, validate=False)),
        ('embeddings', MeanWord2Vec(vector_size, window, min_count, epochs, random_state)),
        ('scaler', StandardScaler()),
    ])
