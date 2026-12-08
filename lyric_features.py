# Lyric features - turns each song into numbers a model can use
#
# Three kinds of numbers:
#   1. song statistics: word count, vocabulary richness, repetition, swear words,
#      "I/you/we" rates, sentiment (VADER) and emotions (NRC lexicon)
#   2. genre word shares: for each genre, the share of the song's words that are
#      typical for that genre (the word lists are learned from the training songs)
#   3. embeddings: TF-IDF (compressed), Word2Vec or frozen RoBERTa vectors
# Only the lyrics are used, never the artist or the year.

import hashlib
import re
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


EMBEDDING_CACHE_FOLDER = Path('data') / 'cache' / 'embeddings'

# Words of interest for the song statistics
SWEAR_WORDS = {'fuck', 'fucking', 'fucked', 'shit', 'bitch', 'bitches', 'damn',
               'motherfucker', 'motherfuckers', 'ass', 'asshole', 'hoe', 'hoes'}
SLURS = {'nigga', 'niggas', 'nigger', 'niggers'}   # mostly used in rap lyrics
FIRST_PERSON = {'i', 'me', 'my', 'mine', "i'm", "i've", "i'll", "i'd"}
SECOND_PERSON = {'you', 'your', 'yours', "you're", "you've", "you'll", 'ya', 'yo'}
GROUP_WORDS = {'we', 'us', 'our', "we're", "we've"}
EMOTIONS = ['anger', 'anticipation', 'disgust', 'fear', 'joy',
            'sadness', 'surprise', 'trust', 'positive', 'negative']

# The song statistics, in groups that can be switched on or off one by one
NUMBER_GROUPS = ['length', 'richness', 'repetition', 'swearing',
                 'pronouns', 'sentiment', 'emotions']

# VADER and NRC take a moment to load, so each process loads them only once
loaded_vader = None
loaded_nrc = None


def get_vader():
    """Returns the VADER sentiment analyser (loads it the first time)."""
    global loaded_vader
    if loaded_vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        loaded_vader = SentimentIntensityAnalyzer()
    return loaded_vader


def get_nrc():
    """Returns the NRC emotion lexicon (loads it the first time)."""
    global loaded_nrc
    if loaded_nrc is None:
        from nrclex import NRCLex
        loaded_nrc = NRCLex()
    return loaded_nrc


def find_words(text):
    """Returns the lower-case words of a text (letters and apostrophes only)."""
    return re.findall(r"[a-z']+", text.lower())


def count_in(words, word_set):
    """Counts how many of the words are in word_set."""
    count = 0
    for word in words:
        if word in word_set:
            count = count + 1
    return count


def song_numbers(text, groups):
    """Returns a dictionary {statistic name: value} for one song.

    groups: the statistic groups to compute (names from NUMBER_GROUPS).
    """
    words = find_words(text)
    lines = [line.strip().lower() for line in text.split('\n') if line.strip()]
    number_of_words = max(len(words), 1)    # max(...,1) avoids dividing by zero
    number_of_lines = max(len(lines), 1)

    numbers = {}
    if 'length' in groups:
        numbers['log_word_count'] = np.log1p(len(words))    # log: long songs don't dominate
        numbers['words_per_line'] = len(words) / number_of_lines
    if 'richness' in groups:
        numbers['vocabulary_richness'] = len(set(words)) / number_of_words   # unique / all words
    if 'repetition' in groups:
        numbers['repeated_lines'] = (len(lines) - len(set(lines))) / number_of_lines
    if 'swearing' in groups:
        numbers['swear_rate'] = count_in(words, SWEAR_WORDS) / number_of_words
        numbers['slur_rate'] = count_in(words, SLURS) / number_of_words
    if 'pronouns' in groups:
        numbers['first_person_rate'] = count_in(words, FIRST_PERSON) / number_of_words
        numbers['second_person_rate'] = count_in(words, SECOND_PERSON) / number_of_words
        numbers['group_rate'] = count_in(words, GROUP_WORDS) / number_of_words
    if 'sentiment' in groups:
        # -1 very negative, +1 very positive (only the first 5000 characters, for speed)
        numbers['vader_compound'] = get_vader().polarity_scores(text[:5000])['compound']
    if 'emotions' in groups:
        # NRC lexicon: share of the song's emotional words in each emotion
        nrc = get_nrc()
        nrc.load_raw_text(text)
        for emotion in EMOTIONS:
            numbers[f'emotion_{emotion}'] = nrc.affect_frequencies.get(emotion, 0.0)
    return numbers


class SongStatistics(TransformerMixin, BaseEstimator):
    """Turns each song into all the song statistics (used by experiments/stack_experiments.py)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            rows.append(list(song_numbers(text, NUMBER_GROUPS).values()))
        return np.array(rows, dtype=np.float32)


class GenreWordShares(TransformerMixin, BaseEstimator):
    """Learns the most typical words of each genre, then measures how much a song uses them.

    The typical words come from a log-odds score (Monroe et al., 2008): how much more often
    a word appears in one genre than in all the other genres, with smoothing so rare words
    don't get huge scores. Each song gets one number per genre: the share of its words
    that are in that genre's list.
    """

    def __init__(self, words_per_genre=300, min_count=20):
        self.words_per_genre = words_per_genre
        self.min_count = min_count     # ignore words seen fewer times than this

    def fit(self, X, y):
        # Count every word, overall and per genre
        total_counts = {}
        genre_counts = {}
        for text, genre in zip(X, y):
            if genre not in genre_counts:
                genre_counts[genre] = {}
            for word in find_words(text):
                total_counts[word] = total_counts.get(word, 0) + 1
                genre_counts[genre][word] = genre_counts[genre].get(word, 0) + 1

        all_words_total = sum(total_counts.values())
        self.genres_ = sorted(genre_counts)
        self.genre_words_ = {}
        for genre in self.genres_:
            counts = genre_counts[genre]
            genre_total = sum(counts.values())
            rest_total = all_words_total - genre_total
            scores = {}
            for word, total in total_counts.items():
                if total < self.min_count:
                    continue
                in_genre = counts.get(word, 0)
                in_rest = total - in_genre
                # log-odds of the word inside the genre minus outside, with +1 smoothing
                odds_genre = (in_genre + 1) / (genre_total - in_genre + 1)
                odds_rest = (in_rest + 1) / (rest_total - in_rest + 1)
                scores[word] = np.log(odds_genre) - np.log(odds_rest)
            best_words = sorted(scores, key=scores.get, reverse=True)
            self.genre_words_[genre] = set(best_words[:self.words_per_genre])
        return self

    def transform(self, X):
        rows = []
        for text in X:
            words = find_words(text)
            number_of_words = max(len(words), 1)
            row = []
            for genre in self.genres_:
                row.append(count_in(words, self.genre_words_[genre]) / number_of_words)
            rows.append(row)
        return np.array(rows, dtype=np.float32)


class TfidfEmbedding(TransformerMixin, BaseEstimator):
    """TF-IDF word scores compressed to a few hundred numbers (SVD), so a neural net can use them."""

    def __init__(self, size=300, random_state=39):
        self.size = size
        self.random_state = random_state

    def fit(self, X, y=None):
        self.vectorizer_ = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000,
                                           sublinear_tf=True, dtype=np.float32)
        tfidf = self.vectorizer_.fit_transform(X)
        self.svd_ = TruncatedSVD(n_components=self.size, random_state=self.random_state)
        self.svd_.fit(tfidf)
        return self

    def transform(self, X):
        return self.svd_.transform(self.vectorizer_.transform(X)).astype(np.float32)


class Word2VecEmbedding(TransformerMixin, BaseEstimator):
    """Average Word2Vec vector of the song's words (Word2Vec is trained on the training lyrics)."""

    def __init__(self, size=200, random_state=39):
        self.size = size
        self.random_state = random_state

    def fit(self, X, y=None):
        # imported here: the models package imports this file (circular import)
        from models.features import MeanWord2Vec, tokenize_corpus

        self.word2vec_ = MeanWord2Vec(vector_size=self.size, random_state=self.random_state)
        self.word2vec_.fit(tokenize_corpus(X))
        return self

    def transform(self, X):
        from models.features import tokenize_corpus

        return self.word2vec_.transform(tokenize_corpus(X))


class RobertaEmbedding(TransformerMixin, BaseEstimator):
    """Frozen (not trained) RoBERTa: a song becomes the average of its token vectors (768 numbers).

    Computing this takes a few minutes on the GPU, so the result is saved in
    data/cache/embeddings and loaded the next time the same songs are used.
    """

    def __init__(self, model_name='roberta-base', max_length=512, batch_size=64):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size

    def fit(self, X, y=None):
        return self    # nothing to learn: the RoBERTa weights stay as they are

    def transform(self, X):
        texts = [str(text) for text in X]
        cache_file = self.cache_file(texts)
        if cache_file.exists():
            return np.load(cache_file)
        vectors = self.embed(texts)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, vectors)
        return vectors

    def cache_file(self, texts):
        """File name made from a fingerprint (hash) of the model and all the texts."""
        fingerprint = hashlib.md5(f'{self.model_name}|{self.max_length}'.encode('utf-8'))
        for text in texts:
            fingerprint.update(text.encode('utf-8'))
        return EMBEDDING_CACHE_FOLDER / f'{fingerprint.hexdigest()}.npy'

    def embed(self, texts):
        """Runs RoBERTa over the songs in batches and averages the token vectors."""
        import torch
        from tqdm.auto import tqdm
        from transformers import AutoModel, AutoTokenizer

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModel.from_pretrained(self.model_name).to(device).eval()

        # Process songs from shortest to longest: songs in a batch then have similar
        # lengths, so there is little padding and it runs much faster
        order = np.argsort([len(text) for text in texts])
        vectors = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
        for start in tqdm(range(0, len(texts), self.batch_size), desc='RoBERTa embeddings',
                          mininterval=10):
            positions = order[start:start + self.batch_size]
            batch_texts = [texts[position] for position in positions]
            batch = tokenizer(batch_texts, truncation=True, max_length=self.max_length,
                              padding=True, return_tensors='pt').to(device)
            # bfloat16 = half-size numbers: about twice as fast on the GPU, same vectors in practice
            with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16,
                                                 enabled=device == 'cuda'):
                hidden = model(**batch).last_hidden_state.float()
            # average only over real tokens, not padding
            mask = batch['attention_mask'].unsqueeze(-1).float()
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            vectors[positions] = mean.cpu().numpy()
        return vectors


if __name__ == '__main__':
    # Quick check with three tiny songs
    songs = ['I got my truck and my whiskey\nI got my truck and my whiskey',
             'Yo nigga we on the block, fuck the police',
             'Baby I love you\nyou love me']
    genres = ['country', 'rap', 'pop']
    statistics = SongStatistics().fit_transform(songs)
    print('Statistics per song:', statistics.shape)
    assert statistics.shape == (3, 20)
    assert list(song_numbers(songs[0], ['length'])) == ['log_word_count', 'words_per_line']
    shares = GenreWordShares(words_per_genre=3, min_count=1).fit(songs, genres)
    print('Country words:', shares.genre_words_['country'])
    print('Genre shares:\n', shares.transform(songs).round(2))
