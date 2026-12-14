# Preprocessing pipeline - cleans the song lyrics and adds numbers about each song
#
# Only the lyrics are used: the artist, year, title and features columns are
# never given to the models, so they have to guess the genre from the words.
#
# Output: the input table plus
#   lyrics_processed - the cleaned lyrics
#   number_...       - song statistics, one switch per group (number_length, number_emotions, ...)
# Every model can use the number columns or not: the search decides with the number_ options.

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
    remove_snippet_notice,
    shorten_elongations,
    tokenize_text,
    transcription_flags,
)
from tools.text_quality import normalize_lyrics
from tools.song_structure import (
    DiscourseFeatures, add_style_features, clean_roles, edit_words,
)
from lyric_features import (
    GenreWordShares,
    RobertaEmbedding,
    TfidfEmbedding,
    Word2VecEmbedding,
    song_numbers,
    get_vader,
)

# Below this many songs it is faster to clean on one core than to start processes
MIN_SONGS_FOR_PARALLEL = 2000
NUMBER_PREFIX = 'number_'     # every number column starts with this, so models can find them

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


def select_model_columns(frame, text_column='lyrics_processed'):
    """Keeps only what a model may see: the cleaned lyrics and the number columns.

    This also makes sure columns like artist or year never reach a model.
    """
    columns = [text_column]
    for column in frame.columns:
        if column.startswith(NUMBER_PREFIX):
            columns.append(column)
    return frame[columns]


class PreprocessingPipeline(TransformerMixin, BaseEstimator):
    """Cleans the lyrics column and adds the result (and the song numbers) as new columns.

    Each option switches one cleaning step or one group of numbers on or off,
    so the search can try different combinations.
    """

    def __init__(self, normalize_unicode=True, repair_mixed_script=False,
                 remove_section_headers=False, remove_performer_names=True,
                 remove_production_credits=True, remove_unknown_markers=True,
                 remove_bracket_symbols=False, remove_sung_brackets=False,
                 remove_unbracketed_headers=True, remove_repeated_lines=False,
                 lowercase=True, strip_punctuation=False, preserve_lines=True,
                 remove_stopwords=False, word_form='none', remove_snippet_notice=True,
                 shorten_elongations=False,
                 number_length=False, number_richness=False, number_repetition=False,
                 number_swearing=False, number_pronouns=False, number_sentiment=False,
                 number_emotions=False, number_genre_words=False, number_quality=False,
                 n_jobs=1, text_column='lyrics', output_column='lyrics_processed',
                 section_roles=False, word_edit='none', number_style=False,
                 number_discourse=False, style_clusters=0):
        self.section_roles = section_roles
        self.word_edit = word_edit
        self.number_style = number_style
        self.number_discourse = number_discourse
        self.style_clusters = style_clusters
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
        self.remove_snippet_notice = remove_snippet_notice   # drop "Lyrics from Snippet" lines
        self.shorten_elongations = shorten_elongations       # "ooooooh" -> "ooh"
        self.number_length = number_length            # word count, words per line
        self.number_richness = number_richness        # unique words / all words
        self.number_repetition = number_repetition    # share of repeated lines
        self.number_swearing = number_swearing        # swear word and slur rates
        self.number_pronouns = number_pronouns        # "I", "you", "we" rates
        self.number_sentiment = number_sentiment      # VADER positive/negative score
        self.number_emotions = number_emotions        # NRC emotions (joy, anger, ...)
        self.number_genre_words = number_genre_words  # share of typical words of each genre
        self.number_quality = number_quality          # is it a snippet, how many [?] markers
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

    def chosen_groups(self):
        """Returns the names of the song statistic groups that are switched on."""
        switches = {
            'length': self.number_length,
            'richness': self.number_richness,
            'repetition': self.number_repetition,
            'swearing': self.number_swearing,
            'pronouns': self.number_pronouns,
            'sentiment': self.number_sentiment,
            'emotions': self.number_emotions,
        }
        groups = []
        for group, is_on in switches.items():
            if is_on:
                groups.append(group)
        return groups

    def clean_text(self, text):
        """Runs every cleaning step that is switched on, in order, on one song."""
        cleaned, numbers = self.process_song(text)
        return cleaned

    def process_song(self, text):
        """Cleans one song and computes its statistics. Returns (cleaned text, numbers)."""
        # Transcription quality is measured on the original text, before [?] markers are removed
        quality = None
        if self.number_quality:
            quality = transcription_flags(text)

        # Fix broken accents and strange unicode characters first
        if self.normalize_unicode:
            text = normalize_lyrics(text, repair_mixed_script=self.repair_mixed_script,
                                    preserve_lines=True)

        # "Lyrics from Snippet" is a note from the website, not part of the song
        if self.remove_snippet_notice:
            text = remove_snippet_notice(text)

        # "ooooooh" and "oooh" become the same word
        if self.shorten_elongations:
            text = shorten_elongations(text)

        if self.section_roles:
            text = clean_roles(text)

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

        # Statistics are measured here: after removing the headers, but before
        # removing repeated lines or stopwords (those would change the counts)
        numbers = song_numbers(text, self.chosen_groups())
        if self.number_style or self.style_clusters:
            numbers.update(add_style_features(text))
            if self.number_sentiment:
                scores = get_vader().polarity_scores(text[:5000])
                for name in ("pos", "neg", "neu"):
                    numbers[f"vader_{name}"] = scores[name]
        if quality is not None:
            numbers.update(quality)

        if self.word_edit != 'none':
            text = edit_words(text, self.word_edit)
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
        return text, numbers

    def clean_many(self, texts):
        """Cleans a list of songs, on all CPU cores when the list is big.

        Returns a list of (cleaned text, numbers) pairs.
        """
        if self.n_jobs == 1 or len(texts) < MIN_SONGS_FOR_PARALLEL:
            results = []
            for text in texts:
                results.append(self.process_song(text))
            return results

        # Cleaning the training set takes about 4 minutes on one core,
        # so we split the songs between several processes
        if self.n_jobs == -1:
            number_of_workers = None   # None means "use every core"
        else:
            number_of_workers = self.n_jobs
        with ProcessPoolExecutor(max_workers=number_of_workers) as pool:
            results = list(pool.map(self.process_song, texts, chunksize=500))
        return results

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        """Cleans the songs and, if switched on, learns the typical words of each genre."""
        frame = self.clean_frame(X)
        frame = self.add_structure_columns(frame, fitting=True)
        if self.number_genre_words:
            if y is None:
                raise ValueError('number_genre_words needs the genres (y) to learn the word lists.')
            self.genre_words_ = GenreWordShares().fit(frame[self.output_column], np.asarray(y))
            frame = self.add_genre_word_columns(frame)
        return frame

    def transform(self, X):
        """Returns a copy of the table with the cleaned lyrics and the number columns."""
        frame = self.clean_frame(X)
        frame = self.add_structure_columns(frame, fitting=False)
        if self.number_genre_words:
            frame = self.add_genre_word_columns(frame)
        return frame

    def add_structure_columns(self, frame, fitting):
        """Learn block vocabulary and writing-style clusters on training songs only."""
        if self.number_discourse:
            if fitting:
                self.discourse_ = DiscourseFeatures().fit(frame[self.output_column])
            scores = self.discourse_.transform(frame[self.output_column])
            for name in scores:
                frame[NUMBER_PREFIX + name] = scores[name].to_numpy()
        if self.style_clusters:
            from sklearn.cluster import MiniBatchKMeans
            from sklearn.pipeline import make_pipeline

            if fitting:
                self.style_columns_ = frame.filter(regex='^number_').columns
                clusters = MiniBatchKMeans(n_clusters=self.style_clusters, random_state=39)
                self.clusters_ = make_pipeline(StandardScaler(), clusters)
                self.clusters_.fit(frame[self.style_columns_])
            distances = self.clusters_.transform(frame[self.style_columns_])
            for i in range(self.style_clusters):
                frame[f'number_distance_{i}'] = distances[:, i]
        return frame

    def add_genre_word_columns(self, frame):
        """Adds one number column per genre: the share of the song's words typical for it."""
        shares = self.genre_words_.transform(frame[self.output_column])
        for genre_number, genre in enumerate(self.genre_words_.genres_):
            frame[f'{NUMBER_PREFIX}{genre}_words'] = shares[:, genre_number]
        return frame

    def clean_frame(self, X):
        """Cleans the lyrics and adds the song statistics (everything except genre words)."""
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

        results = self.clean_many(lyrics)
        cleaned = []
        number_rows = []
        for cleaned_text, numbers in results:
            cleaned.append(cleaned_text)
            number_rows.append(numbers)
        frame[self.output_column] = pd.Series(cleaned, index=frame.index, dtype=object)

        # One column per statistic, e.g. number_swear_rate
        numbers_table = pd.DataFrame(number_rows, index=frame.index)
        for name in numbers_table.columns:
            frame[NUMBER_PREFIX + name] = numbers_table[name].astype(np.float32)
        return frame

    def transform_tokens(self, X):
        """Same as transform, plus a 'tokens' column with the list of words."""
        frame = self.transform(X)
        frame['tokens'] = frame[self.output_column].map(tokenize_text)
        return frame


class LyricsFeatures(TransformerMixin, BaseEstimator):
    """Turns the cleaned lyrics into a table of numbers for the neural network.

    embedding: 'tfidf', 'word2vec' or 'roberta' (how the words become numbers).
    The columns are scaled (mean 0, standard deviation 1) so no column dominates.
    """

    def __init__(self, embedding='tfidf', embedding_size=300):
        self.embedding = embedding
        self.embedding_size = embedding_size   # TF-IDF (SVD) or Word2Vec size; RoBERTa is always 768

    def fit(self, X, y=None):
        texts = list(X)
        if self.embedding == 'tfidf':
            self.embedder_ = TfidfEmbedding(size=self.embedding_size)
        elif self.embedding == 'word2vec':
            self.embedder_ = Word2VecEmbedding(size=self.embedding_size)
        elif self.embedding == 'roberta':
            self.embedder_ = RobertaEmbedding()
        else:
            raise ValueError("embedding must be 'tfidf', 'word2vec' or 'roberta'.")
        vectors = self.embedder_.fit(texts, y).transform(texts)
        self.scaler_ = StandardScaler().fit(vectors)
        return self

    def transform(self, X):
        vectors = self.embedder_.transform(list(X))
        return self.scaler_.transform(vectors).astype(np.float32)
