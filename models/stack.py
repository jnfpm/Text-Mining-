# Stack model - supervised and unsupervised models voting together
#
# Voters (each gives every song one probability per genre):
#   main     - the neural network (MLP on embeddings) or a fine-tuned RoBERTa
#   tfidf    - TF-IDF + logistic regression: exact words, slang, swear words
#   knn      - k nearest neighbours: the genres of the most similar training songs
#   clusters - unsupervised clustering (k-means, DBSCAN, HDBSCAN or OPTICS): songs are
#              grouped WITHOUT their genres, then each group gets the genre mix of its songs
# Combiners (how the votes become one genre):
#   majority    - every voter votes, most votes wins (the main voter breaks ties)
#   specialists - trust the voter that is most precise for the genre it predicts
#   confidence  - use the main voter when it is sure, otherwise average all voters
#   stacker     - logistic regression on all the probabilities + the number columns
#                 of the preprocessing pipeline (if any are switched on)
#                 ('stacker_balanced': the same, but small genres count more)
# No boosting is used anywhere.

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from tqdm.auto import tqdm

from lyric_features import RobertaEmbedding
from .neural_network import split_table

MAX_SONGS_FOR_DENSITY_CLUSTERING = 20_000   # DBSCAN/HDBSCAN/OPTICS get slow on more songs


# ---------------------------------------------------------------- unsupervised voter

def make_clustering(algorithm, settings, random_state):
    """Creates the sklearn clustering object for one algorithm name."""
    if algorithm == 'kmeans':
        return KMeans(n_clusters=settings.get('n_clusters', 50), n_init=3,
                      random_state=random_state)
    if algorithm == 'dbscan':
        return DBSCAN(eps=settings.get('eps', 0.5), min_samples=settings.get('min_samples', 10))
    if algorithm == 'hdbscan':
        return HDBSCAN(min_cluster_size=settings.get('min_cluster_size', 50))
    if algorithm == 'optics':
        return OPTICS(min_samples=settings.get('min_samples', 20))
    raise ValueError("algorithm must be 'kmeans', 'dbscan', 'hdbscan' or 'optics'.")


class ClusterVoter:
    """Clusters songs without their genres, then turns each cluster into a genre mix.

    A new song is put in the cluster of its nearest clustered song and gets that
    cluster's genre mix as its probabilities. Songs marked as noise (cluster -1 in
    DBSCAN/HDBSCAN/OPTICS) are treated as one more group.
    """

    def __init__(self, algorithm='kmeans', settings=None, random_state=39):
        self.algorithm = algorithm
        self.settings = settings if settings is not None else {}
        self.random_state = random_state

    def fit(self, vectors, y, classes):
        # Density methods compare every song with every other song, so use a sample
        if self.algorithm != 'kmeans' and len(y) > MAX_SONGS_FOR_DENSITY_CLUSTERING:
            vectors, _, y, _ = train_test_split(vectors, y, stratify=y, random_state=self.random_state,
                                                train_size=MAX_SONGS_FOR_DENSITY_CLUSTERING)
        clustering = make_clustering(self.algorithm, self.settings, self.random_state)
        self.labels_ = clustering.fit_predict(vectors)          # genres are NOT used here
        self.nearest_ = NearestNeighbors(n_neighbors=1).fit(vectors)

        # Genre mix of every cluster (+1 smoothing so no genre gets probability 0)
        self.cluster_mix_ = {}
        for cluster in np.unique(self.labels_):
            genres_in_cluster = y[self.labels_ == cluster]
            counts = np.ones(len(classes))
            for genre_number, genre in enumerate(classes):
                counts[genre_number] += np.sum(genres_in_cluster == genre)
            self.cluster_mix_[cluster] = counts / counts.sum()
        self.number_of_clusters_ = int(np.sum(np.unique(self.labels_) >= 0))
        self.noise_share_ = float(np.mean(self.labels_ == -1))
        return self

    def predict_proba(self, vectors):
        _, nearest = self.nearest_.kneighbors(vectors)
        probabilities = []
        for position in nearest[:, 0]:
            probabilities.append(self.cluster_mix_[self.labels_[position]])
        return np.array(probabilities)


# ---------------------------------------------------------------- combiners

class MajorityVote:
    """Each voter votes for its top genre; most votes wins, ties go to voter 0 (the main one)."""

    def fit(self, voter_probabilities, extra_features, y, classes):
        self.classes = classes
        return self

    def predict(self, voter_probabilities, extra_features):
        number_of_songs = len(voter_probabilities[0])
        votes = np.zeros((number_of_songs, len(self.classes)))
        for probabilities in voter_probabilities:
            votes[np.arange(number_of_songs), probabilities.argmax(axis=1)] += 1
        # a tiny bonus for the main voter's choice breaks ties in its favour
        votes = votes + 0.1 * voter_probabilities[0]
        return self.classes[votes.argmax(axis=1)]


class Specialists:
    """For every song, trust the voter whose predicted genre it predicts most precisely.

    Precision = when this voter says "country", how often is it really country?
    It is measured on songs the voters did not train on.
    """

    def fit(self, voter_probabilities, extra_features, y, classes):
        self.classes = classes
        self.precision_ = np.zeros((len(voter_probabilities), len(classes)))
        for voter, probabilities in enumerate(voter_probabilities):
            prediction = classes[probabilities.argmax(axis=1)]
            for genre_number, genre in enumerate(classes):
                said_genre = prediction == genre
                if said_genre.sum() > 0:
                    self.precision_[voter, genre_number] = np.mean(y[said_genre] == genre)
        return self

    def predict(self, voter_probabilities, extra_features):
        number_of_songs = len(voter_probabilities[0])
        best_precision = np.full(number_of_songs, -1.0)
        best_genre = np.zeros(number_of_songs, dtype=int)
        for voter, probabilities in enumerate(voter_probabilities):
            genre = probabilities.argmax(axis=1)
            precision = self.precision_[voter, genre]
            is_better = precision > best_precision
            best_precision[is_better] = precision[is_better]
            best_genre[is_better] = genre[is_better]
        return self.classes[best_genre]


class ConfidenceFallback:
    """Use the main voter when it is confident enough, otherwise average all the voters."""

    def fit(self, voter_probabilities, extra_features, y, classes):
        self.classes = classes
        best_accuracy = -1.0
        for threshold in np.arange(0.3, 0.95, 0.05):     # try thresholds, keep the best one
            self.threshold_ = threshold
            accuracy = np.mean(self.predict(voter_probabilities, extra_features) == y)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = threshold
        self.threshold_ = best_threshold
        return self

    def predict_proba(self, voter_probabilities, extra_features):
        """The main voter's probabilities when it is confident, otherwise the average."""
        main = voter_probabilities[0]
        probabilities = np.mean(voter_probabilities, axis=0)
        is_confident = main.max(axis=1) >= self.threshold_
        probabilities[is_confident] = main[is_confident]
        return probabilities

    def predict(self, voter_probabilities, extra_features):
        probabilities = self.predict_proba(voter_probabilities, extra_features)
        return self.classes[probabilities.argmax(axis=1)]


class Stacker:
    """Logistic regression that learns how much to trust each voter (plus the song statistics)."""

    class_weight = None     # None: best accuracy

    def fit(self, voter_probabilities, extra_features, y, classes):
        self.classes = classes
        self.model_ = make_pipeline(StandardScaler(),
                                    LogisticRegression(max_iter=2000, class_weight=self.class_weight))
        self.model_.fit(self.combine_inputs(voter_probabilities, extra_features), y)
        return self

    def combine_inputs(self, voter_probabilities, extra_features):
        columns = list(voter_probabilities)
        if extra_features is not None:
            columns.append(extra_features)
        return np.hstack(columns)

    def predict_proba(self, voter_probabilities, extra_features):
        return self.model_.predict_proba(self.combine_inputs(voter_probabilities, extra_features))

    def predict(self, voter_probabilities, extra_features):
        return self.model_.predict(self.combine_inputs(voter_probabilities, extra_features))


class BalancedStacker(Stacker):
    """Same stacker, but small genres count more: better balance, lower accuracy."""

    class_weight = 'balanced'


def tune_genre_bias(probabilities, y, classes, rounds=3):
    """Finds one number per genre to add to the log-probabilities, to raise the F1 macro.

    Plain argmax favours the big genres (pop, rap); a positive bias helps rb, country
    and rock get predicted. Each genre's bias is tried on a grid while the others stay fixed.
    returns the array of biases (one per genre, in the order of classes)
    """
    log_probabilities = np.log(probabilities + 1e-9)
    bias = np.zeros(len(classes))
    for round_number in range(rounds):
        for genre_number in range(len(classes)):
            best_score = -1.0
            best_value = 0.0
            for value in np.linspace(-2, 2, 41):
                bias[genre_number] = value
                prediction = classes[(log_probabilities + bias).argmax(axis=1)]
                score = f1_score(y, prediction, average='macro')
                if score > best_score:
                    best_score = score
                    best_value = value
            bias[genre_number] = best_value
    return bias


COMBINERS = {'majority': MajorityVote, 'specialists': Specialists,
             'confidence': ConfidenceFallback, 'stacker': Stacker,
             'stacker_balanced': BalancedStacker}


# ---------------------------------------------------------------- supervised voters

def build_tfidf_voter():
    """TF-IDF on words and word pairs + logistic regression."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True),
        LogisticRegression(C=4.0, max_iter=300, class_weight='balanced'),
    )


def build_main_voter(main_model, main_parameters):
    """The main neural voter: 'neural_network' (MLP) or 'roberta' (fine-tuned transformer)."""
    if main_model == 'neural_network':
        from .mlp import MLPModel
        model = MLPModel(**main_parameters)
        return make_pipeline(model.build_features(), model.build_classifier())
    if main_model == 'roberta':
        from .neural_network import NeuralNetworkClassifier
        return NeuralNetworkClassifier(**main_parameters)
    raise ValueError("main_model must be 'neural_network' or 'roberta'.")


class StackClassifier(ClassifierMixin, BaseEstimator):
    """Trains the voters on 80% of the training songs and the combiner on the other 20%.

    The combiner must learn from songs the voters have not seen, otherwise it would
    trust voters that only memorised the training songs.
    """

    def __init__(self, main_model='neural_network', main_parameters=None,
                 cluster_algorithm='kmeans', cluster_settings=None, combiner='stacker',
                 neighbours=25, combiner_share=0.2, tune_bias=False, random_state=39):
        self.main_model = main_model
        self.main_parameters = main_parameters
        self.cluster_algorithm = cluster_algorithm
        self.cluster_settings = cluster_settings
        self.combiner = combiner
        self.neighbours = neighbours
        self.combiner_share = combiner_share
        self.tune_bias = tune_bias      # shift the decision towards small genres (F1 macro)
        self.random_state = random_state

    def fit(self, X, y):
        texts, numbers = split_table(X)
        texts = np.array(texts, dtype=object)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        song_numbers = np.arange(len(y))
        voter_songs, combiner_songs = train_test_split(
            song_numbers, test_size=self.combiner_share, stratify=y, random_state=self.random_state)
        voter_texts = texts[voter_songs]
        voter_y = y[voter_songs]
        combiner_texts = texts[combiner_songs]
        combiner_y = y[combiner_songs]
        combiner_numbers = None
        if numbers is not None:
            combiner_numbers = numbers[combiner_songs]
        print(f'[stack] voters train on {len(voter_y):,} songs, '
              f'the combiner on {len(combiner_y):,}', flush=True)

        self.fit_voters(voter_texts, voter_y)
        voter_probabilities = self.voter_outputs(combiner_texts)
        # Kept so other combiners can be compared later without retraining the voters
        self.combiner_inputs_ = (voter_probabilities, combiner_numbers, combiner_y)
        self.combiner_ = COMBINERS[self.combiner]()
        self.combiner_.fit(voter_probabilities, combiner_numbers, combiner_y, self.classes_)
        self.bias_ = None
        if self.tune_bias:
            # shortcut: the bias is tuned on the same songs the combiner learned from,
            # so it is slightly optimistic; use a separate split if it overfits
            combiner_probabilities = self.combiner_.predict_proba(voter_probabilities, combiner_numbers)
            self.bias_ = tune_genre_bias(combiner_probabilities, combiner_y, self.classes_)
            print(f'[stack] genre bias: {dict(zip(self.classes_, self.bias_.round(2)))}', flush=True)
        return self

    def fit_voters(self, texts, y):
        """Trains the four voters (with a progress bar)."""
        main_parameters = self.main_parameters if self.main_parameters is not None else {}
        progress = tqdm(total=5, desc='[stack] training voters')

        # Frozen RoBERTa embeddings, compressed to 50 numbers, for kNN and the clusters
        self.embedder_ = RobertaEmbedding()
        self.pca_ = PCA(n_components=50, random_state=self.random_state)
        vectors = self.pca_.fit_transform(self.embedder_.transform(texts))
        progress.update(1)

        self.main_ = build_main_voter(self.main_model, main_parameters).fit(texts, y)
        progress.update(1)
        self.tfidf_ = build_tfidf_voter().fit(texts, y)
        progress.update(1)
        self.knn_ = KNeighborsClassifier(n_neighbors=self.neighbours, weights='distance').fit(vectors, y)
        progress.update(1)
        self.clusters_ = ClusterVoter(self.cluster_algorithm, self.cluster_settings,
                                      self.random_state).fit(vectors, y, self.classes_)
        progress.update(1)
        progress.close()

    def voter_outputs(self, texts):
        """Returns the list of probabilities of the four voters."""
        vectors = self.pca_.transform(self.embedder_.transform(texts))
        voter_probabilities = [
            self.main_.predict_proba(texts),
            self.tfidf_.predict_proba(texts),
            self.knn_.predict_proba(vectors),
            self.clusters_.predict_proba(vectors),
        ]
        return voter_probabilities

    def predict(self, X):
        texts, numbers = split_table(X)
        voter_probabilities = self.voter_outputs(np.array(texts, dtype=object))
        if self.bias_ is None:
            return self.combiner_.predict(voter_probabilities, numbers)
        probabilities = self.combiner_.predict_proba(voter_probabilities, numbers)
        return self.classes_[(np.log(probabilities + 1e-9) + self.bias_).argmax(axis=1)]


class StackModel:
    """Gives the stack the same build_features / build_classifier methods as the other models."""

    reads_table = True     # gets the cleaned lyrics + number columns, not a word matrix

    def __init__(self, **settings):
        self.settings = settings

    def build_features(self):
        return FunctionTransformer(validate=False)   # the stack makes its own features from the text

    def build_classifier(self):
        return StackClassifier(**self.settings)
