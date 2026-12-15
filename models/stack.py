# RoBERTa stack - four voters and a "confidence" combiner
#
# Voters (each one gives every song a probability for each genre):
#   roberta  - the fine-tuned RoBERTa (trained before the stack)
#   tfidf    - TF-IDF + logistic regression: exact words, slang and swear words
#   knn      - the genres of the 25 most similar training songs (RoBERTa song vectors)
#   clusters - k-means groups the training songs WITHOUT their genres, then every
#              group gets the genre mix of its songs
# Combiner "confidence": use RoBERTa when it is sure enough, otherwise average all four.

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline

NEIGHBOURS = 25
CLUSTERS = 100
VECTOR_SIZE = 50      # the 768 RoBERTa numbers are compressed to 50 with PCA
THRESHOLDS = np.arange(0.3, 0.95, 0.05)


class ClusterVoter:
    """Clusters the songs without their genres, then gives each cluster its genre mix."""

    def __init__(self, number_of_genres, seed):
        self.number_of_genres = number_of_genres
        self.seed = seed

    def fit(self, vectors, labels):
        clustering = KMeans(n_clusters=CLUSTERS, n_init=3, random_state=self.seed)
        self.cluster_of_song = clustering.fit_predict(vectors)     # genres are NOT used here
        self.nearest = NearestNeighbors(n_neighbors=1).fit(vectors)

        # Genre mix of every cluster, +1 so that no genre gets probability 0
        self.cluster_mix = {}
        for cluster in np.unique(self.cluster_of_song):
            counts = np.ones(self.number_of_genres)
            labels_in_cluster = labels[self.cluster_of_song == cluster]
            for genre in range(self.number_of_genres):
                counts[genre] = counts[genre] + np.sum(labels_in_cluster == genre)
            self.cluster_mix[cluster] = counts / counts.sum()
        return self

    def predict_proba(self, vectors):
        """A new song gets the genre mix of the cluster of its nearest training song."""
        _, nearest_song = self.nearest.kneighbors(vectors)
        probabilities = []
        for song in nearest_song[:, 0]:
            probabilities.append(self.cluster_mix[self.cluster_of_song[song]])
        return np.array(probabilities)


class RobertaStack:
    """Trains the TF-IDF, kNN and cluster voters and combines them with RoBERTa."""

    def __init__(self, number_of_genres, seed):
        self.number_of_genres = number_of_genres
        self.seed = seed
        self.threshold = 0.5

    def fit_voters(self, texts, labels, song_vectors):
        """Train the three extra voters on the training songs (labels are genre numbers)."""
        self.tfidf = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True),
            LogisticRegression(C=4.0, max_iter=300, class_weight="balanced"),
        )
        self.tfidf.fit(texts, labels)

        self.pca = PCA(n_components=VECTOR_SIZE, random_state=self.seed)
        small_vectors = self.pca.fit_transform(song_vectors)
        self.knn = KNeighborsClassifier(n_neighbors=NEIGHBOURS, weights="distance")
        self.knn.fit(small_vectors, labels)
        self.clusters = ClusterVoter(self.number_of_genres, self.seed).fit(small_vectors, labels)
        return self

    def voter_probabilities(self, roberta_probabilities, texts, song_vectors):
        """Return the probabilities of the four voters, RoBERTa first."""
        small_vectors = self.pca.transform(song_vectors)
        return [
            roberta_probabilities,
            self.tfidf.predict_proba(texts),
            self.knn.predict_proba(small_vectors),
            self.clusters.predict_proba(small_vectors),
        ]

    def combine(self, voters):
        """RoBERTa's probabilities when it is confident, otherwise the average of the voters."""
        roberta = voters[0]
        probabilities = np.mean(voters, axis=0)
        is_confident = roberta.max(axis=1) >= self.threshold
        probabilities[is_confident] = roberta[is_confident]
        return probabilities

    def fit_threshold(self, voters, labels):
        """Try the confidence thresholds and keep the one with the best macro F1."""
        best_score = -1.0
        for threshold in THRESHOLDS:
            self.threshold = threshold
            predicted = self.combine(voters).argmax(axis=1)
            score = f1_score(labels, predicted, average="macro")
            if score > best_score:
                best_score = score
                best_threshold = threshold
        self.threshold = best_threshold
        return self
