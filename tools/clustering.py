"""Compare K-means clusters using lyric structure."""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


SEED = 39


def _fit_kmeans(matrix, k):

    return KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(matrix)


def plot_cluster_elbow(curve, *, title):
    """Plot inertia against k."""

    fig, axis = plt.subplots(figsize=(8, 4))
    axis.plot(curve["k"], curve["inertia"], "o-", color="#4166c4")
    axis.set(
        title=title,
        xlabel="Number of clusters (k)",
        ylabel="Within-cluster sum of squares",
    )
    axis.set_xticks(curve["k"])
    fig.tight_layout()
    plt.show()


def _song_structure(lyrics):

    lines = [line.strip() for line in re.sub(r"\[[^\]]*\]", "", lyrics).splitlines()
             if line.strip()]
    line_count = len(lines)


    return (
        bool(re.search(r"\[(?:chorus|hook|refrain)", lyrics, re.I)),
        line_count,
        sum(map(len, lines)) / line_count if line_count else 0.0,
        1 - len(set(lines)) / line_count if line_count else 0.0,
    )


def _structure_vectors(lyrics):

    structure = pd.DataFrame(
        lyrics.fillna("").map(_song_structure).tolist(),
        columns=[
            "has_chorus_marker", "line_count", "avg_line_length", "repeated_line_rate",
        ],
    )

    return StandardScaler().fit_transform(structure)


def compare_structure_cluster_counts(lyrics, max_k=12):
    """Report inertia and sampled silhouette by k for the lyric structure measures."""
    return _compare_cluster_counts(_structure_vectors(lyrics), max_k)


def _compare_cluster_counts(vectors, max_k):

    sample_positions = np.random.default_rng(SEED).choice(
        vectors.shape[0], size=min(1100, vectors.shape[0]), replace=False
    )
    sample = vectors[sample_positions]
    results = []
    for k in range(1, max_k + 1):

        model = _fit_kmeans(vectors, k)
        sample_labels = model.labels_[sample_positions]

        valid_silhouette = 1 < np.unique(sample_labels).size < len(sample_labels)
        score = silhouette_score(sample, sample_labels) if valid_silhouette else np.nan
        results.append((k, model.inertia_, score))
    return pd.DataFrame(results, columns=["k", "inertia", "silhouette"])


def structure_genre_distribution(lyrics, genres, k):
    """Return original genre counts and the fitted cluster ID of each song."""
    if not lyrics.index.equals(genres.index) or genres.isna().any():
        raise ValueError("Training lyrics and complete genre labels must have matching indices.")
    clusters = _fit_kmeans(_structure_vectors(lyrics), k).labels_

    counts = pd.crosstab(clusters, genres.to_numpy()).rename_axis(
        index="Cluster", columns="Recorded genre"
    )
    return counts, pd.Series(clusters, index=lyrics.index, name="cluster")


def prepare_genre_review(features, genres, clusters, genre_counts):
    """Return a training copy with new tags only in clusters with a strict majority."""
    if not features.index.equals(genres.index) or not features.index.equals(clusters.index):
        raise ValueError("Training features, genres and cluster assignments must be aligned.")
    if features["id"].duplicated().any():
        raise ValueError("Training song IDs must be unique.")

    majority_share = genre_counts.max(axis=1).div(genre_counts.sum(axis=1))
    majority = genre_counts.idxmax(axis=1).where(majority_share.gt(0.5))
    proposed = clusters.map(majority)

    return features.assign(tag=genres.where(proposed.isna(), proposed), tag_original=genres)
