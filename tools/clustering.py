"""Compare K-means clusters using lyric structure or song metadata."""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 39


def _fit_kmeans(matrix, k):
    # Reuse the same seed and ten initialisations for every fit.
    return KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(matrix)


def plot_cluster_elbow(curve, *, title):
    """Plot inertia against k."""
    # Plot total squared distance to cluster centres for each fitted k.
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
    # Remove bracketed annotations from the line counts, but check for a chorus in the original text.
    lines = [line.strip() for line in re.sub(r"\[[^\]]*\]", "", lyrics).splitlines()
             if line.strip()]
    line_count = len(lines)

    # The repeated-line rate counts occurrences beyond the first exact match.
    return (
        bool(re.search(r"\[(?:chorus|hook|refrain)", lyrics, re.I)),
        line_count,
        sum(map(len, lines)) / line_count if line_count else 0.0,
        1 - len(set(lines)) / line_count if line_count else 0.0,
    )


def _structure_vectors(lyrics):
    # Extract the same four measures for every lyric, treating missing text as empty.
    structure = pd.DataFrame(
        lyrics.fillna("").map(_song_structure).tolist(),
        columns=[
            "has_chorus_marker", "line_count", "avg_line_length", "repeated_line_rate",
        ],
    )
    # Put counts, lengths and proportions on comparable scales before K-means.
    return StandardScaler().fit_transform(structure)


def compare_structure_cluster_counts(lyrics, max_k=12):
    """Report inertia and sampled silhouette by k for the lyric structure measures."""
    return _compare_cluster_counts(_structure_vectors(lyrics), max_k)


def _compare_cluster_counts(vectors, max_k):
    # Reuse one sample for silhouette because it compares pairs of songs.
    sample_positions = np.random.default_rng(SEED).choice(
        vectors.shape[0], size=min(1100, vectors.shape[0]), replace=False
    )
    sample = vectors[sample_positions]
    results = []
    for k in range(1, max_k + 1):
        # Fit on the whole training split for both inertia and cluster assignments.
        model = _fit_kmeans(vectors, k)
        sample_labels = model.labels_[sample_positions]
        # Silhouette is undefined for one cluster or when every sampled song is its own cluster.
        valid_silhouette = 1 < np.unique(sample_labels).size < len(sample_labels)
        score = silhouette_score(sample, sample_labels) if valid_silhouette else np.nan
        results.append((k, model.inertia_, score))
    return pd.DataFrame(results, columns=["k", "inertia", "silhouette"])


def structure_genre_distribution(lyrics, genres, k):
    """Return original genre counts and the fitted cluster ID of each song."""
    if not lyrics.index.equals(genres.index) or genres.isna().any():
        raise ValueError("Training lyrics and complete genre labels must have matching indices.")
    clusters = _fit_kmeans(_structure_vectors(lyrics), k).labels_
    # Bring in the recorded genres only after the lyrics have been grouped.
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
    # A genre must account for more than half of the cluster to replace any labels.
    majority_share = genre_counts.max(axis=1).div(genre_counts.sum(axis=1))
    majority = genre_counts.idxmax(axis=1).where(majority_share.gt(0.5))
    proposed = clusters.map(majority)
    # Keep the original label for auditing and use it when the cluster has no majority.
    return features.assign(tag=genres.where(proposed.isna(), proposed), tag_original=genres)


def _artist_year_vectors(features):
    artists = features["artist"].astype("string").str.strip().str.casefold()
    artists = artists.replace("", pd.NA).fillna("(unknown artist)")
    artist_vectors = OneHotEncoder(dtype=np.float32).fit_transform(artists.to_frame())
    # Scale the artist block so different artists are one unit apart.
    artist_vectors *= 1 / np.sqrt(2)

    years = pd.to_numeric(features["year"], errors="coerce")
    years = years.replace([np.inf, -np.inf], np.nan)
    if not years.notna().any():
        raise ValueError("At least one known release year is required for clustering.")
    year_vectors = StandardScaler().fit_transform(
        years.fillna(years.median()).to_numpy(dtype=np.float32).reshape(-1, 1)
    )
    return hstack([artist_vectors, csr_matrix(year_vectors)], format="csr")


def compare_combined_cluster_counts(features, max_k=12):
    """Compare k using lyric structure, artist and release year together."""
    structure = csr_matrix(_structure_vectors(features["lyrics"]).astype(np.float32))
    metadata = _artist_year_vectors(features)
    # Keep the artist indicators sparse while fitting all six inputs together.
    vectors = hstack([structure, metadata], format="csr")
    return _compare_cluster_counts(vectors, max_k)
