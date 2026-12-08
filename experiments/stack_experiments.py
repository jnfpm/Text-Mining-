# Stack experiments - which clustering algorithm and which voting method work best?
#
# How to run (from the project folder, after overnight_experiments.py and ensemble.py:
# it reuses their cleaned lyrics, RoBERTa and TF-IDF probabilities):
#     python -m experiments.stack_experiments
#
# Step 1: frozen RoBERTa embeddings of every song, compressed with PCA
# Step 2: clustering test - k-means, DBSCAN, HDBSCAN and OPTICS group the training songs
#         WITHOUT genres; each cluster then gets the genre mix of its songs and votes
# Step 3: voting test - RoBERTa, TF-IDF, kNN and the best clustering vote together,
#         combined in four ways (majority, specialists, confidence, stacker).
#         Combiners learn on half of the validation songs and are scored on the other half.
# Everything (seed, settings, metrics, probabilities) is saved in reports/stack/.
# Copy the two winners into config.MODEL_PARAMETERS['stack'] to use them in the pipeline.

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    classification_report,
    normalized_mutual_info_score,
)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from classification_model import compute_metrics
from lyric_features import GenreWordShares, RobertaEmbedding, SongStatistics
from models.stack import COMBINERS, ClusterVoter

CACHE_FILE = Path('data') / 'cache' / 'lyrics_only_cleaned.pkl'
OVERNIGHT_FOLDER = Path('reports') / 'overnight'
MAIN_VOTER_FILE = OVERNIGHT_FOLDER / 'roberta_base_512_mean.npz'   # best single RoBERTa
TFIDF_VOTER_FILE = OVERNIGHT_FOLDER / 'tfidf_logistic.npz'
RESULTS_FOLDER = Path('reports') / 'stack'
RANDOM_STATE = 39
PCA_SIZE = 50
NEIGHBOURS = 25


def all_metrics(y_true, prediction):
    """Accuracy, F1 scores, balanced accuracy and F1 per genre in one dictionary."""
    metrics = compute_metrics(y_true, prediction)
    metrics['balanced_accuracy'] = float(balanced_accuracy_score(y_true, prediction))
    report = classification_report(y_true, prediction, output_dict=True, zero_division=0)
    metrics['f1_per_genre'] = {}
    for genre in np.unique(y_true):
        metrics['f1_per_genre'][genre] = report[genre]['f1-score']
    return metrics


def save_json(data, file_name):
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FOLDER / file_name, 'w', encoding='utf-8') as json_file:
        json.dump(data, json_file, indent=2, default=str)


def density_eps(vectors):
    """A good DBSCAN radius (eps): the typical distance to the 10th nearest song."""
    sample = vectors[:5000]
    distances, _ = NearestNeighbors(n_neighbors=10).fit(sample).kneighbors(sample)
    return float(np.median(distances[:, -1]))


def clustering_candidates(train_vectors):
    """The algorithms and settings to compare."""
    eps = density_eps(train_vectors)
    return [
        ('kmeans', {'n_clusters': 20}),
        ('kmeans', {'n_clusters': 50}),
        ('kmeans', {'n_clusters': 100}),
        ('dbscan', {'eps': eps, 'min_samples': 10}),
        ('dbscan', {'eps': eps * 1.3, 'min_samples': 10}),
        ('hdbscan', {'min_cluster_size': 25}),
        ('hdbscan', {'min_cluster_size': 100}),
        ('optics', {'min_samples': 20}),
    ]


def test_clustering(train_vectors, y_train, valid_vectors, y_valid, classes):
    """Step 2: fits every clustering, scores it as a voter on validation, returns the winner."""
    results = []
    for algorithm, settings in clustering_candidates(train_vectors):
        started = time.time()
        voter = ClusterVoter(algorithm, settings, RANDOM_STATE).fit(train_vectors, y_train, classes)
        probabilities = voter.predict_proba(valid_vectors)
        prediction = classes[probabilities.argmax(axis=1)]

        # How well do the clusters match the real genres? (0 = not at all, 1 = perfectly)
        _, nearest = voter.nearest_.kneighbors(valid_vectors)
        valid_clusters = voter.labels_[nearest[:, 0]]
        result = {
            'algorithm': algorithm,
            'settings': settings,
            'number_of_clusters': voter.number_of_clusters_,
            'noise_share': voter.noise_share_,
            'normalized_mutual_information': float(normalized_mutual_info_score(y_valid, valid_clusters)),
            'adjusted_rand_index': float(adjusted_rand_score(y_valid, valid_clusters)),
            'voter_metrics': all_metrics(y_valid, prediction),
            'seconds': round(time.time() - started, 1),
        }
        results.append(result)
        print(f"{algorithm:8s} {str(settings):45s} clusters {voter.number_of_clusters_:4d} "
              f"| noise {voter.noise_share_:.2f} | NMI {result['normalized_mutual_information']:.3f} "
              f"| voter f1_macro {result['voter_metrics']['f1_macro']:.3f} | {result['seconds']} s",
              flush=True)

    # The winner is the clustering that makes the best voter (macro F1: all genres count the same)
    winner = results[0]
    for result in results:
        if result['voter_metrics']['f1_macro'] > winner['voter_metrics']['f1_macro']:
            winner = result
    save_json({'seed': RANDOM_STATE, 'pca_size': PCA_SIZE, 'results': results, 'winner': winner},
              'cluster_test.json')
    print(f"Winner: {winner['algorithm']} {winner['settings']}")
    return winner


def load_voter(npz_file, validation_ids):
    """Loads saved validation probabilities and checks they are in the same song order."""
    saved = np.load(npz_file, allow_pickle=True)
    if list(saved['validation_ids']) != list(validation_ids):
        raise ValueError(f'{npz_file} has a different validation song order.')
    return saved['validation_probabilities'], saved['classes']


def test_voting(voter_probabilities, voter_names, extra_features, y_valid, classes):
    """Step 3: tunes each combiner on half A of validation and scores it on half B."""
    random_generator = np.random.default_rng(RANDOM_STATE)
    in_half_a = random_generator.random(len(y_valid)) < 0.5
    half_a = [probabilities[in_half_a] for probabilities in voter_probabilities]
    half_b = [probabilities[~in_half_a] for probabilities in voter_probabilities]

    results = {}
    # Baseline: every voter alone, on half B
    for name, probabilities in zip(voter_names, half_b):
        results[f'{name} alone'] = all_metrics(y_valid[~in_half_a], classes[probabilities.argmax(axis=1)])
    for combiner_name, combiner_class in COMBINERS.items():
        combiner = combiner_class().fit(half_a, extra_features[in_half_a], y_valid[in_half_a], classes)
        prediction = combiner.predict(half_b, extra_features[~in_half_a])
        results[combiner_name] = all_metrics(y_valid[~in_half_a], prediction)

    print(f"\n{'method':22s} accuracy  f1_macro  balanced")
    for name, metrics in results.items():
        print(f"{name:22s} {metrics['accuracy']:.4f}    {metrics['f1_macro']:.4f}    "
              f"{metrics['balanced_accuracy']:.4f}")

    winner = 'majority'
    for combiner_name in COMBINERS:
        if results[combiner_name]['accuracy'] > results[winner]['accuracy']:
            winner = combiner_name
    save_json({'seed': RANDOM_STATE, 'voters': voter_names, 'tuned_on': 'half A of validation',
               'scored_on': 'half B of validation', 'results': results, 'winner': winner},
              'voting_test.json')
    print(f'Winner: {winner}')
    return winner


def main():
    # --- Step 1: Data and embeddings ---
    data = pd.read_pickle(CACHE_FILE)
    training = data['training']
    validation = data['validation']
    y_train = training['tag'].to_numpy()
    y_valid = validation['tag'].to_numpy()
    classes = np.unique(y_train)
    print(f'Training songs: {len(training):,} | validation songs: {len(validation):,}')

    embedder = RobertaEmbedding()
    pca = PCA(n_components=PCA_SIZE, random_state=RANDOM_STATE)
    train_vectors = pca.fit_transform(embedder.transform(training['lyrics_processed']))
    valid_vectors = pca.transform(embedder.transform(validation['lyrics_processed']))

    # --- Step 2: Which clustering? ---
    print('\n=== Clustering test ===')
    winner = test_clustering(train_vectors, y_train, valid_vectors, y_valid, classes)

    # --- Step 3: Which voting method? ---
    print('\n=== Voting test ===')
    main_probabilities, main_classes = load_voter(MAIN_VOTER_FILE, validation['id'])
    tfidf_probabilities, tfidf_classes = load_voter(TFIDF_VOTER_FILE, validation['id'])
    assert list(main_classes) == list(classes) and list(tfidf_classes) == list(classes)
    knn = KNeighborsClassifier(n_neighbors=NEIGHBOURS, weights='distance').fit(train_vectors, y_train)
    clusters = ClusterVoter(winner['algorithm'], winner['settings'], RANDOM_STATE)
    clusters.fit(train_vectors, y_train, classes)
    voter_probabilities = [main_probabilities, tfidf_probabilities,
                           knn.predict_proba(valid_vectors), clusters.predict_proba(valid_vectors)]
    voter_names = ['roberta', 'tfidf', 'knn', f"clusters ({winner['algorithm']})"]

    # Extra numbers for the stacker: song statistics + genre word shares (learned on training)
    genre_words = GenreWordShares().fit(training['lyrics_processed'], y_train)
    extra_features = np.hstack([SongStatistics().transform(validation['lyrics_processed']),
                                genre_words.transform(validation['lyrics_processed'])])
    # Save every voter's probabilities, so the test can be repeated without retraining
    saved_arrays = {'classes': classes, 'validation_ids': validation['id'].to_numpy()}
    for name, probabilities in zip(voter_names, voter_probabilities):
        saved_arrays[name.split()[0]] = probabilities
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS_FOLDER / 'voter_probabilities.npz', **saved_arrays)
    voting_winner = test_voting(voter_probabilities, voter_names, extra_features, y_valid, classes)

    print('\nPut these winners in config.MODEL_PARAMETERS["stack"]:')
    print(f"    'cluster_algorithm': '{winner['algorithm']}',")
    print(f"    'cluster_settings': {winner['settings']},")
    print(f"    'combiner': '{voting_winner}',")


if __name__ == '__main__':
    main()
