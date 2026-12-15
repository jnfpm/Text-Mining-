# Lyrics - simulate missing annotations using only training groups

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

from experiments.genre_scores import save_json
from experiments.song_splits import grouped_folds
from preprocessing_pipeline import PreprocessingPipeline

MIN_ACCEPTED = 10
REQUIRED_PRECISION = 0.90


def choose_cutoffs(probabilities, actual):
    """Choose the highest-recall cutoff reaching 90% precision for each genre."""
    cutoffs = np.full(probabilities.shape[1], 2.0)
    for i in range(len(cutoffs)):
        precision, recall, thresholds = precision_recall_curve(actual == i, probabilities[:, i])
        for j, threshold in enumerate(thresholds):
            if precision[j] >= REQUIRED_PRECISION:
                if np.sum(probabilities[:, i] >= threshold) >= MIN_ACCEPTED:
                    cutoffs[i] = threshold
                    break
    return cutoffs


def train_teacher(lyrics, labels, gold, calibration, hidden, analyzer, ngrams):
    """Fit one word or character teacher, calibrating away from the hidden pool."""
    vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams, sublinear_tf=True,
                                 max_features=40000, min_df=2, dtype=np.float32)
    training = vectorizer.fit_transform(lyrics[gold])
    model = LogisticRegression(max_iter=250).fit(training, labels[gold])
    probabilities = model.predict_proba(vectorizer.transform(lyrics[calibration]))
    cutoffs = choose_cutoffs(probabilities, labels[calibration])
    scores = model.predict_proba(vectorizer.transform(lyrics[hidden]))
    chosen = scores.argmax(1)
    accepted = scores.max(1) >= cutoffs[chosen]
    return chosen, accepted, cutoffs, model, vectorizer


def simulate_labels(train, valid, folder):
    """Compare two students trained on identical gold data with and without pseudo-labels."""
    folds = grouped_folds(train, 5, 39)
    hidden = folds == 0
    calibration = folds == 1
    gold = folds >= 2
    cleaner = PreprocessingPipeline(section_roles=True, remove_section_headers=True)
    lyrics = cleaner.fit_transform(train[["lyrics"]]).lyrics_processed
    classes = np.array(sorted(train.tag.unique()))
    labels = np.searchsorted(classes, train.tag.to_numpy())
    word = train_teacher(lyrics, labels, gold, calibration, hidden, "word", (1, 2))
    letters = train_teacher(lyrics, labels, gold, calibration, hidden, "char_wb", (3, 5))
    accepted = word[1] & letters[1] & (word[0] == letters[0])
    guesses = word[0][accepted]
    control, vectorizer = word[3], word[4]
    # The student gets a quarter of the sample weight for each agreed pseudo-label.
    texts = lyrics[gold].tolist() + lyrics[hidden][accepted].tolist()
    targets = np.concatenate([labels[gold], guesses])
    weights = np.ones(len(texts))
    weights[gold.sum():] = 0.25
    student = LogisticRegression(max_iter=250)
    student.fit(vectorizer.transform(texts), targets, sample_weight=weights)

    # Audit hidden labels only after both thresholds and predictions are fixed.
    validation = cleaner.transform(valid[["lyrics"]]).lyrics_processed
    features = vectorizer.transform(validation)
    report = {"classes": classes.tolist(), "gold": int(gold.sum()),
              "hidden": int(hidden.sum()), "calibration": int(calibration.sum()),
              "word_cutoffs": word[2].tolist(), "character_cutoffs": letters[2].tolist(),
              "accepted": np.bincount(guesses, minlength=len(classes)).tolist(),
              "accepted_ids": train.id[hidden][accepted].tolist(),
              "correct": int((labels[hidden][accepted] == guesses).sum())}
    joblib.dump((cleaner, vectorizer, control, student, letters[3], letters[4]),
                folder / "simulation.joblib")
    save_json(folder / "audit.json", report)
    return control.predict_proba(features), student.predict_proba(features)
