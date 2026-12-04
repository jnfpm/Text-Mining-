# MLP neural network - a small feed-forward network (skorch + PyTorch)
#
# Its input is a table of numbers made by preprocessing_pipeline.LyricsFeatures:
# an embedding of the lyrics (TF-IDF, Word2Vec or RoBERTa) plus, optionally,
# the song statistics and the genre word shares.

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder

from .neural_network import class_weights


def build_network(number_of_inputs, hidden_size, number_of_genres, dropout):
    """Returns a PyTorch network: input -> hidden layer -> hidden layer -> one score per genre."""
    from torch import nn

    return nn.Sequential(
        nn.Linear(number_of_inputs, hidden_size),
        nn.ReLU(),                 # activation function: lets the network learn non-linear patterns
        nn.Dropout(dropout),       # randomly switches off neurons so the network doesn't overfit
        nn.Linear(hidden_size, hidden_size // 2),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_size // 2, number_of_genres),
    )


class MLPClassifier(ClassifierMixin, BaseEstimator):
    """sklearn-style wrapper around a skorch network, so it works in a Pipeline and in the search."""

    def __init__(self, hidden_size=512, dropout=0.3, learning_rate=1e-3, batch_size=256,
                 max_epochs=30, patience=3, class_weight='sqrt', random_state=39, verbose=1):
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.class_weight = class_weight
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y):
        import torch
        from skorch import NeuralNetClassifier
        from skorch.callbacks import EarlyStopping

        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            device = 'cuda'
        else:
            device = 'cpu'

        # The network needs genre numbers (0..5), not genre names
        self.label_encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.label_encoder_.classes_
        genre_numbers = self.label_encoder_.transform(y).astype(np.int64)

        weights = class_weights(genre_numbers, len(self.classes_), self.class_weight)
        if weights is not None:
            weights = torch.tensor(weights)

        network = build_network(X.shape[1], self.hidden_size, len(self.classes_), self.dropout)
        self.net_ = NeuralNetClassifier(
            network,
            criterion=torch.nn.CrossEntropyLoss,
            criterion__weight=weights,
            optimizer=torch.optim.AdamW,
            lr=self.learning_rate,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            iterator_train__shuffle=True,
            # stop when the validation loss stops improving, keep the best epoch
            callbacks=[('early_stopping', EarlyStopping(patience=self.patience, load_best=True))],
            device=device,
            verbose=self.verbose,
        )
        # skorch shows one line per epoch: train loss, validation loss and accuracy
        self.net_.fit(np.asarray(X, dtype=np.float32), genre_numbers)
        return self

    def predict_proba(self, X):
        """Returns one probability per genre for every song."""
        # skorch applies softmax itself (because the loss is CrossEntropyLoss)
        return self.net_.predict_proba(np.asarray(X, dtype=np.float32))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class MLPModel:
    """Gives the MLP the same build_features / build_classifier methods as the other models."""

    def __init__(self, embedding='tfidf', add_statistics=True, add_genre_words=True,
                 hidden_size=512, dropout=0.3, learning_rate=1e-3, batch_size=256,
                 max_epochs=30, patience=3, class_weight='sqrt', random_state=39):
        self.embedding = embedding
        self.add_statistics = add_statistics
        self.add_genre_words = add_genre_words
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.class_weight = class_weight
        self.random_state = random_state

    def build_features(self):
        # imported here: preprocessing_pipeline imports the models package (circular import)
        from preprocessing_pipeline import LyricsFeatures

        return LyricsFeatures(self.embedding, self.add_statistics, self.add_genre_words)

    def build_classifier(self):
        return MLPClassifier(self.hidden_size, self.dropout, self.learning_rate,
                             self.batch_size, self.max_epochs, self.patience,
                             self.class_weight, self.random_state)
