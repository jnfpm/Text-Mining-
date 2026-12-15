# Transformer - fine-tuned RoBERTa / DeBERTa that reads the whole song in pieces

"""Fine-tuned pretrained transformer (PyTorch + skorch) for genre classification.

torch / transformers / skorch are imported inside fit, so the classical models
work without the GPU stack installed.
"""
import gc
import math

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, MinMaxScaler
from sklearn.utils.validation import check_is_fitted

RARE_GENRES = ['rb', 'country', 'rock']   # the genres the oversampling repeats


def class_weights(encoded, class_count, mode):
    """Loss weight per class: None, inverse frequency ('balanced') or its square root ('sqrt')."""
    if mode is None:
        return None
    if mode not in ('sqrt', 'balanced'):
        raise ValueError("class_weight must be None, 'sqrt' or 'balanced'.")
    counts = np.bincount(encoded, minlength=class_count)
    weights = counts.sum() / (class_count * np.maximum(counts, 1.0))
    if mode == 'sqrt':
        weights = np.sqrt(weights)
    return (weights / weights.mean()).astype(np.float32)


def oversample_rows(genre_of_row, genre_names, times):
    """Returns the row numbers to train on: rows of the rare genres are repeated.

    genre_of_row: the genre number of every training row
    genre_names: the genre name of each genre number
    times: how many times a rare-genre row appears (1 = no oversampling)
    """
    rows = []
    for row, genre_number in enumerate(genre_of_row):
        copies = 1
        if genre_names[genre_number] in RARE_GENRES:
            copies = times
        for copy_number in range(copies):
            rows.append(row)
    return np.array(rows)


def truncate_ids(ids, budget, mode):
    """Keep `budget` tokens: the start ('head'), or 1/4 start + 3/4 end ('head_tail', Sun et al. 2019)."""
    if mode not in ('head', 'head_tail'):
        raise ValueError("truncation must be 'head' or 'head_tail'.")
    if len(ids) <= budget:
        return ids
    if mode == 'head':
        return ids[:budget]
    head_size = budget // 4
    tail_size = budget - head_size
    return ids[:head_size] + ids[-tail_size:]


def split_into_pieces(ids, budget, max_pieces):
    """Splits a song's token ids into pieces of `budget` tokens (at most max_pieces pieces).

    Used with truncation='chunks' so RoBERTa reads the whole song, not only the start.
    """
    pieces = []
    for start in range(0, len(ids), budget):
        pieces.append(ids[start:start + budget])
        if len(pieces) == max_pieces:
            break
    if len(pieces) == 0:
        pieces.append([])     # empty lyrics still get one (empty) piece
    return pieces


def split_table(X):
    """Splits the model input into the lyrics and the number columns (None if there are none).

    The input is the table from select_model_columns (lyrics first, then number_ columns),
    or just a list of lyrics.
    """
    if not isinstance(X, pd.DataFrame):
        return list(X), None
    texts = X.iloc[:, 0].tolist()
    if X.shape[1] == 1:
        return texts, None
    return texts, X.iloc[:, 1:].to_numpy(dtype=np.float32)


class TransformerClassifier(ClassifierMixin, BaseEstimator):
    """sklearn-compatible wrapper: tokenizer + skorch NeuralNetClassifier."""

    def __init__(self, model_name='distilroberta-base', max_length=256,
                 truncation='head_tail', max_pieces=4, pooling='cls', dropout=0.1,
                 learning_rate=3e-5, weight_decay=0.01, warmup_ratio=0.06,
                 batch_size=32, max_epochs=4, patience=1, valid_fraction=0.1,
                 class_weight='sqrt', label_smoothing=0.0, oversample=1, grad_clip=1.0,
                 bf16=True, device='cuda', random_state=39, verbose=1):
        self.model_name = model_name
        self.max_length = max_length
        self.truncation = truncation    # 'head', 'head_tail' or 'chunks' (whole song in pieces)
        self.max_pieces = max_pieces    # only for 'chunks': at most this many pieces per song
        self.pooling = pooling
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.valid_fraction = valid_fraction
        self.class_weight = class_weight
        self.label_smoothing = label_smoothing
        self.oversample = oversample    # rb, country and rock songs are seen this many times per epoch
        self.grad_clip = grad_clip
        self.bf16 = bf16
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    def _encode(self, X):
        """Token ids padded to max_length, with the model's start/end tokens around them.

        Returns the encoded rows and, for every row, the number of the song it came from
        (with truncation='chunks' one song gives several rows).
        """
        texts, numbers = split_table(X)
        ids = self.tokenizer_([str(text) for text in texts], add_special_tokens=False,
                              verbose=False)['input_ids']  # no too-long warnings: we cut them below
        # Tokenizing an empty string gives just the model's start and end tokens,
        # e.g. [<s>, </s>] for RoBERTa or [CLS, SEP] for BERT.
        start_token, end_token = self.tokenizer_('')['input_ids']
        budget = self.max_length - 2

        # Decide which token pieces each song becomes
        sequences = []
        song_of_row = []
        for song_number, song_ids in enumerate(ids):
            if self.truncation == 'chunks':
                pieces = split_into_pieces(song_ids, budget, self.max_pieces)
            else:
                pieces = [truncate_ids(song_ids, budget, self.truncation)]
            for piece in pieces:
                sequences.append([start_token] + piece + [end_token])
                song_of_row.append(song_number)

        input_ids = np.full((len(sequences), self.max_length), self.tokenizer_.pad_token_id,
                            dtype=np.int64)
        attention_mask = np.zeros((len(sequences), self.max_length), dtype=np.int64)  # 1 = real token
        for row, sequence in enumerate(sequences):
            input_ids[row, :len(sequence)] = sequence
            attention_mask[row, :len(sequence)] = 1
        encoded = {'input_ids': input_ids, 'attention_mask': attention_mask}
        song_of_row = np.array(song_of_row)

        # Song statistics, scaled to 0-1, repeated for every piece of the same song
        if numbers is not None:
            encoded['numbers'] = self.number_scaler_.transform(numbers)[song_of_row].astype(np.float32)
        return encoded, song_of_row

    def fit(self, X, y):
        import torch
        from skorch import NeuralNetClassifier
        from skorch.callbacks import EarlyStopping, GradientNormClipping, LRScheduler
        from skorch.dataset import ValidSplit
        from transformers import AutoTokenizer, get_linear_schedule_with_warmup

        from .transformer_module import EpochProgressBar, TransformerModule

        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA not available: run with .venv\\Scripts\\python.exe '
                               '(torch CUDA build, see requirements-gpu.txt).')
        # Free GPU memory left by the previous search candidate.
        gc.collect()
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.manual_seed(self.random_state)

        self.label_encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.label_encoder_.classes_
        genre_numbers = self.label_encoder_.transform(y).astype(np.int64)
        self.tokenizer_ = AutoTokenizer.from_pretrained(self.model_name)

        # Each row (a song, or a piece of a song) gets its song's genre
        # shortcut: with 'chunks', pieces of one song can fall on both sides of skorch's
        # early-stopping split; only early stopping is affected, not our validation scores
        texts, numbers = split_table(X)
        self.number_of_numbers_ = 0
        if numbers is not None:
            self.number_scaler_ = MinMaxScaler().fit(numbers)
            self.number_of_numbers_ = numbers.shape[1]
        inputs, song_of_row = self._encode(X)
        encoded = genre_numbers[song_of_row]

        # Oversampling: repeat the rows of the rare genres, so the model sees them more often
        # shortcut: copies of one song can fall on both sides of skorch's early-stopping
        # split; only early stopping is affected, not our validation scores
        if self.oversample > 1:
            rows = oversample_rows(encoded, self.classes_, self.oversample)
            for name in inputs:
                inputs[name] = inputs[name][rows]
            encoded = encoded[rows]

        train_rows = len(encoded) * (1 - self.valid_fraction)
        total_steps = self.max_epochs * math.ceil(train_rows / self.batch_size)
        weights = class_weights(encoded, len(self.classes_), self.class_weight)
        if weights is not None:
            weights = torch.tensor(weights)

        # Callbacks are small extras skorch runs during training
        callbacks = []
        if self.verbose:
            callbacks.append(('progress', EpochProgressBar(self.max_epochs)))
        # Learning rate rises linearly during warmup, then falls linearly to 0
        learning_rate_schedule = LRScheduler(
            get_linear_schedule_with_warmup, step_every='batch',
            num_warmup_steps=int(self.warmup_ratio * total_steps),
            num_training_steps=total_steps)
        callbacks.append(('lr_schedule', learning_rate_schedule))
        # Gradient clipping stops one bad batch from making a huge update
        callbacks.append(('clip', GradientNormClipping(self.grad_clip)))
        # Stop when the validation loss gets worse, and keep the best epoch
        callbacks.append(('early_stopping', EarlyStopping(patience=self.patience, load_best=True)))
        self.net_ = NeuralNetClassifier(
            TransformerModule,
            module__model_name=self.model_name,
            module__num_classes=len(self.classes_),
            module__dropout=self.dropout,
            module__pooling=self.pooling,
            module__bf16=self.bf16,
            module__number_of_numbers=self.number_of_numbers_,
            criterion=torch.nn.CrossEntropyLoss,
            criterion__label_smoothing=self.label_smoothing,
            criterion__weight=weights,
            optimizer=torch.optim.AdamW,
            optimizer__weight_decay=self.weight_decay,
            lr=self.learning_rate,
            batch_size=self.batch_size,
            iterator_train__shuffle=True,
            iterator_valid__batch_size=self.batch_size * 2,
            max_epochs=self.max_epochs,
            train_split=ValidSplit(self.valid_fraction, stratified=True,
                                   random_state=self.random_state),
            callbacks=callbacks,
            device=self.device,
            classes=np.arange(len(self.classes_)),
            verbose=self.verbose,
        )
        if self.verbose:
            print(f'[neural] {self.model_name} | {len(encoded):,} rows | max_length={self.max_length} '
                  f'| up to {self.max_epochs} epochs | device={self.device}', flush=True)
        self.net_.fit(inputs, encoded)
        # Keep the per-epoch losses for the report.
        self.history_ = []
        for epoch in self.net_.history:
            self.history_.append({
                'epoch': epoch['epoch'],
                'train_loss': epoch['train_loss'],
                'valid_loss': epoch['valid_loss'],
                'valid_acc': epoch['valid_acc'],
                'dur': epoch['dur'],
            })

        # Training is over: drop what only training needs, so a saved model is ~4x smaller
        # (the optimizer's memory of past updates, the learning rate schedule that points
        # to it and early stopping's copy of the best weights)
        self.net_.initialize_optimizer()
        for name, callback in self.net_.callbacks_:
            if name == 'early_stopping':
                callback.best_model_weights_ = None
            if name == 'lr_schedule':
                callback.lr_scheduler_ = None
        return self

    def predict_proba(self, X):
        """Returns one probability per genre for every song."""
        check_is_fitted(self, 'net_')
        inputs, song_of_row = self._encode(X)
        row_probabilities = self.net_.predict_proba(inputs)

        # Average the probabilities of all the pieces of the same song
        number_of_songs = song_of_row.max() + 1
        song_probabilities = np.zeros((number_of_songs, row_probabilities.shape[1]))
        pieces_per_song = np.zeros(number_of_songs)
        for row, song_number in enumerate(song_of_row):
            song_probabilities[song_number] += row_probabilities[row]
            pieces_per_song[song_number] += 1
        return song_probabilities / pieces_per_song[:, None]

    def predict(self, X):
        """Returns the genre with the highest probability for every song."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class TransformerModel:
    """Gives the transformer the same build_features / build_classifier methods
    as the classical models, so ClassificationModel can use any of them."""

    reads_table = True     # gets the cleaned lyrics + number columns, not a word matrix

    def __init__(self, **parameters):
        self.parameters = parameters
        TransformerClassifier(**parameters)  # fail fast on unknown names

    def build_features(self):
        return FunctionTransformer(validate=False)  # the classifier tokenizes raw text itself

    def build_classifier(self):
        return TransformerClassifier(**self.parameters)
