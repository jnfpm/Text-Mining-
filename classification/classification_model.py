# Classification model - train a transformer on the lyrics, predict genres and score them

import copy
import gc
import json
import random
import time

import joblib
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from classification.config import CHECKPOINTS, GENRES
from classification.preprocessing_pipeline import PreprocessingPipeline
from models.song_network import GenreNetwork, genre_weights
from models.song_reader import SongReader
from models.stack import RobertaStack

WARMUP_SHARE = 0.06         # the learning rate grows during the first 6% of the updates
GRADIENT_CLIP = 1.0         # limit the size of each update so training stays stable
BIAS_STEPS = [0.4, 0.2, 0.1, 0.05]
MIN_SONGS_FOR_BIAS = 20


# --- Small helpers ---

def set_seed(seed):
    """Fix every random number generator so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def genre_numbers(frame):
    """Turn the tag column into numbers 0-5, in the order of GENRES."""
    return np.searchsorted(GENRES, frame["tag"].to_numpy())


def fix_dimensions(settings):
    """Choose the passage length, number of passages and batch size for a reading mode.

    head_tail reads one passage; chunks and overlap read four passages of 256 tokens.
    The batch size keeps the model inside the 16 GB of the laptop GPU.
    """
    settings = copy.deepcopy(settings)
    if settings["reading"] == "head_tail":
        settings["pieces"] = 1
    else:
        settings["length"] = 256
        settings["pieces"] = 4
    settings["batch"] = 4
    if settings["length"] * settings["pieces"] <= 512:
        settings["batch"] = 8
    if settings["model"] in ("deberta", "xlmr"):
        settings["batch"] = settings["batch"] // 2
    return settings


def save_json(data, path):
    """Save a dictionary as a readable JSON file."""
    with open(path, "w", encoding="utf-8") as json_file:
        json.dump(data, json_file, indent=2)


def load_json(path):
    """Read a JSON file into a dictionary."""
    with open(path, encoding="utf-8") as json_file:
        return json.load(json_file)


def free_gpu_memory():
    """Give the GPU memory of a finished model back before the next one starts."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --- Building, training and using one transformer ---

def build_model(settings, device):
    """Create the cleaning, the reader (tokenizer) and the network for one set of settings."""
    cleaning = PreprocessingPipeline(**settings["cleaning"])
    reader = SongReader(settings)
    network = GenreNetwork(settings, reader.pad, len(GENRES)).to(device)
    return {"settings": settings, "cleaning": cleaning, "reader": reader, "network": network}


def prepare_ids(model, lyrics):
    """Clean the lyrics and turn them into padded token ids."""
    cleaned = model["cleaning"].transform(lyrics)
    return model["reader"].transform(cleaned)


def predict_ids(network, ids, batch_size, deadline=None, keep_vectors=False):
    """Return the genre probabilities (and optionally the song vectors) of every song."""
    device = next(network.parameters()).device
    network.eval()
    all_probabilities = []
    all_vectors = []
    with torch.no_grad():
        for start in tqdm(range(0, len(ids), batch_size), desc="Predicting",
                          leave=False, disable=len(ids) < 500):
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("The time budget ran out while predicting.")
            batch = torch.as_tensor(ids[start:start + batch_size], device=device)
            log_probabilities = network(batch)
            all_probabilities.append(log_probabilities.exp().cpu().numpy())
            if keep_vectors:
                all_vectors.append(network.song_vectors.cpu().numpy())
    probabilities = np.vstack(all_probabilities)
    if keep_vectors:
        return probabilities, np.vstack(all_vectors)
    return probabilities


def predict_songs(model, lyrics, keep_vectors=False):
    """Clean, tokenize and score a list of lyrics with a trained model."""
    ids = prepare_ids(model, lyrics)
    return predict_ids(model["network"], ids, model["settings"]["batch"], keep_vectors=keep_vectors)


def make_loss_weights(settings, train_labels, device):
    """Class weights for the "weighted" objective, or None for plain cross-entropy."""
    if settings["objective"] == "weighted":
        return genre_weights(train_labels, len(GENRES)).to(device)
    return None


def train_one_epoch(network, loader, optimizer, scheduler, loss_weights, deadline, epoch):
    """One pass over the training songs. Returns the mean training loss."""
    network.train()
    device = next(network.parameters()).device
    total_loss = 0.0
    for ids, labels in tqdm(loader, desc=f"Epoch {epoch}", leave=False):
        if time.monotonic() > deadline:
            raise TimeoutError("The time budget ran out during training.")
        log_probabilities = network(ids.to(device))
        loss = F.nll_loss(log_probabilities, labels.to(device), weight=loss_weights)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), GRADIENT_CLIP)
        optimizer.step()
        scheduler.step()
        total_loss = total_loss + loss.item()
    return total_loss / len(loader)


def train_transformer(settings, train, valid, device, hours):
    """Fine-tune a transformer on the training songs and keep its best epoch.

    After every epoch the validation macro F1 is measured; the weights of the best
    epoch are kept. If the time budget runs out, the best finished epoch is kept.
    returns (model, validation probabilities, history of the epochs)
    """
    deadline = time.monotonic() + hours * 3600
    set_seed(settings["seed"])
    model = build_model(settings, device)
    network = model["network"]

    train_ids = prepare_ids(model, train["lyrics"])
    valid_ids = prepare_ids(model, valid["lyrics"])
    train_labels = genre_numbers(train)
    valid_labels = genre_numbers(valid)

    dataset = TensorDataset(torch.as_tensor(train_ids), torch.as_tensor(train_labels))
    shuffler = torch.Generator().manual_seed(settings["seed"])
    # num_workers=0: the songs are already in memory, extra processes only slow Windows down
    loader = DataLoader(dataset, batch_size=settings["batch"], shuffle=True,
                        generator=shuffler, num_workers=0)

    optimizer = torch.optim.AdamW(network.parameters(), lr=settings["lr"])
    total_steps = len(loader) * settings["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_SHARE * total_steps), total_steps)
    loss_weights = make_loss_weights(settings, train_labels, device)

    history = []
    best_score = -1.0
    best_weights = None
    best_probabilities = None
    for epoch in range(1, settings["epochs"] + 1):
        try:
            train_loss = train_one_epoch(network, loader, optimizer, scheduler,
                                         loss_weights, deadline, epoch)
            probabilities = predict_ids(network, valid_ids, settings["batch"], deadline)
        except TimeoutError:
            if best_weights is None:
                raise
            print("Time budget reached: keeping the best finished epoch.")
            break

        score = f1_score(valid_labels, probabilities.argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_f1_macro": score})
        print(f"Epoch {epoch}   training loss {train_loss:.4f}   validation macro F1 {score:.4f}")
        if score > best_score:
            best_score = score
            best_probabilities = probabilities
            # Copy the weights to the CPU so the next epoch cannot change them
            best_weights = {}
            for name, values in network.state_dict().items():
                best_weights[name] = values.detach().cpu().clone()

    network.load_state_dict(best_weights)
    return model, best_probabilities, history


def save_model(model, folder):
    """Save the weights and the settings needed to rebuild the model."""
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model["network"].state_dict(), folder / "weights.pt")
    save_json(model["settings"], folder / "final_settings.json")


def load_model(folder, device):
    """Rebuild a saved model from final_settings.json and weights.pt."""
    settings = load_json(folder / "final_settings.json")
    model = build_model(settings, device)
    weights = torch.load(folder / "weights.pt", map_location=device, weights_only=True)
    model["network"].load_state_dict(weights)
    model["network"].eval()
    return model


# --- The RoBERTa stack (confidence voter) ---

def train_stack(roberta_model, train, valid):
    """Build the RoBERTa stack on top of an already trained RoBERTa.

    returns (stack, validation probabilities of the stack)
    """
    train_probabilities, train_vectors = predict_songs(roberta_model, train["lyrics"], keep_vectors=True)
    valid_probabilities, valid_vectors = predict_songs(roberta_model, valid["lyrics"], keep_vectors=True)
    stack = RobertaStack(len(GENRES), roberta_model["settings"]["seed"])
    stack.fit_voters(train["lyrics"].tolist(), genre_numbers(train), train_vectors)

    # shortcut: the one confidence threshold is chosen on the validation songs that are
    # also scored with it; the holdout score stays honest because it is never used here
    voters = stack.voter_probabilities(valid_probabilities, valid["lyrics"].tolist(), valid_vectors)
    stack.fit_threshold(voters, genre_numbers(valid))
    return stack, stack.combine(voters)


def predict_stack(stack, roberta_model, lyrics):
    """Genre probabilities of the RoBERTa stack for new songs."""
    probabilities, vectors = predict_songs(roberta_model, lyrics, keep_vectors=True)
    voters = stack.voter_probabilities(probabilities, list(lyrics), vectors)
    return stack.combine(voters)


# --- One candidate of the model selection ---

def candidate_settings(name, base_settings):
    """The same settings for every candidate, only the pretrained checkpoint changes."""
    settings = copy.deepcopy(base_settings)
    if name == "modernbert":
        settings["model"] = "modernbert"
    else:
        settings["model"] = "roberta"       # "roberta" and "roberta_stack" both fine-tune RoBERTa
    settings["checkpoint"] = CHECKPOINTS[settings["model"]]
    return fix_dimensions(settings)


def train_candidate(name, settings, train, valid, device, hours):
    """Train one candidate ("modernbert", "roberta" or "roberta_stack").

    returns a dict with the model, the stack (or None) and the validation probabilities
    """
    model, probabilities, history = train_transformer(settings, train, valid, device, hours)
    stack = None
    if name == "roberta_stack":
        stack, probabilities = train_stack(model, train, valid)
    return {"name": name, "model": model, "stack": stack,
            "valid_probabilities": probabilities, "history": history}


def save_candidate(candidate, folder):
    """Save a trained candidate: weights, settings, validation probabilities and the stack."""
    save_model(candidate["model"], folder)
    np.save(folder / "validation_probabilities.npy", candidate["valid_probabilities"])
    save_json(candidate["history"], folder / "training_history.json")
    if candidate["stack"] is not None:
        joblib.dump(candidate["stack"], folder / "stack.joblib")


def load_candidate(name, folder, device):
    """Load a candidate saved with save_candidate."""
    stack = None
    if name == "roberta_stack":
        stack = joblib.load(folder / "stack.joblib")
    return {"name": name, "model": load_model(folder, device), "stack": stack,
            "valid_probabilities": np.load(folder / "validation_probabilities.npy"),
            "history": load_json(folder / "training_history.json")}


def predict_candidate(candidate, lyrics):
    """Genre probabilities of a trained candidate for new songs."""
    if candidate["stack"] is not None:
        return predict_stack(candidate["stack"], candidate["model"], lyrics)
    return predict_songs(candidate["model"], lyrics)


# --- Per-genre bias: shift the decision towards the small genres ---

def fit_bias(probabilities, labels):
    """Find one multiplier per genre that raises the macro F1 (coordinate search).

    Plain argmax favours pop and rap; a bigger multiplier lets rb and country win
    more often. Each genre is moved up and down by smaller and smaller steps.
    """
    log_offsets = np.zeros(len(GENRES))
    songs_per_genre = np.bincount(labels, minlength=len(GENRES))
    best_score = f1_score(labels, probabilities.argmax(1), average="macro")
    for step in BIAS_STEPS:
        for genre in range(len(GENRES)):
            if songs_per_genre[genre] < MIN_SONGS_FOR_BIAS:
                continue
            start_value = log_offsets[genre]
            for change in [-step, step]:
                candidate = log_offsets.copy()
                candidate[genre] = start_value + change
                predicted = (probabilities * np.exp(candidate)).argmax(1)
                score = f1_score(labels, predicted, average="macro")
                if score > best_score:
                    best_score = score
                    log_offsets = candidate
    bias = np.exp(log_offsets)
    return bias / bias.mean()


def apply_bias(probabilities, bias):
    """Return the predicted genre numbers after multiplying by the per-genre bias."""
    return (probabilities * bias).argmax(1)


def cross_fit_bias(probabilities, labels, folds):
    """Score the bias honestly: fit it on four validation folds, predict the fifth.

    returns (cross-fitted macro F1, bias fitted on all validation songs)
    The final bias is only kept when the cross-fitted score beats plain argmax.
    """
    predicted = np.zeros(len(labels), dtype=int)
    for fold in np.unique(folds):
        is_held_out = folds == fold
        bias = fit_bias(probabilities[~is_held_out], labels[~is_held_out])
        predicted[is_held_out] = apply_bias(probabilities[is_held_out], bias)
    bias_score = f1_score(labels, predicted, average="macro")
    plain_score = f1_score(labels, probabilities.argmax(1), average="macro")
    if bias_score > plain_score:
        return bias_score, fit_bias(probabilities, labels)
    return plain_score, np.ones(len(GENRES))


# --- Metrics ---

def describe_predictions(true_labels, predicted_labels):
    """Accuracy, macro F1 and per-genre precision, recall, F1, missed and extra songs."""
    report = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "f1_macro": float(f1_score(true_labels, predicted_labels, average="macro")),
        "f1_weighted": float(f1_score(true_labels, predicted_labels, average="weighted")),
        "balanced_accuracy": float(balanced_accuracy_score(true_labels, predicted_labels)),
    }
    genre_range = list(range(len(GENRES)))
    table = confusion_matrix(true_labels, predicted_labels, labels=genre_range)
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels, predicted_labels, labels=genre_range, zero_division=0)
    report["confusion"] = table.tolist()
    report["per_genre"] = {}
    for genre in genre_range:
        report["per_genre"][GENRES[genre]] = {
            "precision": float(precision[genre]),
            "recall": float(recall[genre]),
            "f1": float(f1[genre]),
            "support": int(support[genre]),
            "missed": int(support[genre] - table[genre, genre]),          # songs of this genre given another genre
            "extra": int(table[:, genre].sum() - table[genre, genre]),    # other songs given this genre
        }
    return report
