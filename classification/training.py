import gc
import json
import random
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import (
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from classification.config import CHECKPOINTS, GENRES, MODEL_FOLDER
from classification.preprocessing import make_cleaning
from classification.song_network import GenreNetwork, genre_weights
from classification.song_reader import SongReader

WARMUP_SHARE = 0.06         # the learning rate grows during the first 6% of the updates
GRADIENT_CLIP = 1.0         # limit the size of each update so training stays stable
# --- Small helpers ---

def set_seed(seed):
    """fix every random number generator so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def genre_numbers(frame):
    """turn the tag column into numbers 0-5, in the order of genres."""
    return np.searchsorted(GENRES, frame["tag"].to_numpy())


def copy_settings(settings):
    """return a new settings dictionary, so changing it never changes the original one."""
    new_settings = dict(settings)
    new_settings["cleaning"] = dict(settings["cleaning"])
    return new_settings


def fix_dimensions(settings):
    """choose the passage length, number of passages and batch size for a reading mode.

    head_tail reads one passage; chunks and overlap read four passages of 256 tokens.
    the batch size keeps the model inside the 16 gb of the laptop gpu.
    """
    settings = copy_settings(settings)
    if settings["reading"] == "head_tail":
        settings["pieces"] = 1
    else:
        settings["length"] = 256
        settings["pieces"] = 4
    settings["batch"] = 4
    if settings["length"] * settings["pieces"] <= 512:
        settings["batch"] = 8
    return settings


def save_json(data, path):
    """save a dictionary as a readable json file."""
    with open(path, "w", encoding="utf-8") as json_file:
        json.dump(data, json_file, indent=2)


def load_json(path):
    """read a json file into a dictionary."""
    with open(path, encoding="utf-8") as json_file:
        return json.load(json_file)


def free_gpu_memory():
    """give the gpu memory of a finished model back before the next one starts."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --- Building, training and using one transformer ---

def build_model(settings, device):
    """create the cleaning, the reader (tokenizer) and the network for one set of settings."""
    cleaning = make_cleaning(settings["cleaning"])
    reader = SongReader(settings)
    network = GenreNetwork(settings, reader.pad, len(GENRES)).to(device)
    return {"settings": settings, "cleaning": cleaning, "reader": reader, "network": network}


def prepare_ids(model, lyrics):
    """clean the lyrics and turn them into padded token ids."""
    cleaned = model["cleaning"].transform(lyrics)
    return model["reader"].transform(cleaned)


def predict_ids(network, ids, batch_size, deadline=None, keep_vectors=False):
    """return the genre probabilities (and optionally the song vectors) of every song."""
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
    """clean, tokenize and score a list of lyrics with a trained model."""
    ids = prepare_ids(model, lyrics)
    return predict_ids(model["network"], ids, model["settings"]["batch"], keep_vectors=keep_vectors)


def make_loss_weights(settings, train_labels, device):
    """class weights for the "weighted" objective, or none for plain cross-entropy."""
    if settings["objective"] == "weighted":
        return genre_weights(train_labels, len(GENRES)).to(device)
    return None


def train_one_epoch(network, loader, optimizer, scheduler, loss_weights, deadline, epoch):
    """one pass over the training songs. returns the mean training loss."""
    network.train()
    device = next(network.parameters()).device
    total_loss = 0.0
    denominator = 0.0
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
        mass = len(labels) if loss_weights is None else loss_weights[labels.to(device)].sum().item()
        total_loss += loss.item() * mass
        denominator += mass
    return total_loss / denominator


def validation_loss(probabilities, labels, loss_weights):
    """the loss on the validation songs, weighted like the training loss so both can be compared."""
    probabilities = torch.as_tensor(probabilities, dtype=torch.float32)
    # A tiny floor avoids log(0) for a genre the model gives no probability at all
    log_probabilities = torch.log(probabilities.clamp_min(1e-12))
    targets = torch.as_tensor(labels)
    weights = None
    if loss_weights is not None:
        weights = loss_weights.float().cpu()
    loss = F.nll_loss(log_probabilities, targets, weight=weights)
    return loss.item()


def make_loader(train_ids, train_labels, settings):
    """batches of training songs in a new random order every epoch (fixed by the seed)."""
    dataset = TensorDataset(torch.as_tensor(train_ids), torch.as_tensor(train_labels))
    shuffler = torch.Generator().manual_seed(settings["seed"])
    # num_workers=0: the songs are already in memory, extra processes only slow Windows down
    return DataLoader(dataset, batch_size=settings["batch"], shuffle=True,
                      generator=shuffler, num_workers=0)


def make_optimizer(network, settings, steps_per_epoch):
    """the optimizer (adamw or rmsprop) and the learning-rate decay chosen in the settings.

    weight decay pulls the weights a little towards zero at every step, against overfitting.
    the learning rate always rises during the first 6% of the steps (warm-up), then it
    falls in a straight line ("linear"), along a cosine curve ("cosine") or stays ("constant").
    """
    if settings["optimizer"] == "rmsprop":
        optimizer = torch.optim.RMSprop(network.parameters(), lr=settings["lr"],
                                        weight_decay=settings["weight_decay"])
    else:
        optimizer = torch.optim.AdamW(network.parameters(), lr=settings["lr"],
                                      weight_decay=settings["weight_decay"])

    total_steps = steps_per_epoch * settings["epochs"]
    warmup_steps = int(WARMUP_SHARE * total_steps)
    if settings["lr_schedule"] == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    elif settings["lr_schedule"] == "constant":
        scheduler = get_constant_schedule_with_warmup(optimizer, warmup_steps)
    else:
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    return optimizer, scheduler


def copy_weights(network):
    """copy the weights to the cpu, so the next epoch cannot change them."""
    weights = {}
    for name, values in network.state_dict().items():
        weights[name] = values.detach().cpu().clone()
    return weights


def train_transformer(settings, train, valid, device, deadline, folder):
    """fine-tune a transformer on the training songs and keep its best epoch.

    after every epoch the validation loss and macro f1 are measured; the weights of the best
    epoch are kept. if the time budget runs out, the best finished epoch is kept.
    returns (model, validation probabilities, history of the epochs)
    """
    check_time(deadline)
    set_seed(settings["seed"])
    model = build_model(settings, device)
    network = model["network"]

    train_ids = prepare_ids(model, train["lyrics"])
    check_time(deadline)
    valid_ids = prepare_ids(model, valid["lyrics"])
    train_labels = genre_numbers(train)
    valid_labels = genre_numbers(valid)

    loader = make_loader(train_ids, train_labels, settings)
    optimizer, scheduler = make_optimizer(network, settings, len(loader))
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
        valid_loss = validation_loss(probabilities, valid_labels, loss_weights)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": valid_loss,
                        "validation_f1_macro": score})
        print(f"Epoch {epoch}   training loss {train_loss:.4f}   validation loss {valid_loss:.4f}   "
              f"validation macro F1 {score:.4f}")
        if score > best_score:
            best_score = score
            best_probabilities = probabilities
            best_weights = copy_weights(network)
            save_model(model, folder)
            np.save(folder / "validation_probabilities.npy", probabilities)
            valid[["id", "tag"]].to_csv(folder / "validation_order.csv", index=False)
        save_json(history, folder / "training_history.json")
        save_json({"planned": settings["epochs"], "completed": epoch,
                   "best": max(history, key=lambda row: row["validation_f1_macro"])["epoch"],
                   "complete": epoch == settings["epochs"]}, folder / "progress.json")

    network.load_state_dict(best_weights)
    return model, best_probabilities, history


def save_model(model, folder):
    """save the weights and the settings needed to rebuild the model."""
    if folder.resolve().is_relative_to(MODEL_FOLDER.resolve()):
        raise ValueError("The submitted model is read-only.")
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / "weights.tmp"
    torch.save(model["network"].state_dict(), temporary)
    temporary.replace(folder / "weights.pt")
    save_json(model["settings"], folder / "final_settings.json")


def load_model(folder, device):
    """rebuild a saved model from final_settings.json and weights.pt."""
    settings = load_json(folder / "final_settings.json")
    local = dict(settings)
    if (folder / "encoder").is_dir():
        local.update(checkpoint=str(folder / "encoder"), local_weights=True)
    model = build_model(local, device)
    model["settings"] = settings
    weights = torch.load(folder / "weights.pt", map_location=device, weights_only=True)
    model["network"].load_state_dict(weights)
    model["network"].eval()
    return model


# --- One candidate of the model selection ---

def candidate_settings(name, base_settings):
    """the same settings for both candidates, only the pretrained checkpoint changes."""
    settings = copy_settings(base_settings)
    settings["model"] = name
    settings["checkpoint"] = CHECKPOINTS[name]
    return fix_dimensions(settings)


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Run budget exhausted.")


def train_candidate(settings, train, valid, device, deadline, folder):
    model, probabilities, history = train_transformer(settings, train, valid, device, deadline, folder)
    return {"name": settings["model"], "model": model, "valid_probabilities": probabilities,
            "history": history, "complete": len(history) == settings["epochs"]}


def predict_candidate(candidate, lyrics):
    """genre probabilities of a trained candidate for new songs."""
    return predict_songs(candidate["model"], lyrics)
