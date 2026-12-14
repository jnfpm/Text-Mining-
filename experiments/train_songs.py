# Lyrics - train one candidate, save its best validation checkpoint and scores

import math
import time

import joblib
import numpy as np
import torch
from scipy.special import softmax
from skorch import NeuralNet
from skorch.callbacks import Callback, GradientNormClipping
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from classification_model import ClassificationModel
from config import CHECKPOINTS
from experiments.genre_scores import cross_fit, describe, load_json, macro_score, save_json
from models import get_model
from models.lyric_training import adapt_encoder, check_time, initialize_glove, mix_excerpts
from models.song_input import SongReader
from models.song_network import GenreLoss, GenreNetwork
from preprocessing_pipeline import PreprocessingPipeline, select_model_columns


class TrainingProgress(Callback):
    """Update TensorBoard, the terminal and the learning rate after each batch."""

    def __init__(self, total, settings, deadline, writer):
        """Keep the original learning rate and the number of updates planned."""
        self.total = total
        self.settings = settings
        self.deadline = deadline
        self.writer = writer
        self.step = 0
        self.average = None

    def on_epoch_begin(self, net, dataset_train, **kwargs):
        """Show one progress bar per pass through the training songs."""
        batches = math.ceil(len(dataset_train) / net.batch_size)
        self.bar = tqdm(total=batches, desc=f"Epoch {len(net.history)}", leave=False)

    def update_rate(self, net):
        """Warm up transformer training, then decay the learning rate."""
        progress = self.step / self.total
        factor = min(progress / 0.06, (1 - progress) / 0.94)
        if self.settings["objective"] == "average":
            factor = max(0.1, factor)
        for group in net.optimizer_.param_groups:
            group["lr"] = self.settings["lr"] * factor

    def on_batch_end(self, net, loss, **kwargs):
        """Track batch loss and sample late weights from the same training run."""
        self.step += 1
        check_time(self.deadline)
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError("Non-finite training loss")
        self.bar.update()
        if self.step % 20 == 1:
            self.bar.set_postfix(loss=f"{value:.3f}")
            self.writer.add_scalar("batch/loss", value, self.step)
            self.writer.add_scalar("batch/lr", net.optimizer_.param_groups[0]["lr"], self.step)
        if self.settings["model"] in CHECKPOINTS:
            self.update_rate(net)
        if self.settings["objective"] == "average" and self.step >= self.total * 2 / 3:
            if (self.total - self.step) % max(1, self.total // 12) == 0:
                if self.average is None:
                    self.average = torch.optim.swa_utils.AveragedModel(net.module_, device="cpu")
                self.average.update_parameters(net.module_)

    def on_epoch_end(self, net, **kwargs):
        """Close the epoch bar before reporting scores."""
        self.bar.close()


def predict_network(model, inputs, batch_size, deadline, collect=False):
    """Predict in small batches, optionally saving the final song vectors."""
    device = next(model.parameters()).device
    model.eval()
    probabilities = []
    features = []
    rows = len(inputs["ids"])
    with torch.no_grad():
        starts = tqdm(range(0, rows, batch_size), desc="Predicting", disable=rows < 500)
        for start in starts:
            check_time(deadline)
            batch = {}
            for key, values in inputs.items():
                batch[key] = torch.as_tensor(values[start:start + batch_size], device=device)
            scores = model(**batch)
            probabilities.append(scores.softmax(1).cpu().numpy())
            if collect:
                features.append(model.features.cpu().numpy())
    if collect:
        return np.vstack(probabilities), np.vstack(features)
    return np.vstack(probabilities), None


def make_net(model, settings, targets, device, progress):
    """Use skorch with no internal split. The same external songs score every epoch."""
    counts = torch.tensor(np.bincount(targets), dtype=torch.float32)
    optimizer = torch.optim.AdamW
    if settings["model"] == "han":
        optimizer = torch.optim.RMSprop
    return NeuralNet(
        model, criterion=GenreLoss(settings["objective"], counts),
        optimizer=optimizer, lr=settings["lr"], max_epochs=1,
        batch_size=settings["batch"], iterator_train__shuffle=True,
        device=device, train_split=None, verbose=0,
        callbacks=[("clipping", GradientNormClipping(1.0)), ("progress", progress)],
    )


def save_weights(model, path):
    """Keep the previous checkpoint intact until the new weights are on disk."""
    temporary = path.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)


def score_epochs(net, training, targets, valid, actual, progress, folder):
    """Keep the highest raw validation macro F1, with three epochs of patience."""
    best = -1
    best_epoch = 0
    history = []
    settings = progress.settings
    for epoch in range(1, settings["epochs"] + 1):
        try:
            net.partial_fit(training, targets)
            probabilities, _ = predict_network(net.module_, valid, net.batch_size,
                                               progress.deadline)
        except TimeoutError:
            if best_epoch == 0:
                raise
            break
        score = macro_score(actual, probabilities.argmax(1), probabilities.shape[1])
        loss = float(net.history[-1, "train_loss"])
        valid_loss = -np.log(probabilities[np.arange(len(actual)), actual].clip(1e-12)).mean()
        history.append({"epoch": epoch, "train_loss": loss,
                        "validation_loss": float(valid_loss), "f1_macro": score})
        for name, value in history[-1].items():
            if name != "epoch":
                progress.writer.add_scalar("epoch/" + name, value, epoch)
        progress.writer.flush()
        save_json(folder / "epochs.json", history)
        print(f"Epoch {epoch}   loss {loss:.4f}   validation macro F1 {score:.4f}")
        if score > best:
            best, best_epoch = score, epoch
            best_probabilities = probabilities
            save_weights(net.module_, folder / "weights.pt")
        if epoch - best_epoch >= 3:
            break

    if progress.average is not None and time.monotonic() < progress.deadline:
        model = progress.average.module.to(net.device)
        try:
            probabilities, _ = predict_network(model, valid, net.batch_size, progress.deadline)
            score = macro_score(actual, probabilities.argmax(1), probabilities.shape[1])
            save_weights(model, folder / "averaged.pt")
            history.append({"epoch": "average", "f1_macro": score})
            if score > best:
                best_epoch = "average"
                best_probabilities = probabilities
                save_weights(model, folder / "weights.pt")
        except TimeoutError:
            print("Time limit during weight averaging. Keeping best completed epoch.")
    return best_probabilities, {"chosen_epoch": best_epoch, "history": history}


def train_neural(settings, train, valid, classes, folder, device, writer, deadline):
    """Prepare song-level inputs, train with skorch and save the fitted reader."""
    preprocessing = PreprocessingPipeline(**settings["cleaning"])
    experiment = ClassificationModel(None, preprocessing)
    train_table, valid_table = experiment.prepare_songs(train, valid)
    reader = SongReader(settings).fit(train_table)
    train_inputs, _ = reader.transform(train_table)
    valid_inputs, coverage = reader.transform(valid_table)
    width = train_inputs["numbers"].shape[1]
    joblib.dump((preprocessing, reader, width), folder / "reader.joblib")
    model = GenreNetwork(settings, reader, len(classes), width).to(device)
    targets = np.searchsorted(classes, train.tag.to_numpy())
    actual = np.searchsorted(classes, valid.tag.to_numpy())

    if settings["model"] == "han" and settings["glove"]:
        initialize_glove(model.text.embedding, train_inputs["ids"], device, writer, deadline)
    if settings["objective"] == "adapt":
        adapt_encoder(model, reader, train_inputs["ids"], writer, deadline)
    labels = targets
    if settings["objective"] == "mix":
        train_inputs, labels = mix_excerpts(train_inputs, targets, train.group.to_numpy(),
                                            reader, classes, settings["seed"])

    steps = math.ceil(len(labels) / settings["batch"]) * settings["epochs"]
    progress = TrainingProgress(steps, settings, deadline, writer)
    net = make_net(model, settings, targets, device, progress)
    probabilities, info = score_epochs(net, train_inputs, labels, valid_inputs,
                                       actual, progress, folder)
    return probabilities, coverage, info


def train_svm(settings, train, valid, folder):
    """Fit the TF-IDF vocabulary, weights and SVM only on training lyrics."""
    model = get_model("tfidf", C=settings["C"], class_weight=settings["balance"],
                      ngram_range=(1, settings["words"]), max_features=settings["features"],
                      random_state=settings["seed"], dual=True)
    cleaning = PreprocessingPipeline(**settings["cleaning"])
    pipeline = ClassificationModel(model, cleaning).build_pipeline()
    pipeline.set_params(features__text__char_ngrams=settings["letters"])
    pipeline.fit(train[["lyrics"]], train.tag)
    joblib.dump(pipeline, folder / "svm.joblib")
    margins = pipeline.decision_function(valid[["lyrics"]])
    np.save(folder / "margins.npy", margins)
    return softmax(margins, axis=1), None, {}


def save_validation(folder, valid, classes, probabilities, coverage, writer):
    """Align the label order, fit decisions out of fold and keep replayable scores."""
    actual = np.searchsorted(classes, valid.tag.to_numpy())
    scores, rule, chosen = cross_fit(probabilities, actual, valid.fold.to_numpy())
    metrics = describe(valid, probabilities, chosen, classes, coverage)
    np.savez_compressed(folder / "validation.npz", ids=valid.id.to_numpy(),
                        classes=classes, probabilities=probabilities, chosen=chosen,
                        actual=actual, groups=valid.group.to_numpy(), folds=valid.fold.to_numpy())
    for method, score in scores.items():
        writer.add_scalar("validation/" + method, score, 0)
    for label, results in metrics["per_genre"].items():
        writer.add_scalar("genre_f1/" + label, results["f1"], 0)
    return {"rule": rule, "scores": scores, "metrics": metrics}


def fit_trial(settings, train, valid, folder, device, deadline):
    """Train one trial and preserve all results needed after selection."""
    started = time.monotonic()
    torch.manual_seed(settings["seed"])
    np.random.seed(settings["seed"])
    classes = np.array(sorted(valid.tag.unique()))
    if set(classes) != set(train.tag.unique()):
        raise ValueError("Training and validation must contain the same genres.")
    save_json(folder / "settings.json", settings)
    with SummaryWriter(str(folder / "events")) as writer:
        writer.add_text("configuration", str(settings))
        if settings["model"] == "tfidf":
            probabilities, coverage, info = train_svm(settings, train, valid, folder)
        else:
            probabilities, coverage, info = train_neural(
                settings, train, valid, classes, folder, device, writer, deadline)
        if coverage is not None:
            np.save(folder / "coverage.npy", coverage)
        report = save_validation(folder, valid, classes, probabilities, coverage, writer)
    report.update(info)
    report["training_songs"] = len(train)
    report["seconds"] = round(time.monotonic() - started, 2)
    save_json(folder / "validation.json", report)
    return report


class SavedModel:
    """Reload a finalist without any training or access to holdout labels."""

    def __init__(self, folder, device):
        """Restore the fitted pipeline or the PyTorch weights and tokenizer."""
        self.settings = load_json(folder / "settings.json")
        self.network = None
        if self.settings["model"] == "tfidf":
            self.svm = joblib.load(folder / "svm.joblib")
            return
        self.cleaning, self.reader, width = joblib.load(folder / "reader.joblib")
        classes = np.load(folder / "validation.npz")["classes"]
        self.network = GenreNetwork(self.settings, self.reader, len(classes), width)
        weights = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        self.network.load_state_dict(weights)
        self.network.to(device).eval()

    def prepare(self, frame):
        """Apply the exact same fitted transformations as in training."""
        cleaned = self.cleaning.transform(frame[["lyrics"]])
        return self.reader.transform(select_model_columns(cleaned))

    def predict(self, frame, deadline, collect=False):
        """Return probabilities, token coverage and optional song representations."""
        if self.network is None:
            vectors = self.svm[:-1].transform(frame[["lyrics"]])
            margins = self.svm[-1].decision_function(vectors)
            if not collect:
                vectors = None
            return softmax(margins, axis=1), None, vectors
        inputs, coverage = self.prepare(frame)
        probabilities, features = predict_network(self.network, inputs, self.settings["batch"],
                                                   deadline, collect)
        return probabilities, coverage, features
