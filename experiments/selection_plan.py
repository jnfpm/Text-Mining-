# Lyrics - give each family a control, then try alternatives with Optuna TPE

from config import (
    CHECKPOINTS, LYRIC_OPTIONS, PREPROCESSING_SPACE, READING_OPTIONS,
    SELECTION_SEEDS, TRAINING_OPTIONS,
)


def choose_cleaning(trial):
    """Offer the same named comparisons and individual switches to every family."""
    option = trial.suggest_categorical("lyrics", list(LYRIC_OPTIONS))
    cleaning = {"n_jobs": 1, "section_roles": True, "lowercase": False}
    cleaning.update(LYRIC_OPTIONS[option])
    if option == "custom":
        for key, choices in PREPROCESSING_SPACE.items():
            name = key.removeprefix("preprocessing__")
            if name in ("remove_duplicates", "preserve_lines"):
                continue
            cleaning[name] = trial.suggest_categorical(key, choices)
        cleaning["number_discourse"] = trial.suggest_categorical("discourse", [True, False])
        cleaning["number_style"] = trial.suggest_categorical("style", [True, False])
        cleaning["word_edit"] = trial.suggest_categorical("edit", ["none", "mask", "slang"])
    return cleaning


def set_dimensions(settings):
    """Keep enough memory free on a 16 GB laptop GPU."""
    name = settings["model"]
    mode = settings["reading"]
    if name == "han":
        settings.update(length=10, pieces=60, batch=64)
        if mode == "sections":
            settings.update(length=60, pieces=10)
    elif name == "textcnn":
        settings.update(pieces=1, batch=64)
    else:
        settings["pieces"] = 1
        if mode in ("chunks", "overlap", "attention", "mean", "multihead"):
            settings.update(length=256, pieces=4)
        if mode in ("lines", "line_attention", "distinct", "counts"):
            settings.update(length=24, pieces=40)
        if mode == "sections":
            settings.update(length=128, pieces=8)
        if mode in ("sections", "verse_chorus"):
            # Route using approved roles and remove them before tokenization.
            settings["cleaning"].update(remove_section_headers=False,
                                        remove_bracket_symbols=False,
                                        strip_punctuation=False,
                                        word_form="none", remove_stopwords=False)
        settings["batch"] = 4
        if settings["length"] * settings["pieces"] <= 512:
            settings["batch"] = 8
        if name in ("deberta", "xlmr"):
            settings["batch"] //= 2
        if settings["objective"] in ("rdrop", "two_pass"):
            settings["batch"] //= 2
        if name == "longformer":
            settings.update(length=1024, batch=1)


def suggest_settings(trial, name):
    """Choose a compatible set of model, representation and training options."""
    settings = {"model": name, "cleaning": choose_cleaning(trial),
                "seed": SELECTION_SEEDS[0]}
    if name == "tfidf":
        settings.update(
            C=trial.suggest_float("C", 0.1, 4.0, log=True),
            balance=trial.suggest_categorical("balance", [None, "balanced"]),
            words=trial.suggest_categorical("words", [1, 2, 3]),
            letters=trial.suggest_categorical("letters", [True, False]),
            features=trial.suggest_categorical("features", [50000, 100000]),
        )
        return settings

    options = TRAINING_OPTIONS.copy()
    if name == "roberta":
        options.append("adapt")
    if name == "han":
        options.remove("mix")
    settings["objective"] = trial.suggest_categorical("objective", options)
    if name in CHECKPOINTS:
        settings["checkpoint"] = CHECKPOINTS[name]
        settings["lr"] = trial.suggest_float("lr", 8e-6, 4e-5, log=True)
        settings["epochs"] = trial.suggest_categorical("epochs", [2, 3])
        settings["dropout"] = trial.suggest_categorical("dropout", [0.1, 0.2])
        settings["token_pool"] = trial.suggest_categorical("token_pool", ["cls", "mean"])
        settings["reading"] = trial.suggest_categorical("reading", READING_OPTIONS)
        limits = [256, 512]
        if name in ("modernbert", "longformer"):
            limits.append(1024)
        settings["length"] = trial.suggest_categorical("length", limits)
        if name == "longformer":
            settings["reading"] = "head"
        if settings["objective"] == "adapt":
            settings["reading"] = "chunks"
    else:
        settings["lr"] = trial.suggest_float("lr", 0.0003, 0.01, log=True)
        settings["epochs"] = trial.suggest_categorical("epochs", [5, 8])
        settings["dropout"] = trial.suggest_categorical("dropout", [0.3, 0.5])
        if name == "han":
            settings["reading"] = trial.suggest_categorical("reading", ["lines", "sections"])
            settings["attention"] = trial.suggest_categorical("attention", [True, False])
            settings["glove"] = trial.suggest_categorical("glove", [True, False])
        else:
            settings["length"] = trial.suggest_categorical("length", [512, 800])
            settings["reading"] = trial.suggest_categorical("reading", ["head", "head_tail"])
            settings["filters"] = trial.suggest_categorical("filters", [64, 128])
    set_dimensions(settings)
    return settings


def control(name):
    """Use a fixed natural-text baseline before changing one factor at a time."""
    if name == "tfidf":
        return dict(lyrics="natural", C=1.0, words=2, letters=True,
                    features=50000, balance="balanced")
    if name == "han":
        return dict(lyrics="natural", objective="ce", reading="lines", glove=True,
                    attention=True, epochs=8, lr=0.01, dropout=0.5)
    if name == "textcnn":
        return dict(lyrics="natural", objective="ce", reading="head", filters=128,
                    length=512, epochs=5, lr=0.001, dropout=0.5)
    baseline = dict(lyrics="natural", objective="ce", reading="head_tail", length=512,
                    token_pool="cls", lr=2e-5, dropout=0.1, epochs=2)
    if name == "roberta":
        baseline.update(reading="chunks", length=256)
    if name == "longformer":
        baseline.update(reading="head", length=1024)
    return baseline


def matched_trial(name, number):
    """Reserve controls and priority research comparisons. Leave other trials to TPE."""
    settings = control(name)
    if number == 0:
        return settings
    if number == 1:
        settings["lyrics"] = "style"
        return settings
    if name == "roberta" and number == 2:
        return None  # Let TPE try a combination early, even on a slower GPU.
    # These are inexpensive places to try the other training objectives.
    # Leave the remaining parameters to TPE in these comparisons.
    if number == 2 and name == "textcnn":
        return {"objective": "mix"}
    if number == 3 and name == "textcnn":
        return {"objective": "anchor"}
    if number == 3 and name == "han":
        return {"objective": "average"}
    if number == 3 and name == "xlmr":
        return {"objective": "ldam"}
    if number == 3 and name == "deberta":
        return {"lyrics": "discourse"}
    if name == "modernbert" and number == 2:
        settings.update(length=1024)
        return settings
    if name == "han" and number == 2:
        settings.update(reading="sections")
        return settings
    if name == "roberta":
        comparisons = {
            3: {"objective": "focal"}, 4: {"reading": "head_tail", "length": 512},
            5: {"reading": "verse_chorus", "length": 512}, 6: {"objective": "ldam"},
            8: {"objective": "average"}, 10: {"reading": "attention"},
            12: {"objective": "projection"}, 14: {"objective": "anchor"},
            16: {"objective": "rdrop"}, 18: {"lyrics": "discourse"},
            20: {"objective": "mix"}, 22: {"reading": "counts"},
        }
        if number == 7:
            return {"objective": "adapt"}
        if number in comparisons:
            settings.update(comparisons[number])
            return settings
    return None
