# Number table - computes the song measurements once, so every search trial can reuse them
#
# Two tables, both from the lyrics only:
#   layout  - the 16 layout measurements of the genre_phrases notebook
#   project - the project's song numbers (preprocessing_pipeline.py): length, richness,
#             repetition, swearing, pronouns, sentiment, emotions, quality and style
# Run from the project folder:  python -m genre_search.number_table

import re
import time

import pandas as pd

from preprocessing_pipeline import PreprocessingPipeline
from genre_search.search_tools import CACHE_FOLDER, load_songs, save_json

NUMBER_OF_WORKERS = 14
PUNCTUATION_MARKS = ".,!?;:"

# which number columns belong to which group (the stacker search switches groups on and off)
NUMBER_GROUPS = {
    "length": ["log_word_count", "words_per_line"],
    "richness": ["vocabulary_richness"],
    "repetition": ["repeated_lines", "ending_repeat"],
    "swearing": ["swear_rate", "slur_rate", "swear_unique_lines", "swear_variety", "slang_rate"],
    "pronouns": ["first_person_rate", "second_person_rate", "group_rate"],
    "sentiment": ["vader_compound", "vader_neg", "vader_neu", "vader_pos"],
    "emotions": ["emotion_anger", "emotion_anticipation", "emotion_disgust", "emotion_fear",
                 "emotion_joy", "emotion_negative", "emotion_positive", "emotion_sadness",
                 "emotion_surprise", "emotion_trust"],
    "quality": ["is_snippet", "unknown_markers"],
}


def layout_features(text):
    """measures the shape of one song: size, repetition, headers and punctuation.

    returns a dictionary with 16 numbers
    """
    body = re.sub(r"\[[^\]\n]*\]", " ", text)   # the lyrics without [headers]
    lines = []
    for line in body.splitlines():
        if line.strip():
            lines.append(line.strip())
    words = body.lower().split()
    number_of_lines = max(1, len(lines))
    number_of_words = max(1, len(words))

    capital_starts = 0
    punctuated_ends = 0
    total_line_length = 0
    for line in lines:
        total_line_length = total_line_length + len(line)
        if line[0].isupper():
            capital_starts = capital_starts + 1
        if line[-1] in PUNCTUATION_MARKS:
            punctuated_ends = punctuated_ends + 1

    lower_text = text.lower()
    non_ascii = len(re.findall(r"[^\x00-\x7f]", body))
    return {
        "words": len(words),
        "characters per line": total_line_length / number_of_lines,
        "distinct word share": len(set(words)) / number_of_words,
        "repeated line share": (len(lines) - len(set(lines))) / number_of_lines,
        "blank breaks": text.count("\n\n"),
        "capital start": capital_starts / number_of_lines,
        "punctuated end": punctuated_ends / number_of_lines,
        "section markers": text.count("["),
        "verse markers": lower_text.count("[verse"),
        "hook markers": lower_text.count("[hook"),
        "chorus markers": lower_text.count("[chorus"),
        "non-ASCII share": non_ascii / max(1, len(body)),
        "questions": body.count("?") / number_of_lines,
        "exclamations": body.count("!") / number_of_lines,
        "periods": body.count(".") / number_of_lines,
        "commas": body.count(",") / number_of_lines,
    }


def layout_table(songs):
    """returns a DataFrame with the 16 layout measurements of every song."""
    rows = []
    for song in songs:
        rows.append(layout_features(song))
    return pd.DataFrame(rows)


def project_table(songs):
    """runs the project's preprocessing pipeline with every number group switched on.

    returns a DataFrame with one column per song number
    """
    pipeline = PreprocessingPipeline(
        n_jobs=NUMBER_OF_WORKERS, lowercase=False,
        number_length=True, number_richness=True, number_repetition=True,
        number_swearing=True, number_pronouns=True, number_sentiment=True,
        number_emotions=True, number_quality=True, number_style=True,
    )
    rows = []
    for cleaned_text, numbers in pipeline.clean_many(songs):
        rows.append(numbers)
    table = pd.DataFrame(rows).fillna(0)
    return table


def main():
    start = time.perf_counter()
    train_lyrics, labels, test_ids, test_lyrics = load_songs()
    CACHE_FOLDER.mkdir(parents=True, exist_ok=True)

    # --- Step 1: the 16 layout measurements ---
    layout_table(train_lyrics).to_pickle(CACHE_FOLDER / "layout_train.pkl")
    layout_table(test_lyrics).to_pickle(CACHE_FOLDER / "layout_test.pkl")
    print(f"Layout table done after {time.perf_counter() - start:.0f}s", flush=True)

    # --- Step 2: the project's song numbers ---
    train_numbers = project_table(train_lyrics)
    test_numbers = project_table(test_lyrics)
    test_numbers = test_numbers.reindex(columns=train_numbers.columns, fill_value=0)
    train_numbers.to_pickle(CACHE_FOLDER / "project_train.pkl")
    test_numbers.to_pickle(CACHE_FOLDER / "project_test.pkl")

    # columns that are in no named group are the style numbers
    grouped_columns = []
    for columns in NUMBER_GROUPS.values():
        grouped_columns.extend(columns)
    groups = {}
    for group, columns in NUMBER_GROUPS.items():
        groups[group] = [column for column in columns if column in train_numbers.columns]
    groups["style"] = [column for column in train_numbers.columns if column not in grouped_columns]
    save_json(groups, CACHE_FOLDER / "number_groups.json")

    print(f"Project numbers: {train_numbers.shape[1]} columns", flush=True)
    for group, columns in groups.items():
        print(f"  {group}: {len(columns)}")
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
