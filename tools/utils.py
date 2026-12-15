# Utils - Genius API lookups, artist and year helpers, duplicate lyrics report
#
# The Genius API needs a key in a .env file at the project root: GENIUS_API_KEY=...

import os
import re
import time

import pandas as pd
import requests
from dotenv import load_dotenv

GENIUS_SONG_URL = "https://api.genius.com/songs/"
SECONDS_BETWEEN_CALLS = 0.25     # wait a little between calls so the API does not block us


def get_song_info(song_id):
    """Ask the Genius API for one song and return its id, title, artist and release date."""
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    token = os.getenv("GENIUS_API_KEY")
    if not token:
        raise RuntimeError("GENIUS_API_KEY is not configured in the environment or .env file.")

    response = requests.get(GENIUS_SONG_URL + str(song_id),
                            headers={"Authorization": f"Bearer {token}"}, timeout=20)
    response.raise_for_status()     # stop here if the request failed
    song = response.json()["response"]["song"]

    # In translations the primary artist is the translator; the real artist is in "translation_of"
    artist = song["primary_artist"]["name"]
    for relation in song["song_relationships"]:
        if relation["relationship_type"] == "translation_of" and relation["songs"]:
            artist = relation["songs"][0]["primary_artist"]["name"]

    return {
        "id": song_id,
        "title": song["title"],
        "artist": artist,
        "release_date": song.get("release_date"),
    }


def get_info_batch(ids, title=False, artist=False, release_date=False):
    """Look up a list of song ids and return a table with the chosen columns, indexed by id.

    Songs the API cannot find (deleted song, timeout) keep only their id, the rest is NaN.
    """
    rows = []
    for song_id in ids:
        try:
            rows.append(get_song_info(song_id))
        except requests.RequestException:
            rows.append({"id": song_id})
        time.sleep(SECONDS_BETWEEN_CALLS)
    songs = pd.DataFrame(rows).set_index("id")

    wanted_columns = []
    if title:
        wanted_columns.append("title")
    if artist:
        wanted_columns.append("artist")
    if release_date:
        wanted_columns.append("release_date")
    return songs.reindex(columns=wanted_columns)


def artist_from_title(title):
    """Read the artist from a title like "Artist - Song (English Translation)", or None."""
    # Remove the translation words at the end first
    title = re.sub(
        r"\s*(english\s+)?translations?\s*$"
        r"|\s*traduc\w*\s*$"             # Spanish / Portuguese: traducción, tradução
        r"|\s*traduction\s*$"            # French
        r"|\s*\(.*?translat\w*\)\s*$",   # e.g. "(Official English Translation)"
        "", title, flags=re.I,
    )
    parts = re.split(r"\s[-–—]\s", title, maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip()
    return None


def median_years(training_dataset):
    """Return the median release year of each artist in the training data."""
    missing_columns = {"artist", "year"}.difference(training_dataset.columns)
    if missing_columns:
        raise ValueError(f"training_dataset must contain columns: {', '.join(sorted(missing_columns))}.")

    artists = training_dataset["artist"].astype("string").str.strip()
    artists = artists.replace("", pd.NA)
    years = pd.to_numeric(training_dataset["year"], errors="coerce")
    has_both = artists.notna() & years.notna()

    medians = years.loc[has_both].groupby(artists.loc[has_both]).median()
    return medians.rename("median_year")


def has_lyrics(dataset, lyrics_column):
    """True for the rows whose lyrics are not missing and not only spaces."""
    lyrics = dataset[lyrics_column]
    return lyrics.notna() & lyrics.astype("string").str.strip().ne("")


def duplicate_rows(dataset, usable, lyrics_column):
    """Return the id and lyrics of every row whose lyrics appear more than once."""
    columns = []
    for column in ("id", lyrics_column):
        if column in dataset.columns:
            columns.append(column)
    repeated = dataset[lyrics_column].duplicated(keep=False)
    return dataset.loc[usable & repeated, columns].copy()


def lyrics_with_row_numbers(dataset, usable, lyrics_column, row_column, dataset_name):
    """The usable lyrics of a dataset with their row number and, if there is one, their id."""
    matches = dataset.loc[usable, [lyrics_column]].copy()
    matches[row_column] = dataset.index[usable]
    if "id" in dataset.columns:
        matches[f"{dataset_name}_id"] = dataset.loc[usable, "id"].to_numpy()
    return matches


def checking_duplicates(dataset1, dataset2, dataset1_name="dataset1",
                        dataset2_name="dataset2", lyrics_column="lyrics"):
    """Report repeated lyrics inside each dataset and the lyrics shared by both.

    Missing and empty lyrics are skipped. Returns a dict with
    summary (one row per dataset and one for the overlap), within_dataset and shared_rows.
    """
    for dataset, name in [(dataset1, dataset1_name), (dataset2, dataset2_name)]:
        if lyrics_column not in dataset.columns:
            raise ValueError(f"{name} must contain a {lyrics_column!r} column to check duplicates.")

    usable1 = has_lyrics(dataset1, lyrics_column)
    usable2 = has_lyrics(dataset2, lyrics_column)
    duplicates1 = duplicate_rows(dataset1, usable1, lyrics_column)
    duplicates2 = duplicate_rows(dataset2, usable2, lyrics_column)

    # Keep the row number (and id) of both datasets to see which songs match
    matches1 = lyrics_with_row_numbers(dataset1, usable1, lyrics_column, "_row1", dataset1_name)
    matches2 = lyrics_with_row_numbers(dataset2, usable2, lyrics_column, "_row2", dataset2_name)
    shared_rows = matches1.merge(matches2, on=lyrics_column, how="inner",
                                 suffixes=(f"_{dataset1_name}", f"_{dataset2_name}"))

    summary = pd.DataFrame([
        {
            "dataset": dataset1_name,
            "rows_with_lyrics": int(usable1.sum()),
            "unique_duplicate_lyrics": int(duplicates1[lyrics_column].nunique()),
            "duplicate_rows": int(duplicates1.shape[0]),
        },
        {
            "dataset": dataset2_name,
            "rows_with_lyrics": int(usable2.sum()),
            "unique_duplicate_lyrics": int(duplicates2[lyrics_column].nunique()),
            "duplicate_rows": int(duplicates2.shape[0]),
        },
        {
            "dataset": f"{dataset1_name} vs {dataset2_name}",
            "rows_with_lyrics": None,
            "unique_duplicate_lyrics": int(shared_rows[lyrics_column].nunique()),
            "duplicate_rows": int(len(shared_rows)),
        },
    ])

    return {
        "summary": summary,
        "within_dataset": {dataset1_name: duplicates1, dataset2_name: duplicates2},
        "shared_rows": shared_rows,
    }
