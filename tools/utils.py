import re
import os
import time
import pandas as pd
import requests
from dotenv import load_dotenv

def get_song_info(song_id):
    '''
    Faz uma chamada(request) à API, dá o id da música e recebe(get) o id, o titulo, o artista, e a data de acordo 
    com a base de dados do Genius
    '''
    load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
    token = os.getenv('GENIUS_API_KEY')
    if not token:
        raise RuntimeError('GENIUS_API_KEY is not configured in the environment or .env file.')

    r = requests.get(f'https://api.genius.com/songs/{song_id}',
                     headers={'Authorization': f'Bearer {token}'}, timeout=20)
    
    r.raise_for_status()
    
    s = r.json()['response']['song']
    

    artist = s['primary_artist']['name']
    

    for rel in s['song_relationships']:
        if rel['relationship_type'] == 'translation_of' and rel['songs']:
            artist = rel['songs'][0]['primary_artist']['name']
    
    return {
        'id': song_id,
        'title': s['title'],
        'artist': artist,
        'release_date': s.get('release_date'),
    }
    
GENIUS_CACHE_FILE = os.path.join(os.path.dirname(__file__), '..', 'data', 'genius_cache.csv')
GENIUS_COLUMNS = ['id', 'title', 'artist', 'release_date']


def read_genius_cache():
    '''Read the saved Genius answers (an empty table if the file does not exist yet).'''
    if not os.path.isfile(GENIUS_CACHE_FILE):
        return pd.DataFrame(columns=GENIUS_COLUMNS).set_index('id')
    cache = pd.read_csv(GENIUS_CACHE_FILE, dtype={'title': str, 'artist': str, 'release_date': str})
    return cache.set_index('id')


def save_genius_cache(songs):
    '''Add the new Genius answers to the saved file, replacing older answers for the same ids.'''
    cache = read_genius_cache()
    cache = pd.concat([cache[~cache.index.isin(songs.index)], songs])
    cache.reindex(columns=GENIUS_COLUMNS[1:]).to_csv(GENIUS_CACHE_FILE, index_label='id')


def get_info_batch(ids, title=False, artist=False, release_date=False):
    '''Read cached details and fetch missing records only with a configured key.'''
    load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
    if isinstance(ids, pd.DataFrame):
        ids = ids['id']
    ids = list(ids)
    songs = read_genius_cache()
    if os.getenv('GENIUS_API_KEY'):
        rows = []
        for song_id in pd.Index(ids).unique():
            if song_id in songs.index:
                continue
            try:
                rows.append(get_song_info(song_id))
            except requests.RequestException:
                print(f"Could not retrieve song {song_id}.")
            time.sleep(0.25)
        if rows:
            save_genius_cache(pd.DataFrame(rows).set_index('id'))
            songs = read_genius_cache()

    wanted = []
    if title:
        wanted.append('title')
    if artist:
        wanted.append('artist')
    if release_date:
        wanted.append('release_date')
    return songs.reindex(index=ids, columns=wanted)


def artist_from_title(title):

    t = re.sub(
        r'\s*(english\s+)?translations?\s*$'
        r'|\s*traduc\w*\s*$'
        r'|\s*traduction\s*$'
        r'|\s*\(.*?translat\w*\)\s*$',
        '', title, flags=re.I
    )
    parts = re.split(r'\s[-–—]\s', t, maxsplit=1)
    return parts[0].strip() if len(parts) == 2 else None

def fix_translation_artists(df):
    '''
    Recebe um dataframe com as colunas id e title, já só com as linhas cujo
    artista é uma conta da plataforma Genius (e.g. "Genius English Translations",
    "Rap Genius") e devolve um novo dataframe com id e o artista real extraído
    do título. Devolve None quando o título não segue o formato "Artista - Título".
    '''
    result = df[['id']].copy()
    result['artist'] = df['title'].fillna('').map(artist_from_title)

    return result


def summarize_years(frame, ids, split, status):
    years = pd.to_numeric(
        frame.loc[frame['id'].isin(ids), 'year'],
        errors='coerce'
    ).dropna()

    return {
        'split': split,
        'status': status,
        'rows_with_year': len(years),
        'minimum_year': years.min() if not years.empty else None,
        'years_below_1900': int((years < 1900).sum()),
        'maximum_year': years.max() if not years.empty else None,
    }


def median_years(training_dataset):
    """Return the median numeric release year for each artist in training data."""
    required_columns = {'artist', 'year'}
    missing_columns = required_columns.difference(training_dataset.columns)
    if missing_columns:
        raise ValueError(
            f"training_dataset must contain columns: {', '.join(sorted(missing_columns))}."
        )

    artists = training_dataset['artist'].astype('string').str.strip()
    artists = artists.replace('', pd.NA)
    years = pd.to_numeric(training_dataset['year'], errors='coerce')
    valid_rows = artists.notna() & years.notna()

    return years.loc[valid_rows].groupby(artists.loc[valid_rows]).median().rename(
        'median_year'
    )


def checking_duplicates(
    dataset1,
    dataset2,
    dataset1_name='dataset1',
    dataset2_name='dataset2',
    lyrics_column='lyrics',
):
    """Report repeated lyrics in each dataset and exact matches between them.

    Missing and whitespace-only lyrics are excluded. The returned
    ``within_dataset`` frames contain each duplicated row's ID (when present)
    and lyrics; ``shared_rows`` contains matching IDs and lyrics from both
    datasets.
    """
    for dataset, name in ((dataset1, dataset1_name), (dataset2, dataset2_name)):
        if lyrics_column not in dataset.columns:
            raise ValueError(
                f"{name} must contain a {lyrics_column!r} column to check duplicates."
            )

    def usable_lyrics(dataset):
        lyrics = dataset[lyrics_column]
        return lyrics.notna() & lyrics.astype('string').str.strip().ne('')

    def duplicate_rows(dataset, usable):
        return dataset.loc[
            usable & dataset[lyrics_column].duplicated(keep=False),
            [column for column in ('id', lyrics_column) if column in dataset.columns],
        ].copy()

    usable1 = usable_lyrics(dataset1)
    usable2 = usable_lyrics(dataset2)
    duplicates1 = duplicate_rows(dataset1, usable1)
    duplicates2 = duplicate_rows(dataset2, usable2)
    duplicate_lyrics1 = int(duplicates1[lyrics_column].nunique())
    duplicate_lyrics2 = int(duplicates2[lyrics_column].nunique())

    matches1 = dataset1.loc[usable1, [lyrics_column]].copy()
    matches1['_row1'] = dataset1.index[usable1]
    matches2 = dataset2.loc[usable2, [lyrics_column]].copy()
    matches2['_row2'] = dataset2.index[usable2]
    if 'id' in dataset1.columns:
        matches1[f'{dataset1_name}_id'] = dataset1.loc[usable1, 'id'].to_numpy()
    if 'id' in dataset2.columns:
        matches2[f'{dataset2_name}_id'] = dataset2.loc[usable2, 'id'].to_numpy()

    shared_rows = matches1.merge(
        matches2,
        on=lyrics_column,
        how='inner',
        suffixes=(f'_{dataset1_name}', f'_{dataset2_name}'),
    )

    summary = pd.DataFrame([
        {
            'dataset': dataset1_name,
            'rows_with_lyrics': int(usable1.sum()),
            'unique_duplicate_lyrics': duplicate_lyrics1,
            'duplicate_rows': int(duplicates1.shape[0]),
        },
        {
            'dataset': dataset2_name,
            'rows_with_lyrics': int(usable2.sum()),
            'unique_duplicate_lyrics': duplicate_lyrics2,
            'duplicate_rows': int(duplicates2.shape[0]),
        },
        {
            'dataset': f'{dataset1_name} vs {dataset2_name}',
            'rows_with_lyrics': None,
            'unique_duplicate_lyrics': int(shared_rows[lyrics_column].nunique()),
            'duplicate_rows': int(len(shared_rows)),
        },
    ])

    return {
        'summary': summary,
        'within_dataset': {
            dataset1_name: duplicates1,
            dataset2_name: duplicates2,
        },
        'shared_rows': shared_rows,
    }
