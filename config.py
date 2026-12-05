# Settings for every model and run - change values here instead of in the code

MODEL = 'tfidf'     # tfidf | complement_nb | multinomial_nb | neural_network | roberta | stack

# Text cleaning (only the lyrics are used, never artist or year)
PREPROCESSING = {
    'normalize_unicode': True,
    'repair_mixed_script': False,
    'remove_section_headers': False,
    'remove_performer_names': True,
    'remove_production_credits': True,
    'remove_unknown_markers': True,
    'remove_bracket_symbols': False,
    'remove_sung_brackets': False,
    'remove_unbracketed_headers': True,
    'remove_repeated_lines': False,
    'lowercase': True,
    'strip_punctuation': False,
    'preserve_lines': True,
    'remove_stopwords': False,
    'word_form': 'none',        # 'none' | 'stem' | 'lemma'
    'remove_snippet_notice': True,  # drop "Lyrics from Snippet" notes
    # Song numbers added as number_ columns (every model can use them)
    'number_length': False,         # word count, words per line
    'number_richness': False,       # unique words / all words
    'number_repetition': False,     # share of repeated lines
    'number_swearing': False,       # swear word and slur rates
    'number_pronouns': False,       # "I", "you", "we" rates
    'number_sentiment': False,      # VADER sentiment
    'number_emotions': False,       # NRC emotions
    'number_genre_words': False,    # share of typical words of each genre (learned)
    'number_quality': False,        # is it a snippet, how many [?] unknown words
    'n_jobs': -1,               # clean lyrics in parallel on all CPU cores
}

# Settings used when a model is trained without a search (--search none)
MODEL_PARAMETERS = {
    'tfidf': {
        'representation': 'tfidf',
        'ngram_range': (1, 2),
        'max_features': 20_000,
        'min_df': 2,
        'C': 1.0,
        'class_weight': 'balanced',
    },
    'complement_nb': {
        'representation': 'tfidf',
        'ngram_range': (1, 2),
        'max_features': 20_000,
        'min_df': 2,
        'alpha': 1.0,
    },
    'multinomial_nb': {
        'representation': 'count',
        'ngram_range': (1, 2),
        'max_features': 20_000,
        'min_df': 2,
        'alpha': 1.0,
    },
    'neural_network': {         # MLP: embedding of the lyrics (+ the number columns that are on)
        'embedding': 'roberta',     # 'tfidf' | 'word2vec' | 'roberta'
        'hidden_size': 512,
        'dropout': 0.3,
        'learning_rate': 1e-3,
        'class_weight': 'sqrt',
    },
    'roberta': {                # fine-tuned transformer, reads the whole song in 256-token pieces
        'model_name': 'roberta-base',
        'max_length': 256,
        'truncation': 'chunks',     # 'head' | 'head_tail' | 'chunks'
        'max_pieces': 4,
        'pooling': 'mean',
        'learning_rate': 3e-5,
        'batch_size': 32,
        'max_epochs': 2,
        'class_weight': None,
    },
    'stack': {                  # winners of stack_experiments.py (see reports/stack/)
        'main_model': 'neural_network',
        'cluster_algorithm': 'kmeans',
        'cluster_settings': {'n_clusters': 100},
        'combiner': 'stacker',
    },
}

# Cleaning and song-number options every search tries
PREPROCESSING_SPACE = {
    'preprocessing__remove_section_headers': [False, True],
    # Bracket cleaning: what to do with [?] and [Stressed].
    # Performer names and production credits are always removed (artist info, not lyrics)
    'preprocessing__remove_unknown_markers': [False, True],
    'preprocessing__remove_bracket_symbols': [False, True],
    'preprocessing__remove_sung_brackets': [False, True],
    'preprocessing__remove_repeated_lines': [False, True],
    'preprocessing__lowercase': [False, True],
    'preprocessing__strip_punctuation': [False, True],
    'preprocessing__remove_stopwords': [False, True],
    'preprocessing__word_form': ['none', 'stem', 'lemma'],
    'preprocessing__remove_snippet_notice': [False, True],
    'preprocessing__number_length': [False, True],
    'preprocessing__number_richness': [False, True],
    'preprocessing__number_repetition': [False, True],
    'preprocessing__number_swearing': [False, True],
    'preprocessing__number_pronouns': [False, True],
    'preprocessing__number_sentiment': [False, True],
    'preprocessing__number_emotions': [False, True],
    'preprocessing__number_genre_words': [False, True],
    'preprocessing__number_quality': [False, True],
    'remove_duplicates': [False, True],
}

# Model options per model (added to the cleaning options)
MODEL_SPACES = {
    'tfidf': {
        'features__text__ngram_range': [(1, 1), (1, 2)],
        'classifier__C': [0.5, 1.0, 2.0],
    },
    'complement_nb': {
        'features__text__ngram_range': [(1, 1), (1, 2)],
        'classifier__alpha': [0.1, 0.5, 1.0],
    },
    'multinomial_nb': {
        'features__text__ngram_range': [(1, 1), (1, 2)],
        'classifier__alpha': [0.1, 0.5, 1.0],
    },
    'neural_network': {
        'features__text__embedding': ['tfidf', 'word2vec', 'roberta'],
        'classifier__hidden_size': [256, 512, 1024],
        'classifier__dropout': [0.2, 0.3, 0.5],
        'classifier__learning_rate': [3e-4, 1e-3, 3e-3],
        'classifier__class_weight': [None, 'sqrt', 'balanced'],
    },
    'roberta': {
        'classifier__model_name': ['distilroberta-base', 'roberta-base'],
        'classifier__max_length': [256, 512],          # tokens per piece
        'classifier__truncation': ['head_tail', 'chunks'],   # start+end only, or the whole song in pieces
        'classifier__pooling': ['cls', 'mean'],
        'classifier__learning_rate': [2e-5, 3e-5, 4e-5],
        'classifier__class_weight': [None, 'sqrt'],
        'classifier__label_smoothing': [0.0, 0.1],
    },
}

# RoBERTa learned from normal English, so it must read the lyrics without these changes
# (used for the roberta model and for the MLP when its embedding is 'roberta')
NATURAL_TEXT = {
    'preprocessing__remove_stopwords': False,
    'preprocessing__strip_punctuation': False,
    'preprocessing__word_form': 'none',
}

# The full search space of each model = cleaning + number options + its model options
SEARCH_SPACES = {}
for model_name, model_space in MODEL_SPACES.items():
    SEARCH_SPACES[model_name] = {}
    SEARCH_SPACES[model_name].update(PREPROCESSING_SPACE)
    SEARCH_SPACES[model_name].update(model_space)

# The roberta model only searches the cleaning options that keep the text natural
for setting_name, value in NATURAL_TEXT.items():
    SEARCH_SPACES['roberta'][setting_name] = [value]

SEARCH = {
    'method': 'hyperband',      # 'hyperband' | 'tpe' | 'none'
    'trials': 30,
    'timeout_hours': None,      # stop the search after this many hours (None = no limit)
}

RUN = {
    'data_dir': 'data',
    'output_path': 'data/predictions.csv',
    'report_dir': 'reports/runs',
    'validation_size': 0.2,
    'random_state': 39,
    'sample_size': None,
    'remove_duplicates': False,
}
