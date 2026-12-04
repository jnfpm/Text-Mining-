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
    'neural_network': {         # MLP: embedding of the lyrics + song statistics + genre words
        'embedding': 'roberta',     # 'tfidf' | 'word2vec' | 'roberta'
        'add_statistics': True,
        'add_genre_words': True,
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

# Cleaning options every search tries
CLEANING_SPACE = {
    'preprocessing__remove_section_headers': [False, True],
    'preprocessing__remove_repeated_lines': [False, True],
    'preprocessing__lowercase': [False, True],
    'preprocessing__strip_punctuation': [False, True],
    'preprocessing__remove_stopwords': [False, True],
    'preprocessing__word_form': ['none', 'stem', 'lemma'],
    'remove_duplicates': [False, True],
}

# Model options per model (added to the cleaning options)
MODEL_SPACES = {
    'tfidf': {
        'features__ngram_range': [(1, 1), (1, 2)],
        'classifier__C': [0.5, 1.0, 2.0],
    },
    'complement_nb': {
        'features__ngram_range': [(1, 1), (1, 2)],
        'classifier__alpha': [0.1, 0.5, 1.0],
    },
    'multinomial_nb': {
        'features__ngram_range': [(1, 1), (1, 2)],
        'classifier__alpha': [0.1, 0.5, 1.0],
    },
    'neural_network': {
        'features__embedding': ['tfidf', 'word2vec', 'roberta'],
        'features__add_statistics': [True, False],
        'features__add_genre_words': [True, False],
        'classifier__hidden_size': [256, 512, 1024],
        'classifier__dropout': [0.2, 0.3, 0.5],
        'classifier__learning_rate': [3e-4, 1e-3, 3e-3],
        'classifier__class_weight': [None, 'sqrt', 'balanced'],
    },
    'roberta': {
        'classifier__model_name': ['distilroberta-base', 'roberta-base'],
        'classifier__truncation': ['head_tail', 'chunks'],
        'classifier__pooling': ['cls', 'mean'],
        'classifier__learning_rate': [2e-5, 3e-5, 4e-5],
        'classifier__class_weight': [None, 'sqrt'],
        'classifier__label_smoothing': [0.0, 0.1],
    },
}

# The full search space of each model = cleaning options + its model options
SEARCH_SPACES = {}
for model_name, model_space in MODEL_SPACES.items():
    SEARCH_SPACES[model_name] = {}
    SEARCH_SPACES[model_name].update(CLEANING_SPACE)
    SEARCH_SPACES[model_name].update(model_space)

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
