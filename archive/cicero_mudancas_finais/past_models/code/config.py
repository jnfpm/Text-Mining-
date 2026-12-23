# Settings for every model and run - change values here instead of in the code

MODEL = 'tfidf'     # tfidf | complement_nb | multinomial_nb | mlp | roberta | stack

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
    'mlp': {         # MLP: embedding of the lyrics (+ the number columns that are on)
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
    'stack': {                  # winners of experiments/stack_experiments.py (see reports/stack/)
        'main_model': 'mlp',
        'cluster_algorithm': 'kmeans',
        'cluster_settings': {'n_clusters': 100},
        'combiner': 'confidence',   # main voter when it is sure, otherwise the average
        'tune_bias': True,          # per-genre bias tuned for F1 macro (helps rb, rock, country)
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
    'preprocessing__shorten_elongations': [False, True],     # "ooooooh" -> "ooh"
    'preprocessing__preserve_lines': [True, False],           # keep line breaks or one long line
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
        'features__text__ngram_range': [(1, 1), (1, 2), (1, 3)],
        'features__text__min_df': [1, 2, 3, 5],
        'features__text__max_df': [0.9, 1.0],
        'features__text__max_features': [20_000, 50_000, 100_000, 200_000],
        'features__text__sublinear_tf': [True, False],
        'features__text__char_ngrams': [False, True],     # + pieces of 3-5 letters
        'classifier__C': [0.1, 0.5, 1.0, 2.0],
        'classifier__class_weight': [None, 'balanced'],
    },
    'complement_nb': {
        'features__text__ngram_range': [(1, 1), (1, 2)],
        'classifier__alpha': [0.1, 0.5, 1.0],
    },
    'multinomial_nb': {
        'features__text__ngram_range': [(1, 1), (1, 2)],
        'classifier__alpha': [0.1, 0.5, 1.0],
    },
    'mlp': {
        'features__text__embedding': ['tfidf', 'word2vec', 'roberta'],
        'features__text__embedding_size': [100, 200, 300],   # TF-IDF / Word2Vec only
        'classifier__hidden_size': [256, 512, 1024],
        'classifier__number_of_layers': [1, 2, 3],
        'classifier__dropout': [0.2, 0.3, 0.5],
        'classifier__learning_rate': [3e-4, 1e-3, 3e-3],
        'classifier__batch_size': [64, 128, 256, 512],
        'classifier__max_epochs': [30],                     # early stopping decides when to stop
        'classifier__patience': [3, 5],
        'classifier__class_weight': [None, 'sqrt', 'balanced'],
    },
    # Wide RoBERTa space of the earlier searches (results in reports/search_2026-12-05 and
    # reports/search). The settings that did not matter much are now fixed to their best value,
    # so the few slow trials go to the transformer, the oversampling and the class weights.
    #     'classifier__model_name': ['distilroberta-base', 'roberta-base'],
    #     'classifier__max_length': [256, 512],
    #     'classifier__truncation': ['head_tail', 'chunks'],
    #     'classifier__max_pieces': [2, 4, 6],
    #     'classifier__pooling': ['cls', 'mean'],
    #     'classifier__learning_rate': [1e-5, 2e-5, 3e-5, 4e-5],
    #     'classifier__max_epochs': [2, 3],
    #     'classifier__batch_size': [16, 32],
    #     'classifier__weight_decay': [0.0, 0.01, 0.1],
    #     'classifier__warmup_ratio': [0.0, 0.06, 0.1],
    #     'classifier__dropout': [0.1, 0.2],
    #     'classifier__label_smoothing': [0.0, 0.1, 0.2],
    'roberta': {
        'classifier__model_name': ['roberta-base', 'microsoft/deberta-v3-base'],
        'classifier__max_length': [256],               # tokens per piece
        'classifier__truncation': ['chunks'],          # the whole song in pieces
        'classifier__max_pieces': [4],
        'classifier__pooling': ['cls'],
        'classifier__learning_rate': [2e-5, 3e-5],
        'classifier__max_epochs': [2],
        'classifier__batch_size': [16],
        'classifier__weight_decay': [0.01],
        'classifier__warmup_ratio': [0.06],
        'classifier__dropout': [0.1],
        'classifier__label_smoothing': [0.1],
        'classifier__class_weight': [None, 'sqrt'],         # 'balanced' was too strong (reports/check)
        'classifier__oversample': [1, 2, 3],                # rb, country, rock seen 1x, 2x or 3x per epoch
    },
}

# RoBERTa learned from normal English, so it must read the lyrics without these changes
# (used for the roberta model and for the MLP when its embedding is 'roberta')
NATURAL_TEXT = {
    'preprocessing__remove_stopwords': False,
    'preprocessing__strip_punctuation': False,
    'preprocessing__word_form': 'none',
    'preprocessing__lowercase': False,      # RoBERTa is case-sensitive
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
    'metric': 'f1_macro',       # what the search maximizes (Kaggle score matches F1 macro: every genre counts the same)
}

RUN = {
    'data_dir': 'data',
    'report_dir': 'reports/runs',
    'validation_size': 0.2,
    'random_state': 39,
    'sample_size': None,
    'remove_duplicates': False,
}

# --- 24-hour selection, independent of the older main.py searches ---
CHECKPOINTS = {
    "roberta": "roberta-base",
    "deberta": "microsoft/deberta-v3-base",
    "xlmr": "FacebookAI/xlm-roberta-base",
    "modernbert": "answerdotai/ModernBERT-base",
    "longformer": "allenai/longformer-base-4096",
}
SELECTION_MODELS = ["tfidf", "textcnn", "han", "roberta", "deberta", "xlmr", "modernbert"]
SELECTION_SEEDS = [39, 73, 101]
SELECTION_HOURS = 24
SELECTION_REPORTS = "reports"
# Each model can try the same text and feature comparisons.
LYRIC_OPTIONS = {
    "natural": {},
    "no_headers": {"remove_section_headers": True},
    "no_repeats": {"remove_repeated_lines": True},
    "style": {"number_style": True, "number_repetition": True, "number_swearing": True,
              "number_length": True, "number_richness": True, "number_pronouns": True},
    "discourse": {"number_discourse": True},
    "style_sentiment": {"number_style": True, "number_sentiment": True,
                        "number_emotions": True, "number_swearing": True},
    "mask": {"word_edit": "mask"},
    "no_explicit": {"word_edit": "explicit"},
    "sentiment": {"number_sentiment": True, "number_emotions": True},
    "slang": {"word_edit": "slang"},
    "spelling": {"shorten_elongations": True, "repair_mixed_script": True},
    "quality": {"number_quality": True},
    "vocabulary": {"number_genre_words": True},
    "clusters": {"style_clusters": 16, "number_repetition": True, "number_length": True},
    "lower": {"lowercase": True},
    "stem": {"word_form": "stem"},
    "lemma": {"word_form": "lemma"},
    "content": {"remove_stopwords": True, "strip_punctuation": True},
    "custom": {},
}
# Named controls start the study. TPE also tries combinations of these changes.
TRAINING_OPTIONS = ["ce", "focal", "ldam", "average", "rdrop", "two_pass",
                    "mix", "anchor", "projection", "weighted"]
READING_OPTIONS = ["chunks", "head", "head_tail", "verse_chorus", "overlap",
                   "attention", "mean", "lines", "line_attention", "distinct",
                   "counts", "sections", "multihead"]
