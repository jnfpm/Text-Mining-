# Models - the models the project can train, by name (used by --model)

from .complement_nb import ComplementNaiveBayesModel
from .mlp import MLPModel
from .multinomial_nb import MultinomialNaiveBayesModel
from .transformer import TransformerClassifier, TransformerModel
from .stack import StackModel
from .tfidf import TfidfModel


MODELS = {
    'tfidf': TfidfModel,
    'complement_nb': ComplementNaiveBayesModel,
    'multinomial_nb': MultinomialNaiveBayesModel,
    'mlp': MLPModel,                   # small MLP on embeddings + song statistics
    'roberta': TransformerModel,       # fine-tuned RoBERTa or DeBERTa (needs an NVIDIA GPU)
    'stack': StackModel,               # supervised + unsupervised voters together
}


def get_model(name, **settings):
    """Creates the model called `name` with the given settings."""
    if name not in MODELS:
        raise ValueError(f'Unknown model {name!r}; choose from {list(MODELS)}.')
    model_class = MODELS[name]
    return model_class(**settings)
