# The models the project can train, by name (used by --model)

from .complement_nb import ComplementNaiveBayesModel
from .multinomial_nb import MultinomialNaiveBayesModel
from .neural_network import NeuralNetworkClassifier, NeuralNetworkModel
from .tfidf import TfidfModel


MODELS = {
    'tfidf': TfidfModel,
    'complement_nb': ComplementNaiveBayesModel,
    'multinomial_nb': MultinomialNaiveBayesModel,
    'neural_network': NeuralNetworkModel,
}


def get_model(name, **settings):
    """Creates the model called `name` with the given settings."""
    if name not in MODELS:
        raise ValueError(f'Unknown model {name!r}; choose from {list(MODELS)}.')
    model_class = MODELS[name]
    return model_class(**settings)
