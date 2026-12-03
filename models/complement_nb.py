# Complement Naive Bayes - a Naive Bayes version that works better when
# some genres have many more songs than others

from sklearn.naive_bayes import ComplementNB

from .features import TextModel


class ComplementNaiveBayesModel(TextModel):
    """Complement Naive Bayes on TF-IDF (or count) word features."""

    def __init__(self, alpha=1.0, fit_prior=True, norm=False,
                 representation='tfidf', ngram_range=(1, 2), min_df=2,
                 max_df=1.0, max_features=20_000, stop_words=None, sublinear_tf=True):
        # The word feature settings are stored by TextModel
        super().__init__(representation, ngram_range, min_df, max_df,
                         max_features, stop_words, sublinear_tf)
        self.alpha = alpha          # smoothing: stops unseen words giving probability 0
        self.fit_prior = fit_prior
        self.norm = norm

    def build_classifier(self):
        return ComplementNB(alpha=self.alpha, fit_prior=self.fit_prior, norm=self.norm)

    def parameter_grid(self):
        """Settings tried by the grid search."""
        return {
            'features__ngram_range': [(1, 1), (1, 2)],
            'classifier__alpha': [0.1, 0.5, 1.0],
        }
