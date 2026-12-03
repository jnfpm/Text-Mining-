# Multinomial Naive Bayes - the classic word-count text classifier

from sklearn.naive_bayes import MultinomialNB

from .features import TextModel


class MultinomialNaiveBayesModel(TextModel):
    """Multinomial Naive Bayes on word counts."""

    def __init__(self, alpha=1.0, fit_prior=True,
                 representation='count', ngram_range=(1, 2), min_df=2,
                 max_df=1.0, max_features=20_000, stop_words=None, sublinear_tf=True):
        # The word feature settings are stored by TextModel
        super().__init__(representation, ngram_range, min_df, max_df,
                         max_features, stop_words, sublinear_tf)
        self.alpha = alpha          # smoothing: stops unseen words giving probability 0
        self.fit_prior = fit_prior

    def build_classifier(self):
        return MultinomialNB(alpha=self.alpha, fit_prior=self.fit_prior)

    def parameter_grid(self):
        """Settings tried by the grid search."""
        return {
            'features__ngram_range': [(1, 1), (1, 2)],
            'classifier__alpha': [0.1, 0.5, 1.0],
        }
