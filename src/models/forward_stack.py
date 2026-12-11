"""Forward-only stacking over date-grouped training data."""
import numpy as np
from sklearn.base import clone
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression


def positive_probability(model, X):
    """Resolve the positive column explicitly; never assume estimator ordering."""
    classes = np.asarray(model.classes_)
    if set(classes.tolist()) != {0, 1} or len(classes) != 2:
        raise ValueError('Estimator must expose binary classes 0 and 1')
    probability = np.asarray(model.predict_proba(X))
    if probability.shape != (len(X), 2) or not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any() or not np.allclose(probability.sum(axis=1), 1):
        raise ValueError('Invalid binary probabilities')
    return probability[:, np.flatnonzero(classes == 1)[0]]


def forward_folds(dates, n_splits=3):
    dates = np.asarray(dates, dtype='datetime64[D]')
    unique = np.unique(dates)
    if np.isnat(dates).any() or n_splits < 1 or len(unique) < n_splits + 1:
        raise ValueError('Insufficient valid distinct dates for forward folds')
    return [(np.flatnonzero(dates < block[0]), np.flatnonzero(np.isin(dates, block)))
            for block in np.array_split(unique, n_splits + 1)[1:]]


class ForwardStack(ClassifierMixin, BaseEstimator):
    def __init__(self, estimators, seed=42, n_splits=5):
        self.estimators = estimators
        self.seed = seed
        self.n_splits = n_splits

    def fit(self, X, y, dates):
        dates = np.asarray(dates, dtype='datetime64[D]')
        if len(dates) != len(X) or len(y) != len(X) or np.isnat(dates).any():
            raise ValueError('Valid dates, features and labels must have equal lengths')
        if len(np.unique(y)) != 2 or set(np.unique(y)) != {0, 1}:
            raise ValueError('ForwardStack requires binary labels 0 and 1')
        oof = np.full((len(X), len(self.estimators)), np.nan)
        self.fold_boundaries_ = []
        self.fold_membership_ = []
        y_arr = np.asarray(y)
        for train, valid in forward_folds(dates, self.n_splits):
            self.fold_boundaries_.append({'train_end': str(dates[train].max()), 'validation_start': str(dates[valid].min()), 'validation_end': str(dates[valid].max())})
            self.fold_membership_.append({'train': train.tolist(), 'validation': valid.tolist()})
            if len(np.unique(y_arr[train])) != 2:
                raise ValueError('Forward fold training period lacks both classes')
            for column, (_, estimator) in enumerate(self.estimators):
                model = clone(estimator).fit(X.iloc[train], y_arr[train])
                oof[valid, column] = positive_probability(model, X.iloc[valid])
        valid = np.isfinite(oof).all(axis=1)
        if len(np.unique(y_arr[valid])) != 2:
            raise ValueError('Forward meta-training period lacks both classes')
        self.final_estimator_ = LogisticRegression(random_state=self.seed, max_iter=1000).fit(oof[valid], y_arr[valid])
        self.estimators_ = [clone(estimator).fit(X, y_arr) for _, estimator in self.estimators]
        self.classes_ = self.final_estimator_.classes_
        self.estimator_names_ = [name for name, _ in self.estimators]
        return self

    def predict_proba(self, X):
        meta = np.column_stack([positive_probability(model, X) for model in self.estimators_])
        return self.final_estimator_.predict_proba(meta)

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
