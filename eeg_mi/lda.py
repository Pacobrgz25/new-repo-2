"""Linear Discriminant Analysis implemented with NumPy.

Kept dependency-free on purpose: LDA is the standard classifier for
small EEG feature sets, and writing it out makes the assumptions
(shared pooled covariance, linear boundary) explicit and auditable.
"""
import numpy as np


class LDA:
    """Binary/multiclass LDA with a regularised pooled covariance."""

    def __init__(self, reg=1e-3):
        self.reg = reg

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n, d = X.shape
        self.means_ = np.vstack([X[y == c].mean(axis=0) for c in self.classes_])
        # Pooled within-class covariance.
        cov = np.zeros((d, d))
        for c, mu in zip(self.classes_, self.means_):
            centred = X[y == c] - mu
            cov += centred.T @ centred
        cov /= max(n - len(self.classes_), 1)
        cov += self.reg * np.eye(d)
        self.precision_ = np.linalg.pinv(cov)
        # Class priors from the training set.
        self.priors_ = np.array([(y == c).mean() for c in self.classes_])
        return self

    def decision_function(self, X):
        """Log-posterior score per class, shape (n_samples, n_classes)."""
        X = np.asarray(X, dtype=float)
        # delta_c(x) = x^T S^-1 mu_c - 0.5 mu_c^T S^-1 mu_c + log pi_c
        linear = X @ self.precision_ @ self.means_.T
        quadratic = 0.5 * np.sum(self.means_ @ self.precision_ * self.means_, axis=1)
        return linear - quadratic + np.log(self.priors_)

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]
