"""Subject-grouped cross-validation.

For EEG, trials from the same subject are highly correlated. Splitting
trials at random leaks subject identity into the test set and inflates
accuracy; the honest estimate for "will this work on a new person?"
holds out whole subjects. This module implements GroupKFold by hand so
the grouping logic is transparent.
"""
import numpy as np

from .lda import LDA


def group_kfold(groups, n_splits=4, seed=42):
    """Yield (train_idx, test_idx) with no group in both sides.

    Groups are shuffled with a fixed seed and dealt round-robin into
    folds, which keeps fold sizes roughly balanced when group sizes
    are similar.
    """
    groups = np.asarray(groups)
    unique = np.unique(groups)
    if n_splits > len(unique):
        raise ValueError("n_splits cannot exceed the number of groups")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    folds = [shuffled[i::n_splits] for i in range(n_splits)]
    for fold_groups in folds:
        test_mask = np.isin(groups, fold_groups)
        yield np.where(~test_mask)[0], np.where(test_mask)[0]


def standardise(X_train, X_test):
    """Z-score using training statistics only (no test leakage)."""
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0) + 1e-9
    return (X_train - mu) / sigma, (X_test - mu) / sigma


def cross_validate(X, y, groups, n_splits=4, seed=42):
    """Grouped CV accuracy per fold plus the held-out subjects per fold."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    groups = np.asarray(groups)
    accuracies = []
    held_out = []
    for train_idx, test_idx in group_kfold(groups, n_splits=n_splits, seed=seed):
        X_train, X_test = standardise(X[train_idx], X[test_idx])
        clf = LDA().fit(X_train, y[train_idx])
        pred = clf.predict(X_test)
        accuracies.append(float((pred == y[test_idx]).mean()))
        held_out.append(sorted(np.unique(groups[test_idx]).tolist()))
    return {
        "fold_accuracies": accuracies,
        "mean_accuracy": float(np.mean(accuracies)),
        "std_accuracy": float(np.std(accuracies)),
        "held_out_subjects": held_out,
        "n_trials": int(len(y)),
        "n_subjects": int(len(np.unique(groups))),
    }
