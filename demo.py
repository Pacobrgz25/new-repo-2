"""End-to-end demo on synthetic data (no downloads needed).

Generates 12 synthetic subjects with contralateral mu suppression,
extracts C3/C4 mu/beta bandpower features, and evaluates an LDA
classifier with subject-grouped cross-validation. Saves a figure to
demo_result.svg and prints the metrics.

Synthetic accuracy only shows the pipeline works; it says nothing
about real EEG. For real data see run_real.py / the README.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eeg_mi import cross_validate, extract_features, make_synthetic
from eeg_mi.data import FS_SYNTHETIC


def main():
    epochs, labels, groups = make_synthetic()
    X = extract_features(epochs, FS_SYNTHETIC)
    results = cross_validate(X, labels, groups, n_splits=4)
    print(json.dumps(results, indent=2))

    # Also compute the (leaky) random trial split for contrast.
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(labels))
    from eeg_mi import LDA
    from eeg_mi.cv import standardise
    split = int(0.8 * len(labels))
    X_train, X_test = standardise(X[idx[:split]], X[idx[split:]])
    pred = LDA().fit(X_train, labels[idx[:split]]).predict(X_test)
    leaky = float((pred == labels[idx[split:]]).mean())
    print(f"Random trial split (leaky, for contrast): {leaky:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    folds = range(1, len(results["fold_accuracies"]) + 1)
    axes[0].bar(folds, results["fold_accuracies"], color="#4C72B0")
    axes[0].axhline(0.5, color="grey", linestyle="--", label="Chance (50%)")
    axes[0].axhline(results["mean_accuracy"], color="#C44E52",
                    label=f"Mean {results['mean_accuracy']:.2f}")
    axes[0].set_xlabel("Fold (held-out subjects)")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Grouped CV accuracy (synthetic data)")
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis="y")

    # Mu laterality by class: the core physiological effect.
    lat = X[:, 4]
    axes[1].hist(lat[labels == 0], bins=25, alpha=0.6, label="Imagine left")
    axes[1].hist(lat[labels == 1], bins=25, alpha=0.6, label="Imagine right")
    axes[1].set_xlabel("Mu laterality (C3-C4)/(C3+C4)")
    axes[1].set_ylabel("Trials")
    axes[1].set_title("Mu laterality separates the classes")
    axes[1].legend()
    axes[1].grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig("demo_result.svg")
    print("Saved demo_result.svg")
    return results


if __name__ == "__main__":
    main()
