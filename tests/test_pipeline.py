"""Unit tests: synthetic signals only, no MNE, no network.

Runs under both pytest and `python -m unittest discover`.
"""
import unittest

import numpy as np

from eeg_mi import LDA, cross_validate, extract_features, group_kfold, make_synthetic
from eeg_mi.data import FS_SYNTHETIC
from eeg_mi.features import bandpower, epoch_features

FS = 160


def sine(freq, seconds=4.0, amp=1.0):
    t = np.arange(int(seconds * FS)) / FS
    return amp * np.sin(2 * np.pi * freq * t)


class TestFeatures(unittest.TestCase):
    def test_bandpower_peaks_in_band(self):
        x = sine(10)
        self.assertGreater(bandpower(x, FS, 8, 13), bandpower(x, FS, 13, 30))

    def test_epoch_features_shape(self):
        epoch = np.vstack([sine(10), sine(10, amp=0.5)])
        self.assertEqual(epoch_features(epoch, FS).shape, (6,))

    def test_mu_laterality_sign(self):
        # Stronger mu at C3 than C4 -> positive laterality.
        epoch = np.vstack([sine(10, amp=2.0), sine(10, amp=0.5)])
        self.assertGreater(epoch_features(epoch, FS)[4], 0)

    def test_extract_features_rejects_bad_shape(self):
        with self.assertRaises(ValueError):
            extract_features(np.zeros((5, 3, 100)), FS)


class TestLDA(unittest.TestCase):
    def test_separates_clusters(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(0, 0.3, (50, 2)), rng.normal(3, 0.3, (50, 2))])
        y = np.array([0] * 50 + [1] * 50)
        pred = LDA().fit(X, y).predict(X)
        self.assertGreater((pred == y).mean(), 0.95)


class TestGroupedCV(unittest.TestCase):
    def test_no_group_leakage(self):
        groups = np.repeat(np.arange(8), 10)
        for train_idx, test_idx in group_kfold(groups, n_splits=4):
            self.assertTrue(set(groups[train_idx]).isdisjoint(groups[test_idx]))
            self.assertEqual(len(train_idx) + len(test_idx), len(groups))

    def test_too_many_splits_raises(self):
        with self.assertRaises(ValueError):
            list(group_kfold(np.array([0, 1]), n_splits=4))


class TestSyntheticPipeline(unittest.TestCase):
    def test_shapes_and_balance(self):
        epochs, labels, groups = make_synthetic(n_subjects=4, trials_per_subject=20)
        self.assertEqual(epochs.shape, (80, 2, 640))
        self.assertEqual((labels == 0).sum(), (labels == 1).sum())
        self.assertEqual(len(np.unique(groups)), 4)

    def test_grouped_cv_above_chance(self):
        epochs, labels, groups = make_synthetic()
        X = extract_features(epochs, FS_SYNTHETIC)
        results = cross_validate(X, labels, groups, n_splits=4)
        self.assertGreater(results["mean_accuracy"], 0.6)
        self.assertEqual(results["n_subjects"], 12)


if __name__ == "__main__":
    unittest.main()
