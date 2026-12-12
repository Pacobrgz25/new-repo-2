"""Band-power features for motor-imagery EEG.

The classic, interpretable baseline for left-vs-right hand motor imagery
is mu (8-13 Hz) and beta (13-30 Hz) power over the sensorimotor cortex
(channels C3 and C4). Imagining a hand movement suppresses mu power
contralaterally (event-related desynchronisation, ERD), so the
C3-vs-C4 contrast carries most of the signal.
"""
import numpy as np
from scipy import signal

MU_BAND = (8.0, 13.0)
BETA_BAND = (13.0, 30.0)
FEATURE_NAMES = [
    "log_mu_C3",
    "log_mu_C4",
    "log_beta_C3",
    "log_beta_C4",
    "mu_laterality",    # (mu_C3 - mu_C4) / (mu_C3 + mu_C4)
    "beta_laterality",  # (beta_C3 - beta_C4) / (beta_C3 + beta_C4)
]


def bandpower(x, fs, fmin, fmax):
    """Power in [fmin, fmax] Hz via Welch's method (trapezoidal integral)."""
    x = np.asarray(x, dtype=float)
    freqs, psd = signal.welch(x, fs=fs, nperseg=min(len(x), int(fs * 2)))
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not mask.any():
        return 0.0
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(psd[mask], freqs[mask]))


def epoch_features(epoch, fs):
    """Features for one epoch of shape (2, n_samples): channels [C3, C4]."""
    epoch = np.asarray(epoch, dtype=float)
    if epoch.ndim != 2 or epoch.shape[0] != 2:
        raise ValueError("epoch must have shape (2, n_samples) for [C3, C4]")
    mu = [bandpower(epoch[ch], fs, *MU_BAND) for ch in range(2)]
    beta = [bandpower(epoch[ch], fs, *BETA_BAND) for ch in range(2)]
    eps = 1e-12
    return np.array([
        np.log(mu[0] + eps),
        np.log(mu[1] + eps),
        np.log(beta[0] + eps),
        np.log(beta[1] + eps),
        (mu[0] - mu[1]) / (mu[0] + mu[1] + eps),
        (beta[0] - beta[1]) / (beta[0] + beta[1] + eps),
    ])


def extract_features(epochs, fs):
    """Feature matrix for epochs of shape (n_trials, 2, n_samples)."""
    epochs = np.asarray(epochs, dtype=float)
    if epochs.ndim != 3 or epochs.shape[1] != 2:
        raise ValueError("epochs must have shape (n_trials, 2, n_samples)")
    return np.vstack([epoch_features(ep, fs) for ep in epochs])
