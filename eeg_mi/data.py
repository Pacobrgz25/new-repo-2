"""Data loading: synthetic demo data and real PhysioNet EEGMMIDB.

The synthetic generator mimics the one effect this baseline relies on:
contralateral mu suppression during hand motor imagery, with
subject-level variability in baseline power and ERD strength. It exists
so the full pipeline can be run and tested with no downloads; it is
NOT evidence about real EEG performance.

The real loader uses MNE-Python (optional dependency) to fetch the
PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB): 109 subjects,
64 channels, 160 Hz. Motor-imagery runs are 4, 8 and 12 (left/right
fist); event codes T1/T2 mark the two imagery classes.
"""
import numpy as np

FS_SYNTHETIC = 160


def make_synthetic(n_subjects=12, trials_per_subject=40, fs=FS_SYNTHETIC,
                   duration_s=4.0, seed=42):
    """Return (epochs, labels, groups).

    epochs: (n_trials, 2, n_samples) for channels [C3, C4]
    labels: 0 = imagine left hand, 1 = imagine right hand
    groups: subject id per trial

    Imagining the right hand suppresses mu power at C3 (contralateral)
    and vice versa. Each subject has their own baseline mu amplitude,
    ERD depth and noise level, which is what makes grouped
    cross-validation harder than a random trial split.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(duration_s * fs)
    t = np.arange(n_samples) / fs
    epochs, labels, groups = [], [], []
    for subject in range(n_subjects):
        base_mu = rng.uniform(0.7, 1.4)          # subject baseline amplitude
        erd_depth = rng.uniform(0.15, 0.6)       # fractional mu suppression
        noise = rng.uniform(1.2, 2.2)
        mu_freq = rng.uniform(9.0, 12.0)         # individual mu peak
        for trial in range(trials_per_subject):
            label = trial % 2
            # Contralateral channel: right hand -> C3 (0), left hand -> C4 (1).
            contra = 0 if label == 1 else 1
            epoch = np.empty((2, n_samples))
            for ch in range(2):
                # Trial-to-trial amplitude jitter, as in real EEG.
                jitter = rng.uniform(0.6, 1.5)
                amp = base_mu * jitter * (1.0 - erd_depth if ch == contra else 1.0)
                phase = rng.uniform(0, 2 * np.pi)
                mu = amp * np.sin(2 * np.pi * mu_freq * t + phase)
                beta = 0.35 * np.sin(2 * np.pi * 20.0 * t + rng.uniform(0, 2 * np.pi))
                epoch[ch] = mu + beta + noise * rng.standard_normal(n_samples)
            epochs.append(epoch)
            labels.append(label)
            groups.append(subject)
    return np.array(epochs), np.array(labels), np.array(groups)


def load_eegmmidb(subjects=(1, 2, 3, 4, 5), runs=(4, 8, 12), tmin=0.0, tmax=4.0):
    """Load real left/right motor-imagery epochs from PhysioNet EEGMMIDB.

    Requires MNE-Python (`pip install mne`) and network access on first
    use; files are cached by MNE afterwards. Returns (epochs, labels,
    groups, fs) with epochs restricted to channels [C3, C4],
    label 0 = left fist imagery (T1), 1 = right fist imagery (T2).
    """
    try:
        import mne
        from mne.datasets import eegbci
    except ImportError as exc:
        raise ImportError(
            "MNE-Python is required for real data: pip install mne"
        ) from exc

    mne.set_log_level("warning")
    all_epochs, all_labels, all_groups = [], [], []
    fs = None
    for subject in subjects:
        files = eegbci.load_data(subject, list(runs))
        raws = [mne.io.read_raw_edf(f, preload=True) for f in files]
        raw = mne.concatenate_raws(raws)
        eegbci.standardize(raw)
        raw.pick(["C3", "C4"])
        raw.filter(8.0, 30.0, fir_design="firwin")
        events, event_id = mne.events_from_annotations(raw)
        # T1/T2 are the two imagery classes in runs 4/8/12; T0 is rest.
        mapping = {k: v for k, v in event_id.items() if k in ("T1", "T2")}
        epochs = mne.Epochs(raw, events, event_id=mapping, tmin=tmin,
                            tmax=tmax, baseline=None, preload=True)
        data = epochs.get_data()  # (n_trials, 2, n_samples)
        labels = (epochs.events[:, 2] == mapping["T2"]).astype(int)
        all_epochs.append(data)
        all_labels.append(labels)
        all_groups.append(np.full(len(labels), subject))
        fs = raw.info["sfreq"]
    return (np.vstack(all_epochs), np.concatenate(all_labels),
            np.concatenate(all_groups), fs)
