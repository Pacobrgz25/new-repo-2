# EEG Motor Imagery Baseline

Left-vs-right hand motor imagery from EEG, done the honest way:
C3/C4 mu/beta bandpower features, a NumPy LDA classifier, and
**subject-grouped cross-validation** so the reported accuracy estimates
performance on people the model has never seen.

![Grouped CV on synthetic data and mu laterality by class](demo_result.svg)

## Why grouped validation matters

Trials from the same subject are highly correlated. Splitting trials at
random leaks subject identity into the test set and inflates accuracy —
the most common flaw in student EEG projects. This repo holds out whole
subjects per fold (hand-written GroupKFold, no scikit-learn), because
"will it work on a new person?" is the question a BCI actually has to
answer.

## Method

1. **Features** (`eeg_mi/features.py`) — log mu (8-13 Hz) and beta
   (13-30 Hz) bandpower at C3 and C4 (Welch PSD), plus mu/beta
   laterality indices `(C3-C4)/(C3+C4)`. Imagining a hand movement
   suppresses mu power contralaterally (ERD), so the C3-vs-C4 contrast
   is the physiological signal.
2. **Classifier** (`eeg_mi/lda.py`) — Linear Discriminant Analysis
   implemented in NumPy with a regularised pooled covariance. LDA is
   the standard choice for small EEG feature sets.
3. **Evaluation** (`eeg_mi/cv.py`) — GroupKFold over subjects,
   standardisation fitted on training subjects only.

## Results (synthetic demo)

`python demo.py` generates 12 synthetic subjects (480 trials) with
contralateral mu suppression, subject-level variability and trial
jitter, then runs the full pipeline:

| Evaluation | Accuracy |
|---|---|
| Grouped CV (held-out subjects) | **0.86 ± 0.01** |
| Random trial split (leaky, shown for contrast) | 0.89 |

Synthetic data only proves the pipeline works end to end. It is **not**
evidence about real EEG performance.

## Run it

```bash
pip install -r requirements.txt
python demo.py                 # synthetic demo, saves demo_result.svg
pip install -r requirements-dev.txt
pytest -q                      # 9 unit tests, no MNE, no network
```

## Reproduce with real data (PhysioNet EEGMMIDB)

The real loader uses MNE-Python to fetch the
[EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
(109 subjects, 64 channels, 160 Hz; motor-imagery runs 4/8/12):

```bash
pip install -r requirements-real.txt   # mne
python run_real.py --subjects 1 2 3 4 5 6 7 8 9 10
```

Files download on first use and are cached by MNE. Expect cross-subject
accuracy far below within-subject tutorial numbers — roughly 55-70%
for left-vs-right hand imagery with C3/C4 bandpower + LDA is realistic,
and some subjects sit near chance. Reporting that gap, with n subjects
and per-fold results, is the point of this baseline.

## Limitations

- Two channels only (C3/C4); no CSP spatial filtering, no artifact
  rejection, no Riemannian geometry — deliberate baseline simplicity.
- Bandpower features ignore phase and temporal dynamics.
- Synthetic demo is a sanity check, not a benchmark.
- Research/education project — not a medical device, not for diagnosis
  or real-time BCI control.

## Skills

Python · NumPy · SciPy · EEG signal processing · bandpower/ERD ·
LDA from scratch · grouped cross-validation · MNE-Python ·
unit testing · GitHub Actions CI
