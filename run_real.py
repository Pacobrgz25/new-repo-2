"""Run the same pipeline on real PhysioNet EEGMMIDB data.

Requires MNE-Python and network access on first run:
    pip install mne
    python run_real.py --subjects 1 2 3 4 5 6 7 8 9 10

Expect grouped (cross-subject) accuracy well below within-subject
numbers reported in many tutorials; roughly 55-70% for left-vs-right
hand imagery with C3/C4 bandpower + LDA is a realistic range, and some
subjects will be near chance. That gap is the point of this baseline.
"""
import argparse
import json

from eeg_mi import cross_validate, extract_features, load_eegmmidb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="+",
                        default=list(range(1, 11)),
                        help="EEGMMIDB subject ids (1-109)")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    epochs, labels, groups, fs = load_eegmmidb(subjects=tuple(args.subjects))
    X = extract_features(epochs, fs)
    results = cross_validate(X, labels, groups, n_splits=args.folds)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
