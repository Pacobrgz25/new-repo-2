"""EEG motor-imagery baseline: bandpower features + LDA + grouped CV."""
from .features import extract_features, epoch_features, bandpower, FEATURE_NAMES
from .lda import LDA
from .cv import group_kfold, cross_validate
from .data import make_synthetic, load_eegmmidb

__all__ = [
    "extract_features", "epoch_features", "bandpower", "FEATURE_NAMES",
    "LDA", "group_kfold", "cross_validate",
    "make_synthetic", "load_eegmmidb",
]
