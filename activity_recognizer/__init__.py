"""Activity recognition from accelerometer windows, in pure Python."""
from .features import extract_features, windows
from .model import NearestCentroid
from .synthetic import make_dataset

__all__ = ["extract_features", "windows", "NearestCentroid", "make_dataset"]
