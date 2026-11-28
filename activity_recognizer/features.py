"""Window features from 3-axis accelerometer samples (ax, ay, az) in g."""
from __future__ import annotations

import math


def windows(samples, size=50, step=25):
    """Yield overlapping windows of `size` samples every `step` samples."""
    if size < 2 or step < 1:
        raise ValueError("size must be >= 2 and step >= 1")
    for i in range(0, len(samples) - size + 1, step):
        yield samples[i:i + size]


def extract_features(window):
    """Return [mean magnitude, std of magnitude, mean abs jerk, zero-crossing rate of centred magnitude]."""
    if len(window) < 2:
        raise ValueError("window needs at least 2 samples")
    mag = [math.sqrt(x * x + y * y + z * z) for x, y, z in window]
    n = len(mag)
    mean = sum(mag) / n
    std = math.sqrt(sum((m - mean) ** 2 for m in mag) / n)
    jerk = sum(abs(mag[i] - mag[i - 1]) for i in range(1, n)) / (n - 1)
    centred = [m - mean for m in mag]
    zc = sum(1 for i in range(1, n) if centred[i - 1] * centred[i] < 0) / (n - 1)
    return [mean, std, jerk, zc]
