"""Synthetic accelerometer traces. Made up for the demo, NOT recorded from a person or device."""
from __future__ import annotations

import math
import random

# (movement frequency in Hz, amplitude in g, noise in g)
ACTIVITIES = {
    "still": (0.0, 0.0, 0.01),
    "walking": (2.0, 0.30, 0.05),
    "running": (3.0, 0.90, 0.10),
}
RATE = 50  # samples per second


def make_trace(activity, seconds=20, rng=None):
    rng = rng or random.Random(0)
    freq, amp, noise = ACTIVITIES[activity]
    phase = rng.uniform(0, 2 * math.pi)
    out = []
    for i in range(seconds * RATE):
        t = i / RATE
        osc = amp * math.sin(2 * math.pi * freq * t + phase)
        out.append((rng.gauss(0, noise), rng.gauss(0, noise), 1.0 + osc + rng.gauss(0, noise)))
    return out


def make_dataset(seed=0, traces_per_activity=4, seconds=20):
    from .features import windows, extract_features
    rng = random.Random(seed)
    X, y = [], []
    for act in ACTIVITIES:
        for _ in range(traces_per_activity):
            for w in windows(make_trace(act, seconds, rng)):
                X.append(extract_features(w))
                y.append(act)
    return X, y
