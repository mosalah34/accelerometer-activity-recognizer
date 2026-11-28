"""Nearest-centroid classifier with per-feature standardisation."""
from __future__ import annotations

import math


class NearestCentroid:
    def __init__(self):
        self.centroids = {}
        self.mu = []
        self.sd = []

    def fit(self, X, y):
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and the same length")
        d = len(X[0])
        n = len(X)
        self.mu = [sum(r[j] for r in X) / n for j in range(d)]
        self.sd = [math.sqrt(sum((r[j] - self.mu[j]) ** 2 for r in X) / n) or 1.0 for j in range(d)]
        groups = {}
        for row, label in zip(X, y):
            groups.setdefault(label, []).append(self._z(row))
        self.centroids = {lab: [sum(r[j] for r in rows) / len(rows) for j in range(d)]
                          for lab, rows in groups.items()}
        return self

    def _z(self, row):
        return [(v - m) / s for v, m, s in zip(row, self.mu, self.sd)]

    def predict_one(self, row):
        if not self.centroids:
            raise RuntimeError("model is not fitted")
        z = self._z(row)
        return min(self.centroids, key=lambda lab: sum((a - b) ** 2 for a, b in zip(z, self.centroids[lab])))

    def predict(self, X):
        return [self.predict_one(r) for r in X]

    def score(self, X, y):
        pred = self.predict(X)
        return sum(p == t for p, t in zip(pred, y)) / len(y)
