# accelerometer-activity-recognizer

A small, dependency-free Python pipeline that classifies activity (still, walking, running) from 3-axis accelerometer windows. It shows the full path: windowing, feature extraction, a standardised nearest-centroid model, and evaluation.

## Pipeline

1. `windows(samples, size=50, step=25)`: overlapping windows (1 s at 50 Hz, 50% overlap).
2. `extract_features(window)`: mean magnitude, standard deviation of magnitude, mean absolute jerk, zero-crossing rate of the centred magnitude.
3. `NearestCentroid`: standardises each feature, then predicts the class with the nearest centroid.

## Run the demo

```bash
python -m activity_recognizer.cli
```

```
Synthetic data only (not real recordings).
train windows: 468  test windows: 468
test accuracy: 0.998
```

## Important: the data is synthetic

The traces are generated (sine motion plus noise at different frequencies and amplitudes per activity). They are not recordings of a person or a device. The high accuracy shows the pipeline works on cleanly separable data. It says nothing about real-world accuracy, where placement, gait and sensor noise matter much more.

To use real data, feed lists of `(ax, ay, az)` tuples in g into `windows` and `extract_features`.

## Tests

```bash
pip install pytest
pytest
```

## Limits

- Three classes, simple features, one centroid per class.
- Not tested on real sensors or hardware (for example an ESP32 with an MPU6050).
- Window sizes assume 50 Hz sampling.
