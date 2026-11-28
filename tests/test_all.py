import math
import pytest
from activity_recognizer import extract_features, windows, NearestCentroid, make_dataset


def test_windows_count_and_overlap():
    ws = list(windows(list(range(100)), size=50, step=25))
    assert len(ws) == 3 and ws[1][0] == 25


def test_windows_bad_args():
    with pytest.raises(ValueError):
        list(windows([1, 2, 3], size=1))


def test_features_constant_gravity():
    f = extract_features([(0, 0, 1.0)] * 10)
    assert f[0] == pytest.approx(1.0) and f[1] == pytest.approx(0) and f[2] == pytest.approx(0)


def test_features_need_two_samples():
    with pytest.raises(ValueError):
        extract_features([(0, 0, 1)])


def test_model_requires_fit():
    with pytest.raises(RuntimeError):
        NearestCentroid().predict_one([1, 2])


def test_model_simple_clusters():
    m = NearestCentroid().fit([[0, 0], [0, 1], [10, 10], [10, 11]], ["a", "a", "b", "b"])
    assert m.predict([[0.2, 0.3], [9, 9]]) == ["a", "b"]


def test_dataset_deterministic():
    assert make_dataset(seed=3, traces_per_activity=1) == make_dataset(seed=3, traces_per_activity=1)


def test_generalises_to_unseen_synthetic_seed():
    Xtr, ytr = make_dataset(seed=1)
    Xte, yte = make_dataset(seed=2)
    assert NearestCentroid().fit(Xtr, ytr).score(Xte, yte) > 0.9
