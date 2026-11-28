"""Train on one synthetic set, test on another with a different seed."""
from . import NearestCentroid, make_dataset


def main():
    Xtr, ytr = make_dataset(seed=1)
    Xte, yte = make_dataset(seed=2)
    model = NearestCentroid().fit(Xtr, ytr)
    print("Synthetic data only (not real recordings).")
    print(f"train windows: {len(Xtr)}  test windows: {len(Xte)}")
    print(f"test accuracy: {model.score(Xte, yte):.3f}")


if __name__ == "__main__":
    main()
