"""Measure each transform with independently fitted, unconstrained weights.

Run beside preprocess.py and train_consensus.py with the MNIST training files
in data/. The fitted weight matrices exceed the submission's size limit.
"""
import numpy as np

import train_consensus as t
from preprocess import transforms


def feature_sets():
    # Reuse the same training-only images, spatial probes and normalization.
    fields = {k: [] for k in ("Unchanged", "Gamma 0.8", "Deskew +25%", "Deskew +100%")}
    for start in range(0, len(t.images), 768):
        x = t.images[start:start + 768]
        fields["Unchanged"].append(t.basis(x))
        for name, changed in transforms(x):
            if name in fields:
                pixels = np.rint(changed).clip(0, 255).astype("B")
                fields[name].append(t.basis(pixels))
    for name, chunks in fields.items():
        raw = np.concatenate(chunks)
        # A constant offset only affects the DC term of the transform.
        raw[:, 0] += 475 * 756
        yield name, t.std(raw)


def main():
    print("Transform          Train  Validation")
    for name, features in feature_sets():
        weights = t.train(features[:t.n], t.Y[:t.n], reg=0.00038, steps=180)
        fit, validation = t.counts(features, weights)
        print(f"{name:16} {fit:7} {validation:11}")


if __name__ == "__main__":
    main()
