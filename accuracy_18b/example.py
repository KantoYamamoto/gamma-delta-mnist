"""Run python -m accuracy_18b.example from the repository root. No dataset required."""
from pathlib import Path

import numpy as np

from .model import Classifier


def main():
    classifier = Classifier(Path(__file__).with_name("18B.bin").read_bytes())

    # Three simple test shapes for the single-image and batch interfaces.
    images = np.zeros((3, 28, 28), dtype=np.uint8)
    images[0, 4:24, 12:15] = 255
    images[1, 5:8, 6:22] = 255
    for row in range(16):
        left = 19 - row // 2
        images[1, 8 + row, left:left + 3] = 255
    y, x = np.mgrid[-13.5:14.5, -13.5:14.5]
    radius = np.sqrt(x*x + (.7*y)**2)
    images[2] = 255 * np.clip(2 - abs(radius - 6), 0, 1)

    print("Single image", classifier(images[0]))
    print("Batch", classifier.predict(images))


if __name__ == "__main__":
    main()
