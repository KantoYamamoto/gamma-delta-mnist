"""Run the shorter programs on the last 10,000 MNIST training images.

Start in total_size/mnist-153/ with python -m compact.verify. No official test
files are opened. The hashed sources should be checked before execution.
"""
import warnings
from collections import Counter

from verify import DATA, verify


# Each entry is the complete byte count and the expected validation hits.
EXPECTED = {
    "fourier140": (140, 9318),
    "tabu140": (140, 9329),
    "fourier145": (145, 9281),
    "short146": (146, 9449),
    "pda147": (147, 9440),
    "combined147": (147, 9448),
    "powers149": (149, 9433),
    "ink149": (149, 9466),
    "complement149": (149, 9451),
    "student_base": (152, 9460),
    "student_fourth": (152, 9479),
    "student_contrast": (152, 9491),
}


def main():
    for name, (size, expected) in EXPECTED.items():
        path = "compact/" + name + ".py"
        with open(path, "rb") as stream:
            if len(stream.read()) != size:
                raise ValueError("Different source length for " + name)
        # Each exec has a new warning registry. Summarize repeated warnings
        # so the complex FFT experiment is readable on NumPy 2.0.2.
        with warnings.catch_warnings(record=True) as messages:
            hits = verify(path, DATA, test=False)
        counts = Counter((w.category, str(w.message)) for w in messages)
        for (category, message), count in counts.items():
            warnings.warn(f"{path} ({count} occurrences) {message}", category)
        if hits != expected:
            raise ValueError("Different validation count for " + name)


if __name__ == "__main__":
    main()
