"""Execute a single printable-ASCII submission on raw IDX images.

Set DATA to the folder containing the uncompressed MNIST files. Each model was frozen before its official test.
"""
import numpy as np


DATA = "data"


def read_idx(path, header, shape):
    with open(path, "rb") as stream:
        actual = np.fromfile(stream, ">u4", count=len(header))
        if tuple(actual) != header:
            raise ValueError("Wrong IDX header in " + path)
        return np.fromfile(stream, np.uint8).reshape(shape)


def data(folder, test=False):
    prefix, count = ("t10k", 10000) if test else ("train", 60000)
    stem = folder + "/" + prefix
    images = read_idx(stem + "-images-idx3-ubyte", (2051, count, 28, 28), (count, 28, 28))
    labels = read_idx(stem + "-labels-idx1-ubyte", (2049, count), (count,))
    return images, labels


def verify(filename, folder, test=False):
    with open(filename, "rb") as f:
        source = f.read()
    if len(source) >= 154 or not all(32 <= v <= 126 for v in source):
        raise ValueError("The file must contain at most 153 printable ASCII bytes")
    # The source is our own trusted classifier. No helper or alias is injected.
    program = compile(source, filename, "exec")
    images, labels = data(folder, test)
    predictions = []
    for image in images[-10000:]:
        scope = {"X": image.copy()}
        exec(program, scope)
        result = scope["p"]
        if not isinstance(result, (int, np.integer)) or not 0 <= result < 10:
            raise ValueError("Expected one integer in [0,9]")
        predictions.append(int(result))
    good = np.array(predictions) == labels[-10000:]
    print("Official test" if test else "Training holdout", filename, len(source), "bytes",
          int(good.sum()), "/", len(good), "%.2f%%" % (good.mean() * 100))
    return int(good.sum())


if __name__ == "__main__":
    for filename in ("consensus.py", "residue.py", "power.py", "phase.py", "trio.py", "offset.py", "ground.py", "tandem.py"):
        verify(filename, DATA)
        verify(filename, DATA, test=True)
