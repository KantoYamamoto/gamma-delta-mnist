"""Apply fixed transforms to the last 10,000 MNIST training images.

Run from the directory with consensus.py and the uncompressed data/ files.
Only the baseline has the 153-byte size claim. Transforms cost extra bytes.
"""
import numpy as np


def sample_rows(images, shift):
    """Shift each row to the right by a real distance, with zero padding."""
    x = np.arange(28) - shift
    left = np.floor(x).astype(int)
    fraction = x - left

    def sample(index):
        values = np.take_along_axis(images, index.clip(0, 27), axis=2)
        return np.where((0 <= index) & (index < 28), values, 0)

    return (1 - fraction) * sample(left) + fraction * sample(left + 1)


def transforms(images):
    x = images.astype(float)
    row = np.arange(28)[None, :, None]
    col = np.arange(28)[None, None, :]
    mass = x.sum((1, 2), keepdims=True)
    cy = (x * row).sum((1, 2), keepdims=True) / mass
    cx = (x * col).sum((1, 2), keepdims=True) / mass
    # The regression slope gives horizontal drift per row of ink.
    cross = (x * (row - cy) * (col - cx)).sum((1, 2), keepdims=True)
    spread = (x * (row - cy)**2).sum((1, 2), keepdims=True)
    slope = cross / spread
    for amount in (0.25, 1, -0.25):
        yield f"Deskew {amount:+.0%}", sample_rows(x, -amount * slope * (row - cy))
    moved = sample_rows(x, 13.5 - cx)
    yield "Center at 13.5", sample_rows(moved.transpose(0, 2, 1), 13.5 - cy).transpose(0, 2, 1)
    for gamma in (0.8, 1.25):
        yield f"Gamma {gamma}", 255 * (x / 255)**gamma


def main():
    x = np.fromfile("data/train-images-idx3-ubyte", "B", offset=16 + 50000 * 784)
    x = x.reshape(10000, 28, 28)
    y = np.fromfile("data/train-labels-idx1-ubyte", "B", offset=8 + 50000)
    assert y.shape == (10000,)
    with open("consensus.py", "rb") as stream:
        program = compile(stream.read(), "consensus.py", "exec")

    def correct(images):
        predictions = []
        for image in images:
            scope = {"X": image}
            exec(program, scope)
            predictions.append(scope["p"])
        return np.array(predictions) == y

    baseline = correct(x)
    print("Transform        Correct  Fixed  Broken")
    print(f"{'Unchanged':16} {baseline.sum():7} {0:6} {0:7}")
    for name, images in transforms(x):
        hit = correct(np.rint(images).clip(0, 255).astype("B"))
        fixed = (hit & ~baseline).sum()
        broken = (~hit & baseline).sum()
        print(f"{name:16} {hit.sum():7} {fixed:6} {broken:7}")


if __name__ == "__main__":
    main()
