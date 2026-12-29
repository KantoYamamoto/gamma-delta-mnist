"""Replay the final weight search. Only the MNIST training split is read.

Start from Solstice Emporium's 54-byte seed, as transcribed at
https://github.com/ajanraj/mnist/blob/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/src/mnist/programs/solstice.py
The exploratory pair search led to positions 3 and 42 (one-based).
"""
import numpy as np

from mnist_data import ROOT, dataset

SEED = b" u (:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"


def features(batch, add_ink):
    # Keep the image number on a separate axis. Both gradients, including
    # the derivative across gradient components, act inside each image.
    grad = np.stack(np.gradient(batch, axis=(1, 2)), axis=1)
    second = np.stack(np.gradient(grad, axis=(1, 2, 3)), axis=1)
    x = batch[:, None, None]
    values = x * second
    if add_ink:
        values += x
    f = np.fft.irfftn(values, axes=(1, 2, 3, 4))
    return f.transpose(0, 4, 3, 2, 1)[:, :3, :3].reshape(len(batch), 54)


def rebuild(images, labels, add_ink):
    z = np.vstack([features(x, add_ink) for x in np.array_split(images, 100)])
    codebook = np.arange(127, dtype=np.int64)[:, None] ** np.arange(11, 21)
    raw = bytearray(SEED)
    weights = codebook[list(raw)]
    weights[[2, 41]] = 0
    fixed = np.einsum("ij,jk->ik", z, weights.astype(float))
    best = -1
    for third in (32, 64, 96):
        partial = fixed + z[:, 2:3] * codebook[third]
        for value in range(32, 127):
            if value in (34, 92):  # keep the Python byte string unescaped
                continue
            scores = partial + z[:, 41:42] * codebook[value]
            hits = int(np.count_nonzero(scores.argmin(1) == labels))
            if hits > best:
                best = hits
                raw[2], raw[41] = third, value
    extra = b"+X" if add_ink else b""
    result = (b'from numpy import*;d=gradient;p=argmin([*b"' + bytes(raw)
              + b'"]**c_[11:21]@fft.irfftn(X*d(d(X))' + extra + b').T[:3,:3].flat)')
    return result, best


def main():
    images, labels = dataset("train")
    for size, expected_hits in ((147, 9520), (149, 9528)):
        entry, hits = rebuild(images[50000:], labels[50000:], add_ink=(size == 149))
        original = (ROOT / "total_size" / "standalone" / f"mnist{size}.py").read_bytes()
        if entry != original or len(entry) != size or hits != expected_hits:
            raise RuntimeError(f"{size} B reconstruction or validation count differs")
        print(f"{size} B  validation {hits}/10000  byte-for-byte match")


if __name__ == "__main__":
    main()
