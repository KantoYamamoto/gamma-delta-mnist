"""Fit a 146-byte MNIST classifier using two initializers and a 9:19 decoder.

The one-digit exponent saves a byte, but gives the first digit a narrow
range of coefficients. Run from total_size/mnist-153/ with python -m compact.train_short146,
using the original training IDX files in data/. No evaluation split
enters training or the comparison between candidate strings.
"""
import numpy as np
import train_consensus as t
from mimo import train_pda as p

SEEDS = (11, 27, 43, 59, 75, 91)


def encode(ids):
    result = (b"from numpy import*;g=gradient;p=argmin([*b'" + bytes(t.chars[ids].astype('B')) +
              b"']**c_[9:19]@fft.irfftn(X*g(g(X))).T[:3,:3].flat)")
    assert len(result) == 146 and all(32 <= v <= 126 for v in result)
    return result


def alphabet():
    # Subtracting a shared score preserves the ranking of the ten digits.
    powers = t.chars[:, None] ** np.arange(9, 19)
    b = powers.astype(float)
    b -= b.mean(1, keepdims=True)
    b *= -.5 / b.std()
    return b.astype('f')


def parents(x, b, w, H):
    fits = []
    for j, seed in enumerate(SEEDS):
        if j % 2:
            pool, _ = t.seed(x, b, w, H, seed)
        else:
            _, pool = p.full_start(x, b, w, H, seed)
        fits.append(p.refinement(x, b, pool, seed))
    return np.stack(fits)


def report(x, b, seq):
    train = ((x[:t.n] @ b[seq]).argmax(2) == t.Y[:t.n]).sum(1)
    selected = train.argmax()
    source = encode(seq[selected])
    with open('compact/short146.py', 'wb') as file:
        file.write(source)
    for seed, ids in zip(SEEDS, seq):
        print('fit', seed, t.counts(x, b[ids]))
    print('uncompressed average', t.counts(x, b[seq].mean(0)))
    hits = p.check(source)
    assert hits == t.counts(x, b[seq[selected]])[1]
    print('selected', SEEDS[selected], 'training', train[selected], 'validation', hits, 'bytes', len(source))


if __name__ == '__main__':
    features = t.std(t.basis(t.images))
    table = alphabet()
    report(features, table, parents(features, table, *t.learner(features)))
