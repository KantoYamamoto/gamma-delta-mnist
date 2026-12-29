"""Recover a 147-byte classifier without loading any published parameters."""
import numpy as np
import train_consensus as t
from mimo import train_pda as p

SEEDS = (101, 117, 133, 149, 165, 181)


def table():
    """Use signed int64 powers. The classifier minimizes each digit's score."""
    weights = (t.chars[:, None].astype(np.int64) ** np.arange(11, 21)).astype(float)
    weights -= weights.mean(axis=1, keepdims=True)
    return (weights * (-.5 / weights.std())).astype('f')


def encode(ids):
    src = (b"from numpy import*;d=gradient;p=argmin([*b'"
           + bytes(t.chars[ids].astype('B'))
           + b"']**c_[11:21]@fft.irfftn(X*d(d(X))).T[:3,:3].flat)")
    assert len(src) == 147 and all(32 <= c <= 126 for c in src)
    return src


def fit(x, b, w, H, seed):
    _, initial = p.full_start(x, b, w, H, seed)
    ids = p.refinement(x, b, initial, seed)
    cost = t.game(x[:t.n], t.Y[:t.n], b, ids[None], .061, .125, .055, .17)
    return float(cost[0]), ids


def main():
    x = t.std(t.basis(t.images))
    b = table()
    w, H = t.learner(x)
    print('teacher', t.counts(x, w), flush=True)
    records = []
    for seed in SEEDS:
        cost, ids = fit(x, b, w, H, seed)
        print('fit', seed, cost, t.counts(x, b[ids]), encode(ids), flush=True)
        records.append((cost, seed, ids))
    cost, seed, ids = min(records, key=lambda r:r[0])
    src = encode(ids)
    with open('compact/pda147.py', 'wb') as stream:
        stream.write(src)
    good = p.check(src)
    assert good == t.counts(x, b[ids])[1]
    print('verified', len(src), seed, good, flush=True)


if __name__ == '__main__':
    main()
