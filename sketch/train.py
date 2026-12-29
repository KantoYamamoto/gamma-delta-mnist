"""Search over handwriting prototypes using only the MNIST training split."""
import argparse
import gzip
from pathlib import Path

import numpy as np

from .model import (GROUP_SIZE, UNIVERSE, WIDTH, decode, describe, predict, project,
                    unit, variants)


def candidates(means):
    """Retain promising sketches without holding a million descriptors at once."""
    codes, descriptors = [], []
    for start in range(0, UNIVERSE, 65536):
        indices = np.arange(start, start + 65536)
        bank = np.vstack([variants(chunk).mean(1) for chunk in np.split(indices, 16)])
        score = means @ project(bank).T
        keep = np.unique(np.argpartition(-score, 384, axis=1)[:, :384])
        codes.append(indices[keep])
        descriptors.append(bank[keep])
        print(f'Scanned {start + 65536:,} / {UNIVERSE:,} paths', flush=True)
    return np.concatenate(codes), project(np.vstack(descriptors))


def nearest(means, bank, count):
    return (-(means @ bank.T)).argsort(axis=1)[:, :count]


def replacement_loss(scores, y, digit, new_scores, margin, cap):
    """Loss terms affected by replacing just one of the ten columns."""
    scores[:, digit] = -2
    other = scores.max(1)
    correct = scores[np.arange(len(y)), y]
    positive = y == digit
    limit = np.where(positive, other + margin, np.where(correct == other, other - margin, other))
    sign = np.where(positive, -1, 1).astype('f')
    penalty = (new_scores - limit[:, None]) * sign[:, None]
    return np.clip(penalty, 0, cap).sum(0)


def refine(x, y, means, bank, count, epochs):
    pool = nearest(means, bank, count)
    ids = pool[:, 0].copy()
    scores = x @ bank[ids].T
    for epoch in range(epochs):
        rng = np.random.default_rng(epoch)
        rows = rng.permutation(len(x))[:4000 * 2**epoch]
        for digit in rng.permutation(10):
            loss = replacement_loss(scores[rows], y[rows], digit,
                                    x[rows] @ bank[pool[digit]].T, .05, .15)
            ids[digit] = pool[digit, loss.argmin()]
            scores[:, digit] = x @ bank[ids[digit]]
            if epoch == 1:
                pool[digit] = pool[digit, loss.argsort()]
        if epoch == 1:
            pool = pool[:, :64]
    return ids, scores


def rank_groups(x, y, means, codes, bank):
    """Rank groups by how well their sketches can substitute for a free choice."""
    _, baseline = refine(x, y, means, bank, 288, 5)
    pool = nearest(means, bank, 512)
    mult = np.arange(1, 2 * GROUP_SIZE, 2, dtype=np.int64)
    cost = np.zeros((len(mult), UNIVERSE // GROUP_SIZE), 'f')
    for digit in range(10):
        other = baseline.copy()
        other[:, digit] = -2
        rows = np.flatnonzero((y == digit) | (baseline[:, digit] > other.max(1) - .26))[:7000]
        loss = replacement_loss(baseline[rows], y[rows], digit,
                                x[rows] @ bank[pool[digit]].T, .06, .20) / len(rows)
        group = (mult[:, None] * codes[pool[digit]] % UNIVERSE) >> WIDTH
        best = np.full_like(cost, .2)
        np.minimum.at(best, (np.arange(len(mult))[:, None], group), loss[None, :])
        cost += best
    for index in cost.ravel().argsort()[:32]:
        row, group = divmod(int(index), cost.shape[1])
        yield int(mult[row]), group


def encode(multiplier, group, ids):
    bits = group * GROUP_SIZE + multiplier // 2
    for code in ids:
        high, low = divmod(int(code) * multiplier % UNIVERSE, GROUP_SIZE)
        if high != group:
            raise ValueError('all codes must have the same prefix')
        bits = (bits << WIDTH) | low
    result = bits.to_bytes(20, 'big')
    np.testing.assert_array_equal(decode(result), ids)
    return result


def train(x, y):
    means = unit(np.array([x[y == i].mean(0) for i in range(10)]))
    codes, bank = candidates(means)
    best = -1
    for multiplier, group in rank_groups(x, y, means, codes, bank):
        take = ((multiplier * codes % UNIVERSE) >> WIDTH) == group
        ids, scores = refine(x, y, means, bank[take], 96, 3)
        count = (scores.argmax(1) == y).sum()
        if count > best:
            best = count
            payload = encode(multiplier, group, codes[take][ids])
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    def load(name, offset):
        with gzip.open(args.data / f'train-{name}-ubyte.gz') as stream:
            return np.frombuffer(stream.read(), np.uint8, offset=offset)

    images = load('images-idx3', 16).reshape(60000, 28, 28)
    labels = load('labels-idx1', 8).reshape(60000)
    payload = train(project(describe(images[:50000])), labels[:50000])
    args.output.write_bytes(payload)
    correct = predict(images, payload) == labels
    print(payload.hex())
    print(f'Train {correct[:50000].sum()}/50000, validation {correct[50000:].sum()}/10000')


if __name__ == '__main__':
    main()
