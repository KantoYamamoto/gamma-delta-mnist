"""Train on MNIST train indices 0:50000. Use the last 10,000 for validation."""
import argparse
import ctypes
import gzip
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .model import bit_counts, codebook, encode, project, unpack


_loss = ctypes.CDLL(str(Path(__file__).resolve().with_name('loss.so')))
_loss.losses.argtypes = ([ctypes.c_int] * 2 + [ctypes.c_void_p] * 4
                         + [ctypes.c_float] * 3 + [ctypes.c_void_p])
_loss.losses.restype = None


def fit(x, labels):
    """Start at the minimizer of regularized multi-class log loss."""
    a = x.astype(float)
    targets = np.eye(10)[labels]

    def objective(w):
        scores = a @ w.reshape(-1, 10)
        scores -= scores.max(axis=1, keepdims=True)
        u = np.exp(scores)
        z = u.sum(1, keepdims=True)
        value = np.log(z).sum() - np.sum(scores * targets) + .1 * w @ w
        grad = a.T @ (u/z - targets)
        return float(value), grad.ravel() + .2 * w

    optimum = minimize(objective, np.zeros(a.shape[1] * 10), jac=True,
                       method='L-BFGS-B', options={'maxiter': 100})
    return optimum.x.reshape(-1, 10)


def refine(x, labels, seed, bits, indices, schedule):
    """Reconsider each index with the other columns held fixed."""
    rng = np.random.default_rng(seed + 197)
    bank = codebook(seed, max(bits))
    tables = [np.ascontiguousarray(bank[:1 << int(b)].T) for b in bits]
    indices = indices.copy()
    for sample, margin, cutoff, discount in schedule:
        rows = rng.choice(len(labels), sample, replace=False)
        columns = np.ascontiguousarray(x[rows].T, dtype=np.float32) * .25
        y = labels[rows].astype('B')
        scores = columns.T @ bank[indices].astype('f')
        for k in rng.permutation(len(columns)):
            column = columns[k, :, None]
            scores -= column * bank[indices[k]]
            table = tables[k]
            loss = np.empty(table.shape[1], np.float32)
            _loss.losses(sample, len(loss), y.ctypes.data, scores.ctypes.data,
                         column.ctypes.data, table.ctypes.data, margin, cutoff,
                         discount, loss.ctypes.data)
            indices[k] = loss.argmin()
            scores += column * bank[indices[k]]
    return indices


def train(x, labels, size):
    x = x.copy()
    x /= x.std() / .13
    initial = fit(x, labels)
    initial = initial / initial.std() * 20
    bits = bit_counts(x.shape[1], size * 8 - 8)
    schedule = ([(4500, 1.25, 1.5, 0)] * 4 + [(9000, .9, .9, .6)] * 3
                + [(14000, .65, .65, .85)] * 3)

    def trial(seed, indices, steps):
        indices = refine(x, labels, seed, bits, indices, steps)
        payload = encode(seed, indices, size)
        correct = ((x @ unpack(payload)).argmax(1) == labels).sum()
        return correct, seed, indices, payload

    runs = []
    for seed in range(64):
        bank = codebook(seed, max(bits))
        nearest = np.array([((bank[:1 << int(b)] - row)**2).sum(1).argmin()
                            for row, b in zip(initial, bits)])
        runs.append(trial(seed, nearest, schedule))

    for _, seed, indices, _ in sorted(runs, key=lambda run: -run[0])[:5]:
        runs.append(trial(seed, indices, [(len(x), .5, .75, .95)] * 5))
    return max(runs, key=lambda run: run[0])[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path, help='directory with the two train-*.gz files')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    def load(part, skip):
        with gzip.open(args.data / ('train-' + part + '-ubyte.gz')) as f:
            return np.frombuffer(f.read(), np.uint8)[skip:]

    images = load('images-idx3', 16).reshape(60000, 28, 28)
    labels = load('labels-idx1', 8).reshape(60000)
    if labels.max() >= 10:
        raise ValueError('invalid training labels')
    x = project(images, 18)
    payload = train(x[:50000], labels[:50000], 29)
    args.output.write_bytes(payload)
    correct = (x @ unpack(payload)).argmax(1) == labels
    print(payload.hex())
    print(f'Train {correct[:50000].sum()}/50000, validation {correct[50000:].sum()}/10000')


if __name__ == '__main__':
    main()
