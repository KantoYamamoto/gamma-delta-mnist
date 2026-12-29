"""Compare two training runs with their mean and a single set of 54 symbols.

This training-only experiment never loads the official test set. It uses
local training utilities to rebuild the two runs. No inference file imports
this module. Run it from the directory containing the training scripts.
"""
import numpy as np
import train_tandem as t
import train_trio as trio


def train_one(raw, shift, offset, table):
    x = t.std(raw + shift * offset)
    start, rng = t.seed(x, table, *t.learner(x))
    ids = t.homeostasis(x, table, start[:1], rng, steps=17, N=42)
    ids = t.make(x, table, ids[None], rng, 51, 43)
    if offset == 365:
        ids = trio.fit(x, table, ids, seed=638, steps=32)
        ids = trio.polish(x, table, ids)
    return ids, x @ table[ids]


def report(label, z):
    good = z.argmax(1) == t.Y
    print(label, int(good[:t.n].sum()), int(good[t.n:].sum()), flush=True)


def main():
    raw = t.basis(t.images)
    shift = np.zeros_like(raw)
    shift[:, 0] = 756.
    b = t.table()
    left, z1 = train_one(raw, shift, 365, b)
    right, z2 = train_one(raw, shift, 625, b)
    print("Differing symbols", int((left != right).sum()))
    print("Model, first 50,000, last 10,000")
    report("Offset 365", z1)
    report("Offset 625", z2)
    target = (z1 + z2) * .5
    report("Two sets of scores, averaged", target)

    # Find a continuous map from the midpoint features to the two-run mean.
    x = t.std(raw + shift * 495)
    X = x[:t.n]
    start = .5 * b[left] + .5 * b[right]
    delta = np.linalg.solve(X.T @ X + np.eye(54, dtype="f") * 36.,
                            X.T @ (target[:t.n] - X @ start))
    w = start + delta
    report("One map with unconstrained weights", x @ w)

    # Compare independent projection with a joint search at fixed offset.
    dist = ((w[:, None] - b[None]) ** 2).sum(2)
    nearest = dist.argmin(1)
    report("Nearest character at each position", x @ b[nearest])
    rng = np.random.default_rng(4783)
    g, H = t.curvature(X, t.Y[:t.n], w, .411, .194, .1, .000001)
    h, linear = t.smooth(H, g, 1.55)
    h += .071 * H
    linear += .071 * g.ravel()
    runs = 134
    starts = np.stack([left, right])[rng.integers(2, size=runs)]
    starts[:runs//2] = np.where(rng.random((runs//2, 54)) < .5, right, left)
    cost = -w.ravel() @ h + rng.uniform(.2, 1.58, (runs, 1)).astype("f") * linear
    amp = np.median(h.diagonal()) * .335
    pop = t.gsolve(b, h, cost, starts, rng, amp, amp * .043, 90)
    pop = np.unique(pop, axis=0)
    scores = t.game(X[:9600], t.Y[:9600], b, pop, .102, .159, .074, .130)
    ids = t.homeostasis(x, b, pop[scores.argsort()[:12]], rng, steps=11, N=34)
    report("Joint search at offset 495", x @ b[ids])
    for step in range(2):
        _, offset = t.calibrate(raw[:t.n] @ b[ids] / 756, t.Y[:t.n], b[ids[0]])
        x = t.std(raw + int(offset) * shift)
        report("Joint search at offset " + str(offset), x @ b[ids])
        if step == 0:
            ids = trio.fit(x, b, ids, 50000, steps=21)


if __name__ == "__main__":
    main()
