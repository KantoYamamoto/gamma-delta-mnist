"""Refit subsets of the 54 characters using twelve earlier training runs.

Run python -B -m mimo.train_refocus from total_size/mnist-153/. The parent
programs are local training artifacts. Only the resulting 153 bytes run
during inference.
"""
from pathlib import Path
import numpy as np
import train_consensus as t
from .receiver import check, encode

PARENTS = (
    "consensus", "mimo/candidate_covariance", "mimo/trial_reference",
    "mimo/trial_tangent0", "mimo/trial_tangent0_5", "mimo/trial_tangent2",
    "mimo/trial_diversity", "mimo/slant_distilled", "mimo/slant_raw",
    "mimo/slant_paired", "mimo/candidate_scalar", "mimo/candidate_control",
)


def load_parent(name):
    program = Path(name + ".py").read_bytes()
    letters = program.split(b"[*b'")[1].split(b"']")[0]
    ids = np.searchsorted(t.chars, list(letters))
    offset = int(program.split(b"g(g(X))+")[1].split(b")")[0])
    if encode(ids, offset) != program:
        raise ValueError("Unexpected parent " + name)
    return ids


def search(x, y, table, population, seed=1194, discrete=.12, steps=65):
    """Use the parents' mean as a guide, keeping one discrete string."""
    rng = np.random.default_rng(seed)
    mean = table[population].mean(0)

    def loss(codes, rows=slice(None)):
        return t.game(x[rows], y[rows], table, codes, .08, .126, .052, discrete)

    initial = loss(population)
    best = population[initial.argmin()].copy()
    score = initial.min()
    beam = population.copy()
    for step in range(steps):
        if step % 5 == 0:
            parent = best.copy()
        mix = rng.uniform(.06, .47)
        w = (1-mix) * table[parent] + mix * mean
        sample = rng.integers(len(y), size=14500)
        grad, curvature = t.curvature(
            x[sample], y[sample], w, rng.uniform(.24, .53),
            rng.uniform(.06, .23), rng.uniform(.02, .158), 5e-6)
        h, g = t.smooth(curvature, grad, rng.uniform(.55, 6.2))
        weight = rng.uniform(.04, .3)
        h += weight * curvature
        g += weight * grad.ravel()

        # Penalize changes at a different subset of positions in each round.
        anchors = rng.choice(54, rng.integers(5, 36), replace=False)
        idx = (anchors[:, None]*10 + np.arange(10)).ravel()
        penalty = np.median(h.diagonal()) * 8.
        h[idx, idx] += penalty
        g[idx] -= penalty * (table[parent] - w).ravel()[idx]

        starts = np.vstack([beam[:5], np.tile(parent, (6, 1)), population[:4]])
        proposals = t.batchanneal(table, h, g, w, starts, rng, R=51, L=35)
        options = np.unique(np.vstack([proposals, parent]), axis=0)
        beam = options[loss(options, sample).argsort()[:7]]
        costs = loss(beam)
        if costs.min() < score:
            best = beam[costs.argmin()].copy()
            score = costs.min()
        parent = beam[(costs + rng.uniform(0, .006, len(beam))).argmin()].copy()
    return best


def main():
    population = np.stack([load_parent(name) for name in PARENTS])
    raw = t.basis(t.images)
    raw[:, 0] += 756 * 475
    x = t.std(raw)
    table = t.table()
    best = search(x[:t.n], t.Y[:t.n], table, population)
    source = encode(best)
    print("Changed positions vs PDA (one-based)", np.flatnonzero(best != population[1]) + 1)
    print("Fit and holdout", t.counts(x, table[best]))
    print("Exact holdout", check(source, (x[t.n:] @ table[best]).argmax(1)))
    Path("mimo/trial_refocus.py").write_bytes(source)


if __name__ == "__main__":
    main()
