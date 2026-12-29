"""How repeatable is the PDA effect? Nine new paired starts, no selection.

Run after train_pda.py. Only training IDX data are used. No program is
emitted and no weight, score or decision is fed back into the main search.
"""
import numpy as np
import train_consensus as t
from .train_pda import full_start, refinement, OFFSET


def repeat(seeds):
    raw = t.basis(t.images)
    raw[:, 0] += 756 * OFFSET
    x, b = t.std(raw), t.table()
    w, H = t.learner(x)
    print("seed control_fit control_holdout covariance_fit covariance_holdout")
    records = []
    for seed in seeds:
        control, _ = t.seed(x, b, w, H, seed)
        _, covariance = full_start(x, b, w, H, seed)
        row = []
        for ids in (control, covariance):
            result = refinement(x, b, ids, seed)
            row.extend(t.counts(x, b[result]))
        records.append(row)
        print(seed, *row, flush=True)
    return np.array(records)


if __name__ == "__main__":
    scores = repeat(range(59, 188, 16))
    d = scores[:, 3] - scores[:, 1]
    print("Mean validation hits", scores[:, [1, 3]].mean(0))
    print("Covariance wins, ties and losses", (d > 0).sum(), (d == 0).sum(), (d < 0).sum())
