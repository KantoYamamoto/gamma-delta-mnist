"""Apply TVQ to two fixed MNIST decoders. Only the training split is read.

Run from total_size/mnist-153 with python -B -m tvq.train 140 (or 153).
The default compares a fresh fit with the recorded strings. --save replaces
the record and chosen program. Validation runs only after all strings are fixed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import train_consensus as t
from compact import train_fourier140 as fourier
from mimo import train_pda
from .verify import audit, reference, selected_program

SEEDS = (11, 27, 43)


def project(latent, table):
    """Exact Euclidean nearest neighbor. The omitted row norm is constant."""
    return (latent @ table.T - .5 * (table * table).sum(1)).argmax(1)


def gradient(x, y, quantized, teacher):
    """Gradient with respect to the hard weights, passed through unchanged."""
    scores = x @ quantized
    if teacher is not None:
        # Mean absolute error on the ten teacher scores.
        return x.T @ np.sign(scores - x @ teacher) / scores.size

    # For the warm start use .27 * CE / (1 + .16 CE) at temperature .27.
    # Continue linearly above CE = -log(1e-20) to keep a nonzero weight.
    rows = np.arange(len(y))
    scores[rows, y] -= .09
    prob = np.exp((scores - scores.max(1, keepdims=True)) / .27)
    prob /= prob.sum(1, keepdims=True)
    damp = (1 - .16 * np.log(prob[rows, y].clip(min=1e-20)))**-2
    prob[rows, y] -= 1
    return x.T @ (prob * damp[:, None]) / len(y)


def trajectory(x, y, table, start, teacher, seed, steps=1600, period=25):
    """Keep float weights across Adam steps. Read out a hard string each time."""
    rng = np.random.default_rng(seed)
    latent = start.copy()
    m, v = np.zeros_like(start), np.zeros_like(start)
    ids = project(latent, table)
    yield ids
    for step in range(1, steps + 1):
        rows = rng.integers(len(y), size=1024)
        g = gradient(x[rows], y[rows], table[ids], teacher)
        m = .9 * m + .1 * g
        v = .999 * v + .001 * g**2
        rate = .004 * (1 + np.cos(np.pi * (step - 1) / steps)) / 2
        latent -= rate * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
        ids = project(latent, table)
        if step % period == 0:
            yield ids


def problem(size, images):
    if size == 140:
        return fourier.features(images), fourier.alphabet(), (.065, .092, .062, .3)
    if size == 153:
        raw = t.basis(images)
        raw[:, 0] += 756 * 475
        return t.std(raw), t.table(), (.08, .126, .052, .12)
    raise ValueError("Expected a 140 or 153 byte decoder")


def fit(size):
    x, table, params = problem(size, t.images[:t.n])
    y = t.Y[:t.n]
    teacher = t.train(x, y, .00038, 180)
    teacher *= .5 / teacher.std()
    target = x @ teacher
    base = reference(size)
    rounded = project(teacher, table)

    def l1(ids):
        return np.abs(x @ table[ids] - target).mean()

    def loss(ids):
        return t.game(x, y, table, ids[None], *params)[0]

    def record(method, seed, ids, origin, trace=None):
        row = dict(method=method, seed=seed, changed=int((ids != origin).sum()),
                   fit=int(((x @ table[ids]).argmax(1) == y).sum()),
                   score_mae=round(float(l1(ids)), 7), fit_loss=round(float(loss(ids)), 8),
                   letters=bytes(t.chars[ids].astype('B')).decode('ascii'))
        if trace is not None:
            row['distinct'] = len(np.unique(trace, axis=0))
        print(size, method, seed, row['fit'], row['fit_loss'], flush=True)
        return row

    rows = [record('incumbent', None, base, base), record('rounded', None, rounded, rounded)]
    for seed in SEEDS:
        path = list(trajectory(x, y, table, teacher, teacher, seed))
        cold = min(path, key=l1)
        rows.append(record('tvq', seed, cold, rounded, path))
        for method, start in [('rounded+search', rounded), ('tvq+search', cold)]:
            final = train_pda.refinement(x, table, start[None], seed)
            rows.append(record(method, seed, final, start))

        for method, teacher_arg, criterion in [('warm-mae', teacher, l1),
                                               ('warm-margin', None, loss)]:
            path = list(trajectory(x, y, table, table[base], teacher_arg, seed))
            rows.append(record(method, seed, min(path, key=criterion), base, path))

    # Mark one run per method on fitting loss only. Never rank by holdout hits.
    for method in {row['method'] for row in rows}:
        group = [row for row in rows if row['method'] == method]
        key = 'score_mae' if method in ('tvq', 'warm-mae') else 'fit_loss'
        min(group, key=lambda row: row[key])['selected'] = True
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('size', type=int, choices=(140, 153))
    parser.add_argument('--save', action='store_true', help='replace the experiment record')
    args = parser.parse_args()
    rows = fit(args.size)
    source = selected_program(args.size, rows)
    x, table, _ = problem(args.size, t.images[t.n:])
    audit(args.size, rows, x, table)
    path = Path('tvq') / f'results{args.size}.json'
    program = Path('tvq') / f'tvq{args.size}.py'
    if args.save:
        path.write_text(json.dumps(rows, indent=2) + '\n')
        program.write_bytes(source)
    elif rows != json.loads(path.read_text()) or program.read_bytes() != source:
        raise SystemExit(f"Different training trajectory from {path}")
    else:
        print('Matched', path)


if __name__ == '__main__':
    main()
