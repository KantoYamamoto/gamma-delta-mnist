"""Penalize score changes under small shears, with no extra inference code."""
import numpy as np
import train_consensus as t
from preprocess import sample_rows
from .receiver import encode, check


def slant_views():
    """Return pairs of opposite horizontal shears around the image midpoint."""
    slope = .09 * (np.arange(28)[None, :, None] - 13.5)
    for direction in (-1, 1):
        parts = []
        for j in range(0, t.n, 625):
            rows = sample_rows(t.images[j:j+625], slope * direction)
            parts.append(t.basis(np.rint(rows).astype('B')))
        yield np.vstack(parts)


def fit(x, delta, strength):
    y = t.Y[:t.n]
    standard = .00038 * np.diag(x.T @ x).mean()
    # Compare regularization levels by matching the trace of each penalty.
    penalty = delta.T @ delta
    penalty *= standard / penalty.diagonal().mean()
    penalty = np.eye(54, dtype='f')*standard + strength*penalty
    step = np.linalg.inv((x.T @ x + penalty).astype('d')).astype('f')
    w = np.zeros((54, 10), 'f')
    hot = np.eye(10, dtype='f')[y]
    velocity = 0
    for _ in range(180):
        z = x @ w
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        grad = x.T @ (hot - p) - penalty @ w
        velocity = .7*velocity + 3*(step @ grad)
        w += velocity
    _, H = t.curvature(x, y, w, 1.55, 0, 0, 2e-6)
    H += np.kron(penalty - standard*np.eye(54, dtype='f'), np.eye(10, dtype='f')) / t.n
    return w, H


def shifted(raw, offset):
    x = raw.copy()
    x[:, 0] += 756*offset
    return t.std(x)


def main():
    a = t.basis(t.images)
    left, right = slant_views()
    b = t.table()
    for factor in [0, .5, 2]:
        candidates = []
        for j, k in [(277, 425), (408, 475), (834, 525)]:
            x = shifted(a[:t.n], k)
            delta = .5 * (shifted(right, k) - shifted(left, k))
            w, H = fit(x, delta, factor)
            init, rng = t.seed(x, b, w, H, j)
            middle = t.homeostasis(x, b, init[:1], rng, steps=17, N=42)
            ids = t.make(x, b, middle[None], rng, 51, 34)
            train, offset = t.calibrate(a[:t.n] @ b[ids]/756, t.Y[:t.n], b[ids[0]])
            print('tangent', factor, j, int(offset), int(train), flush=True)
            candidates.append((int(train), j, int(offset), ids, w, k))
        hits, j, off, ids, w, k = max(candidates, key=lambda rec: rec[0])
        for _, ident, bias, model, _, _ in candidates:
            print('holdout', factor, ident, t.counts(shifted(a, bias), b[model])[1], flush=True)
        src = encode(ids, off)
        with open('mimo/trial_tangent' + str(factor).replace('.', '_') + '.py', 'wb') as f:
            f.write(src)
        teacher = t.counts(shifted(a, k), w)
        expected = (shifted(a[t.n:], off) @ b[ids]).argmax(1)
        print('selected', factor, j, 'teacher', teacher, 'student', hits,
              check(src, expected), 'bytes', len(src), flush=True)


if __name__ == "__main__":
    main()
