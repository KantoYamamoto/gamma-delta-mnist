"""Compare training-only handwriting alignment with fitting the original images.

Run python -m mimo.slant from total_size/mnist-153/ with uncompressed MNIST
training files in data/. The four matched starts use original Consensus
training seeds and starting offsets. Each of the three strategies learns new
weights from the first 50,000 training examples. Validation images never
enter teacher training, character search, offset tuning, or model selection.
"""
import numpy as np

import train_consensus as t
from preprocess import transforms


STARTS = ((50, 395), (44, 418), (59, 492), (56, 432))
MODES = ('raw', 'paired', 'distilled')


def measurements():
    """Create slope-corrected views for fitting only."""
    partial, full = [], []
    for j in range(0, t.n, 768):
        views = transforms(t.images[j:min(t.n, j + 768)])
        for name, target in [('Deskew +25%', partial), ('Deskew +100%', full)]:
            key, pixels = next(views)
            assert name == key
            target.append(t.basis(np.rint(pixels).clip(0, 255).astype('B')))
    return t.basis(t.images), np.vstack(partial), np.vstack(full)


def features(a, offset):
    z = a.copy()
    z[:, 0] += offset * 756
    return t.std(z)


def transfer(x, teacher):
    """Train a student on raw images with labels softened by the aligned teacher."""
    y = t.Y[:t.n]
    target = np.eye(10, dtype='f')[y]
    scaled = teacher / 1.5
    prob = np.exp(scaled - scaled.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    target = 0.6 * target + 0.4 * prob
    gram = x.T @ x
    reg = 0.00038 * gram.diagonal().mean()
    inv = np.linalg.inv(gram.astype('d') + reg * np.eye(x.shape[1])).astype('f')
    w = np.zeros((x.shape[1], 10), 'f')
    velocity = 0
    for _ in range(180):
        z = x @ w
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        velocity = 0.7 * velocity + 3 * (inv @ (x.T @ (target - p) - reg * w))
        w += velocity
    return w


def student(x, partial, full, mode):
    y = t.Y[:t.n]
    if mode == 'raw':
        return t.learner(x)
    if mode == 'paired':
        w = t.train(np.vstack([x, partial]), np.tile(y, 2), 0.00038, 180)
    elif mode == 'distilled':
        teacher = t.train(full, y, 0.00038, 180)
        w = transfer(x, full @ teacher)
    else:
        raise ValueError(mode)
    _, h = t.curvature(x, y, w, 1.55, 0, 0, 2e-6)
    return w, h


def encode(ids, offset):
    source = (b"from numpy import*;g=gradient;p=argmin(47**c_[6:16]%[*b'"
              + bytes(t.chars[ids].astype('B')) + b"']@fft.irfftn(X*g(g(X))+"
              + str(offset).encode() + b").T[:3,:3].flat)")
    assert len(source) < 154 and all(32 <= byte < 127 for byte in source)
    return source


def train_one(raw, x, partial, full, table, mode, seed):
    y = t.Y[:t.n]
    w, h = student(x, partial, full, mode)
    real_hits = int(((x @ w).argmax(1) == y).sum())
    candidates, rng = t.seed(x, table, w, h, seed)
    ids = t.homeostasis(x, table, candidates[:1], rng, steps=17, N=42)
    ids = t.make(x, table, ids[None], rng, 51, 32)
    _, offset = t.calibrate(raw @ table[ids] / 756, y, table[ids[0]])
    hits = int(((features(raw, offset) @ table[ids]).argmax(1) == y).sum())
    print('Fit', mode, seed, real_hits, hits, int(offset), flush=True)
    return hits, w, ids, int(offset)


def evaluate(raw, results):
    """Freeze one file per strategy before reading validation scores."""
    selected = {}
    for mode in MODES:
        records = [record for record in results if record[0] == mode]
        _, seed, _, hits, _, ids, offset = max(records, key=lambda z: z[3])
        source = encode(ids, offset)
        filename = 'mimo/slant_' + mode + '.py'
        with open(filename, 'wb') as f:
            f.write(source)
        selected[mode] = (seed, source)
        print('Selected', mode, seed, hits, filename, len(source), flush=True)
    print('Mode seed train_hits unrestricted_validation compressed_validation')
    for mode, seed, k, hits, w, ids, offset in results:
        real = features(raw[t.n:], k) @ w
        compressed = features(raw[t.n:], offset) @ t.table()[ids]
        scores = [int((s.argmax(1) == t.Y[t.n:]).sum()) for s in (real, compressed)]
        print(mode, seed, hits, *scores, flush=True)
        if seed == selected[mode][0]:
            program = compile(selected[mode][1], mode, 'exec')
            predicted = []
            for image in t.images[t.n:]:
                scope = {'X': image}
                exec(program, scope)
                predicted.append(int(scope['p']))
            np.testing.assert_array_equal(predicted, compressed.argmax(1))
            print('Direct execution', mode, scores[1], flush=True)


def main():
    raw, partial, full = measurements()
    table = t.table()
    results = []
    for seed, k in STARTS:
        x = features(raw[:t.n], k)
        p = features(partial, k)
        f = features(full, k)
        for mode in MODES:
            result = train_one(raw[:t.n], x, p, f, table, mode, seed)
            results.append((mode, seed, k, *result))
    evaluate(raw, results)


if __name__ == '__main__':
    main()
