"""Fit a complete 149-byte digit classifier with an additive ink channel.

Uses the two original MNIST training IDX files in data/ and the shared
train_consensus.py and train_pda.py modules. No external weights are read.
"""
import numpy as np
import train_consensus as t
from mimo import train_pda as pda


def ink_features(invert=False):
    """The same ink image added to all six fields changes only channel zero."""
    raw = t.basis(t.images)
    r, c = np.indices((28, 28))
    u, v = np.indices((3, 3))
    response = np.cos(2*np.pi*(u[:, :, None, None]*c/54 + v[:, :, None, None]*r/28))
    response[:, :, :, [0, -1]] *= .5
    ink = ~t.images if invert else t.images
    raw[:, ::6] += ink.reshape(-1, 784).astype('f') @ response.reshape(9, 784).T.astype('f').copy()
    return raw


def alphabet(first, sign):
    """Match NumPy integer wraparound before centering each character."""
    w = (t.chars[:, None] ** np.arange(first, first + 10)).astype('d')
    w -= w.mean(1, keepdims=True)
    w *= sign * .5 / w.std()
    return w.astype('f')


def program(ids, first, sign, invert):
    symbol = bytes(t.chars[ids].astype('B'))
    decide = b'argmax' if sign == 1 else b'argmin'
    power = ('**c_[%d:%d]' % (first, first + 10)).encode('ascii')
    extra = b'+~X' if invert else b'+X'
    code = (b'from numpy import*;g=gradient;p=' + decide + b"([*b'" + symbol
            + b"']" + power + b'@fft.irfftn(X*g(g(X))' + extra + b').T[:3,:3].flat)')
    assert len(code) == 149 and all(32 <= n <= 126 for n in code)
    return code


def fit(x, b, teacher, seed, covariance):
    if covariance:
        _, top = pda.full_start(x, b, *teacher, seed)
        rng = np.random.default_rng(473811 + seed)
    else:
        top, rng = t.seed(x, b, *teacher, seed)
    state = t.homeostasis(x, b, top[:1], rng, steps=17, N=42)
    return t.make(x, b, state[None], rng, 51, 34)


def verify(code, expected):
    program = compile(code, 'ink149.py', 'exec')
    predictions = []
    for image in t.images[t.n:]:
        scope = {'X': image.copy()}
        exec(program, scope)
        predictions.append(int(scope['p']))
    np.testing.assert_array_equal(predictions, expected)
    return int(np.count_nonzero(predictions == t.Y[t.n:]))


def loss(x, b, ids):
    return t.game(x[:t.n], t.Y[:t.n], b, ids[None], .061, .125, .055, .17)[0]


def recompress(x, b, group, seed):
    """Recover one legal string from randomly weighted ensemble predictions."""
    rng = np.random.default_rng(seed)
    candidates = []
    for k in range(8):
        if k == 0:
            center = b[group].mean(0)
        else:
            weight = rng.dirichlet(np.full(len(group), rng.uniform(.35, 2.1))).astype('f')
            center = np.sum(b[group] * weight[:, None, None], axis=0)
        sample = rng.integers(t.n, size=26200)
        g, H = t.curvature(x[sample], t.Y[sample], center, rng.uniform(.28, .56),
                           rng.uniform(.05, .19), rng.uniform(.04, .20), 3e-6)
        h, v = t.smooth(H, g, 10 ** rng.uniform(-.55, .66))
        damp = rng.uniform(.04, .24)
        h += damp * H
        v += damp * g.ravel()
        candidates.append(t.batchanneal(b, h, v, center, group, rng, R=145, L=54))
    pool = np.unique(np.vstack(candidates), axis=0)
    # Avoid selecting an exact copy of a parent at the beginning.
    distance = (pool[:, None] != group).sum(2).min(1)
    pool = pool[distance >= 3]
    short = rng.integers(t.n, size=7300)
    prices = np.concatenate([
        t.game(x[short], t.Y[short], b, part, .10, .18, .084, .076)
        for part in np.array_split(pool, 1 + len(pool)//92)
    ])
    pool = pool[prices.argsort()[:30]]
    full = t.game(x[:t.n], t.Y[:t.n], b, pool, .102, .165, .064, .118)
    shortlist = pool[full.argsort()[:6]]
    start = t.homeostasis(x, b, shortlist, rng, steps=21, N=48)
    return t.make(x, b, start[None], rng, 51, 44)


STARTS = [(42, False), (43, True), (70, False), (55, True)]


def train(first, sign, invert, fusion_seeds, name):
    x = t.std(ink_features(invert))
    b = alphabet(first, sign)
    teacher = t.learner(x)
    parents = [fit(x, b, teacher, seed, mode) for seed, mode in STARTS]
    for pair, ids in zip(STARTS, parents):
        print(name, 'parent', pair, t.counts(x, b[ids]), loss(x, b, ids), flush=True)
    group = np.stack(parents)
    print(name, 'uncompressed', t.counts(x, b[group].mean(0)), flush=True)
    candidates = list(parents)
    for seed in fusion_seeds:
        ids = recompress(x, b, group, seed)
        print(name, 'student', seed, t.counts(x, b[ids]), loss(x, b, ids), flush=True)
        candidates.append(ids)
    ids = min(candidates, key=lambda ids: loss(x, b, ids))
    code = program(ids, first, sign, invert)
    with open("compact/" + name, 'wb') as f:
        f.write(code)
    hits = verify(code, (x[t.n:] @ b[ids]).argmax(1))
    print(name, 'selected', len(code), t.counts(x, b[ids])[0], hits, flush=True)


if __name__ == '__main__':
    train(9, -1, True, [545, 629], 'complement149.py')
    train(10, 1, False, [545, 629], 'ink149.py')
    train(11, -1, False, [545, 629], 'powers149.py')
