"""Optional experiment combining six from-scratch 147-byte PDA solutions."""
import numpy as np
import train_consensus as t
from . import train_pda147 as fit
from mimo.train_pda import check


def fuse(x, b, parents, seed):
    """Use a prior over characters while searching near mixtures of parents."""
    rng = np.random.default_rng(seed)
    pool = []
    for _ in range(10):
        scale = 10**rng.uniform(-.65, .55)
        g = rng.dirichlet(np.full(len(parents), scale)).astype('f')
        center = (b[parents] * g[:, None, None]).sum(0)
        pts = rng.integers(t.n, size=24600)
        grad, H = t.curvature(x[pts], t.Y[pts], center, rng.uniform(.28, .61),
                              rng.uniform(.05, .18), rng.uniform(.04, .21), 3e-6)
        h, v = t.smooth(H, grad, 10**rng.uniform(-.5, .72))
        weight = rng.uniform(.04, .23)
        h += weight * H
        v += weight * grad.ravel()
        pool.append(t.batchanneal(b, h, v, center, parents, rng))
    pool = np.unique(np.vstack(pool), axis=0)
    sub = rng.integers(t.n, size=7300)
    losses = []
    for part in np.array_split(pool, 1 + len(pool)//90):
        losses.append(t.game(x[sub], t.Y[sub], b, part, .101, .173, .084, .076))
    loss = np.concatenate(losses)
    # Preserve strings far from all parents to maintain diversity.
    near = (pool[:, None] != parents).sum(2).min(1)
    choices = []
    for threshold in (4, 9, 14):
        valid = np.where(near >= threshold)[0]
        choices.extend(valid[loss[valid].argsort()[:9]])
    final = pool[np.unique(choices)]
    scores = t.game(x[:t.n], t.Y[:t.n], b, final, .102, .165, .064, .118)
    ids = final[scores.argsort()[:6]]
    v = t.homeostasis(x, b, ids, rng, steps=19, N=48)
    return t.make(x, b, v[None], rng, 51, 38)


def main():
    x = t.std(t.basis(t.images))
    b = fit.table()
    w, H = t.learner(x)
    seq = np.stack([fit.fit(x, b, w, H, seed)[1] for seed in fit.SEEDS])
    print('initial mean', t.counts(x, b[seq].mean(0)), flush=True)
    candidates = []
    for seed in range(1750, 1755):
        z = fuse(x, b, seq, seed)
        loss = t.game(x[:t.n], t.Y[:t.n], b, z[None], .061, .125, .055, .17)
        candidates.append((float(loss[0]), seed, z))
        print('fit', seed, loss, t.counts(x, b[z]), fit.encode(z), flush=True)
        seq = np.vstack([seq, z])
    _, seed, z = min(candidates, key=lambda record: record[0])
    src = fit.encode(z)
    with open('compact/combined147.py', 'wb') as f:
        f.write(src)
    correct = check(src)
    assert correct == t.counts(x, b[z])[1]
    print('verified', len(src), seed, correct)


if __name__ == '__main__':
    main()
