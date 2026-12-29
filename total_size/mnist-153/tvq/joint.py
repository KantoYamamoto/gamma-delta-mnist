"""Joint projection of a continuous 48-by-10 latent matrix during fitting."""
import numpy as np
import train_consensus as t
from compact.train_fourier140 import alphabet, features, program
from mimo import train_pda
from mimo.receiver import check

SEEDS = (31, 59, 75, 91, 107, 123, 139, 155, 171, 187, 203, 219)


def fit(x, y, b, start, seed, steps=55, retention=0.28, verbose=False):
    """Rank combinations by a local metric, then check full fitting loss."""
    rng = np.random.default_rng(seed)
    state = start.copy()
    latent = b[state].copy()
    memo = {}

    def cost(ids):
        key = ids.tobytes()
        if key not in memo:
            s = x @ b[ids]
            gold = s[np.arange(len(y)), y].copy()
            s[np.arange(len(y)), y] = -np.inf
            gaps = s.max(1) - gold
            bad = np.count_nonzero(gaps >= 0)
            smooth = (1 / (1 + np.exp(np.clip(-(gaps + 0.065) / 0.092, -40, 40)))).mean()
            memo[key] = (bad / len(y) + 0.22 * float(smooth), len(y) - bad)
        return memo[key]

    best = state.copy()
    value = cost(best)
    if verbose:
        print('before', value, flush=True)
    trials = 22
    banned = np.zeros((len(start), len(b)), dtype=int)
    rows = np.arange(len(start))
    for i in range(steps):
        if i and i % 18 == 0:
            state = best.copy()
            latent = b[state].copy()
        sample = rng.integers(len(x), size=18800)
        q = b[state]
        # Straight-through gradient at the current hard classification weights.
        g, H = t.curvature(x[sample], y[sample], q, rng.uniform(.086, .29),
                           rng.uniform(.1, .43), rng.uniform(.01, .11), 4e-6)
        A, G = t.smooth(H, g, 10 ** rng.uniform(-0.6, 1.14))
        extra = 10 ** rng.uniform(-2, -0.55)
        A += extra * H
        G += extra * g.ravel()
        scale = np.median(np.diag(A))
        damping = scale * rng.uniform(0.003, 0.051)
        direction = np.linalg.solve(A + np.eye(len(A), dtype='f') * damping, G)
        # Pull the continuous state toward its discrete projection before
        # applying the gradient. Zero retention removes all latent memory.
        center = (retention * latent + (1 - retention) * q).ravel()
        lengths = rng.uniform(0.19, 1.45, (trials, 1)).astype('f')
        proposed = center - lengths * direction
        proposed[0] = center - 0.74 * direction
        init = np.tile(state, (trials, 1))
        heat = scale * rng.uniform(0.044, 0.3)
        # Approximate joint quantization under the local metric A. Every
        # coordinate sweep checks all 93 symbols. Pair moves and short-term
        # exclusion can cross local minima of independent rounding.
        moves = t.gsolve(b, A, -proposed @ A, init, rng, heat, heat * 0.046, steps=21)
        pull = (q.ravel() - proposed[0]) @ A
        neighbors = t.pair(b, state, A, pull, rng, N=56, k=15)
        proposed = np.vstack([proposed, np.repeat(proposed[:1], len(neighbors), axis=0)])
        moves = np.vstack([moves, neighbors])
        unique, keep = np.unique(moves, axis=0, return_index=True)
        allowed = (banned[rows, unique].max(1) <= i) & (unique != state).any(1)
        if not np.any(allowed):
            continue
        unique, keep = (unique[allowed], keep[allowed])
        # Price ten promising strings on the full fitting set.
        estimate = t.game(x[sample[:5600]], y[sample[:5600]], b, unique,
                          .05, .11, .051, .34)
        short = estimate.argsort()[:10]
        exact = [cost(unique[k]) for k in short]
        if min(exact) < value:
            value = min(exact)
            best = unique[short[exact.index(value)]].copy()
            if verbose:
                print('gain', i, value, program(best), flush=True)
        scores = np.array([item[0] for item in exact])
        if i % 18 < 10:
            scores += rng.normal(0, rng.uniform(0.0001, 0.00155), len(scores))
        pos = scores.argmin()
        if exact[pos][0] <= value[0] + 0.007:
            changed = state != unique[short[pos]]
            banned[changed, state[changed]] = i + rng.integers(4, 8)
            state = unique[short[pos]]
            latent = proposed[keep[short[pos]]].reshape(q.shape)
        else:
            state = best
            latent = b[state].copy()
    if verbose:
        print('end', seed, len(memo), value, program(best), flush=True)
    return value, best


def run(seeds=SEEDS):
    x = features(t.images[:t.n])
    y = t.Y[:t.n]
    b = alphabet()
    w, H = t.learner(x)
    trials = []
    for seed in seeds:
        _, top = train_pda.full_start(x, b, w, H, seed)
        rng = np.random.default_rng(833215 + seed)
        warm = t.homeostasis(x, b, top[:1], rng, steps=8, N=42)
        loss = t.game(x, y, b, warm[None], .085, .172, .07, .18)[0]
        print('PDA seed', seed, 'loss', loss, flush=True)
        trials.append((loss, seed, warm))

    finalists = []
    for _, seed, warm in sorted(trials)[:4]:
        cost, ids = fit(x, y, b, warm, seed)
        print('Refined seed', seed, 'loss, hits', cost, flush=True)
        finalists.append((cost, seed, ids, warm))
    _, seed, ids, warm = min(finalists)
    print('Selected seed', seed, flush=True)
    _, no_memory = fit(x, y, b, warm, seed, retention=0)

    holdout = features(t.images[t.n:])
    for name, codes in [('PDA', warm), ('No memory', no_memory), ('Joint STE', ids)]:
        text = program(codes)
        expected = (holdout @ b[codes]).argmax(1)
        correct = int(((x @ b[codes]).argmax(1) == y).sum())
        print(name, 'fit', correct, 'validation', check(text, expected), text, flush=True)
    return program(ids)


if __name__ == '__main__':
    run()
