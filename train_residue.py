"""Rebuild the 153-byte residue classifier from raw MNIST training files.

Put the two uncompressed training IDX files in DATA and run this script.
It writes retrained_residue.py in the working directory. The first 50,000
images supply all parameter updates and candidate scores. The remaining
10,000 training images are used here to report validation accuracy. The broader search used them for model selection.

The reference run uses NumPy 2.4.6, Apple Silicon and single-threaded
Accelerate. Changes in floating-point rounding can alter discrete choices.
"""
import numpy as np

DATA = "data"
n = 50000
alphabet = np.array([c for c in range(32, 127) if c not in (39, 92)])


def features(images):
    """Batch the two gradients over the same axes used for a single image."""
    parts = []
    for i in range(0, len(images), 128):
        x = images[i:i + 128].astype("f")
        gradient = np.stack(np.gradient(x, axis=(1, 2)), axis=1)
        exterior = (255 - x[:, None]) * gradient
        change = np.stack(np.gradient(exterior, axis=(1, 2, 3)), axis=1)
        field = x[:, None, None] * change
        spectrum = np.fft.ifftn(field, axes=(1, 2, 3))
        low = np.fft.irfft(spectrum[..., :3, :], axis=-1)[..., :3]
        parts.append(np.moveaxis(low.T, -1, 0))
    z = np.concatenate(parts).reshape(len(images), 54)
    # A positive per-image scale cancels from the argmax in inference.
    norm = np.maximum(1e-10, np.linalg.norm(z, axis=1, keepdims=True))
    return np.asarray(z / norm * 8, "f", order="C")


def train(x, y, reg=0.001, steps=50):
    """Fit the unconstrained classifier by preconditioned gradient descent."""
    n, m = x.shape
    gram = x.T @ x
    r = n * reg * gram.diagonal().mean() / n
    A = np.linalg.inv(gram.astype('d') + r * np.eye(m)).astype('f')
    W = np.zeros((m, 10), 'f')
    target = np.eye(10, dtype='f')[y]
    V = 0
    for i in range(steps):
        guess = x @ W
        p = np.exp(guess - guess.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        G = x.T @ (target - p) - r * W
        V = 0.7 * V + 3 * (A @ G)
        W += V
    return W


def curvature(a, y, w, temp, penalty, margin, reg):
    """Linear and quadratic terms of a robust multiclass margin objective."""
    row = np.arange(len(y))
    d, c = w.shape
    z = a @ w
    z[row, y] -= margin
    prob = np.exp((z - z.max(1, keepdims=True)) / temp)
    prob /= prob.sum(1, keepdims=True)
    CE = -np.log(prob[row, y].clip(1e-17))
    fact = (1 + penalty * CE) ** (-2) / len(y)
    Q = prob * fact[:, None]
    Q[row, y] -= fact
    G = a.T @ Q
    H = np.zeros((c, c, d, d), 'f')
    for i in range(c):
        for j in range(i):
            pair = a.T * (prob[:, i] * prob[:, j] * fact / temp) @ a
            H[i, i] += pair
            H[j, j] += pair
            H[i, j] = H[j, i] = -pair
    H = H.transpose(2, 0, 3, 1).copy().reshape(d * c, d * c)
    H.ravel()[::d * c + 1] += reg
    return (G, H)


def attenuation(h, q=1.0, power=0.7):
    """Reduce the penalty in high-curvature directions of the local fit."""
    v, U = np.linalg.eigh(h.astype(float))
    v = np.maximum(v, 0)
    power_weights = (1 + v / (q * v.mean())) ** (-power)
    z = power_weights * v
    return ((U * z @ U.T).astype('f'), (U * power_weights @ U.T).astype('f'))


def smooth(H, G, alpha):
    """Allow coordinated steps along the stiffest combinations of symbols."""
    scale = np.median(H.diagonal()) * alpha
    t = np.eye(len(H), dtype='f')
    inv = np.linalg.inv(t + H / scale)
    return ((t - inv) * scale, inv @ G.ravel())


def gsolve(b, H, cb, seeds, rng, start, end, steps=40, cold=True):
    """Anneal multiple discrete classifiers, updating the residual after each symbol."""
    d = seeds.shape[1]
    state = seeds.copy()
    M = len(state)
    diag = H.reshape(d, 10, d, 10)[np.arange(d), :, np.arange(d), :]
    diagB = b @ diag
    q = 0.5 * (diagB * b).sum(2)
    factor = (np.maximum(q.mean(1), 1e-07) / np.median(q.mean(1))) ** 0.3
    base = cb + b[state].reshape(M, -1) @ H
    for k in range(steps):
        strength = start * (end / start) ** (k / max(1, steps - 1))
        hot = not (cold and k >= steps - 3)
        if hot:
            noise = rng.standard_normal((d, M, len(b)), dtype='f') * (strength * factor)[:, None, None]
        for j in rng.permutation(d):
            sl = slice(10 * j, 10 * j + 10)
            src = state[:, j]
            scores = (base[:, sl] - diagB[j, src]) @ b.T + q[j]
            if hot:
                scores += noise[j]
            chosen = scores.argmin(1)
            base += (b[chosen] - b[src]) @ H[sl]
            state[:, j] = chosen
    return state


def stream(b, h, w, rng, N=56, steps=160):
    """Initialize a group of symbol assignments from the real-valued teacher."""
    sizes = np.sqrt(w.ravel() @ h @ w.ravel() / (h.trace() * 0.25))
    scales = np.linspace(0.68, 1.63, N, dtype='f') / sizes
    goal = -(w.ravel() @ h) * scales[:, None]
    seeds = rng.integers(len(b), size=(N, len(w)))
    amp = h.trace() / len(h) * 0.77
    return gsolve(b, h, goal, seeds, rng, amp, amp * 0.056, steps=steps)


def game(data, y, b, w, margin=0.1, T=0.19, part=0.1, discrete=0.15):
    """Smooth error count with a penalty for low confidence."""
    z = data @ b[w]
    row = np.arange(len(y))
    gold = z[:, row, y].copy()
    z[:, row, y] = -100
    gap = z.max(2) - gold
    soft = 1 / (1 + np.exp(np.clip(-(gap + margin) / T, -40, 40)))
    return ((gap >= 0) * discrete + soft + part * np.maximum(0, gap + 0.25)).mean(1)


def refine(x, y, b, codes, rng, steps=33, N=36):
    """Recompute the local fit using the most promising training assignments."""

    def loss(ids, sel, T=0.19, M=0.08):
        return game(x[sel], y[sel], b, ids, M, T, 0.045, 0.16)

    def select(candidates, t):
        pool = np.unique(candidates, axis=0)
        idx = rng.integers(n, size=3300)
        val = loss(pool, idx, T=0.24 - 0.09 * t, M=0.19 - 0.08 * t)
        subset = pool[val.argsort()[:7]]
        fine = loss(subset, slice(None), T=0.16 - 0.045 * t, M=0.1 - 0.05 * t)
        return subset[fine.argsort()]

    population = select(codes, 0)
    current = population[0]
    for i in range(steps):
        t = i / steps
        pts = rng.integers(n, size=9700)
        ud = rng.random()
        W = b[current]
        temp = rng.uniform(0.32, 0.65) - t * 0.117
        g, H = curvature(x[pts], y[pts], W, temp, rng.uniform(0.05, 0.24), rng.uniform(0.04, 0.19), 2e-06)
        stiff = 0.35 + 3.5 * rng.random()
        h, a = smooth(H, g, stiff)
        weak = np.exp(rng.uniform(-3.0, -0.75))
        h += weak * H
        a += weak * g.ravel()
        ids = np.tile(current, (N, 1))
        if ud < 0.3:
            ids[N // 2:] = population[rng.integers(len(population), size=N - N // 2)]
        cb = a * rng.uniform(0.75, 1.85, (N, 1)).astype('f') - W.ravel() @ h
        amp = np.median(h.diagonal()) * rng.uniform(0.1, 0.72)
        nxt = gsolve(b, h, cb, ids, rng, amp, amp * 0.049, rng.integers(34, 67))
        merged = np.vstack([current, population[:4], nxt])
        population = select(merged, t)
        if not np.array_equal(population[0], current):
            current = population[0]
    return current


def pair(b, ids, h, g, N, k=32):
    """Suggest two simultaneous substitutions, including the interaction term."""
    d = len(ids)
    q = h.reshape(d, 10, d, 10)
    sl = np.arange(d)
    diff = b[None] - b[ids, None]
    diag = q[sl, :, sl, :]
    singles = (diff * (g.reshape(d, 1, 10) + 0.5 * diff @ diag)).sum(2)
    singles[sl, ids] = 100000.0
    small = np.argpartition(singles, k, axis=1)[:, :k]
    short = np.take_along_axis(singles, small, axis=1)
    delta = b[small] - b[ids, None]
    u, v = np.triu_indices(d, 1)
    pr = delta[u] @ q[u, :, v, :] @ delta[v].transpose(0, 2, 1)
    pr += short[u, :, None] + short[v, None, :]
    t = pr.reshape(len(u), -1)
    near = t.argmin(1)
    gains = t[np.arange(len(u)), near]
    top = np.argsort(gains)[:N]
    r = np.arange(N)
    pop = np.tile(ids, (N + 14, 1))
    pop[r, u[top]] = small[u[top], near[top] // k]
    pop[r, v[top]] = small[v[top], near[top] % k]
    rid, cid = divmod(singles.ravel().argsort()[:14], len(b))
    pop[N + np.arange(14), rid] = cid
    return pop


def codebook():
    """Build the 93 possible vectors of class weights without fitting any symbols."""
    # Signed 64-bit powers with wraparound match NumPy's inference arithmetic.
    powers = np.arange(66, 76, dtype=np.int64) ** 19
    table = (powers[None, :] % alphabet[:, None]).astype("f")
    # Centering each vector shifts every class equally. The negative scale
    # lets the maximization routines below train an argmin classifier.
    table -= table.mean(axis=1, keepdims=True)
    table *= -0.5 / table.std(dtype="d")
    return table


def initial_symbols(x, y, table):
    """Approximate the unconstrained model and keep the best discrete fit."""
    teacher = train(x, y, reg=0.00038, steps=180)
    _, hessian = curvature(x, y, teacher, 1.55, 0, 0, 0.000002)
    projected, _ = attenuation(hessian, 0.82, 0.70)
    codes = stream(table, projected, teacher, np.random.default_rng(7667), N=44, steps=87)
    loss = game(x[:4900], y[:4900], table, codes, 0.165, 0.24, 0.08, 0.10)
    top = codes[loss.argsort()[:6]]
    loss = game(x, y, table, top, 0.125, 0.213, 0.11, 0.08)
    return top[loss.argmin()]


def triple_bank(table):
    """Enumerate the effective weights for three dependent Fourier coefficients."""
    # In this frequency bin x[4] = x[5] = -x[3] / 2 up to roundoff.
    # Swapping the last two symbols leaves the score unchanged.
    i, j = np.triu_indices(len(table))
    codes = np.stack([np.repeat(np.arange(len(table)), len(i)),
                      np.tile(i, len(table)), np.tile(j, len(table))], axis=1)
    vectors = table[codes[:, 0]] - 0.5 * (table[codes[:, 1]] + table[codes[:, 2]])
    return codes, vectors


def condense(H, G, ids, table):
    """Eliminate the three dependent symbols from the local quadratic model."""
    fixed = np.r_[30:40]
    keep = np.r_[:30, 60:540]
    D = H[30:40, 30:40].copy()
    # A common shift across classes is invisible, so regularize that direction.
    D += np.full_like(D, D.trace() / 100) + np.eye(10, dtype="f") * 1e-6
    inverse = np.linalg.inv(D)
    columns = H[:, keep]
    scatter = inverse @ columns[fixed]
    reduced_h = columns[keep] - H[keep, 30:40] @ scatter
    g = G.ravel()
    reduced_g = g[keep] - g[fixed] @ scatter
    current = table[ids[3]] - 0.5 * (table[ids[4]] + table[ids[5]])
    return reduced_h, reduced_g, D, current - g[fixed] @ inverse, scatter


def restore(short, table, bank, D, offset, scatter, weights):
    """Recover four nearby legal triples for each 51-symbol candidate."""
    codes, vectors = bank
    changes = (table[short] - weights).reshape(len(short), -1)
    goal = offset - changes @ scatter.T
    gram = vectors @ D
    price = np.sum(gram * vectors, axis=1)
    restored = []
    for start in range(0, len(goal), 16):
        group = goal[start:start + 16]
        partial = short[start:start + 16]
        cost = price - 2 * group @ gram.T
        for _ in range(4):
            index = cost.argmin(1)
            cost[np.arange(len(group)), index] = 1e6
            restored.append(np.hstack((partial[:, :3], codes[index], partial[:, 3:])))
    return np.vstack(restored)


def joint_candidates(x, y, table, ids):
    """Search coordinated changes, then restore the omitted dependent symbols."""
    bank = triple_bank(table)
    keep = np.r_[:3, 6:54]
    reduced = ids[keep]
    weights = table[reduced]
    # These groups are feature positions, indexed before removing positions 3–5.
    groups = [(19, 20, 39), (19, 20, 40), (19, 20, 41), (21, 22, 23),
              (39, 40, 41), (18, 19, 20), (0, 1, 2), (21, 37, 38),
              (19, 39, 40), (20, 39, 41), (21, 27, 43)]
    sets = []
    for temp, penalty, margin in [(0.32, 0.15, 0.12), (0.14, 0.41, 0.05),
                                  (0.49, 0.06, 0.2)]:
        G, H = curvature(x, y, table[ids], temp, penalty, margin, 1e-6)
        h, g, D, offset, scatter = condense(H, G, ids, table)
        size = len(reduced)
        q = h.reshape(size, 10, size, 10)
        diff = table[None] - weights[:, None]
        rows = np.arange(size)
        diag = q[rows, :, rows, :]
        cost = (diff * (0.5 * diff @ diag + g.reshape(size, 1, -1))).sum(2)
        cost[rows, reduced] = 1e5
        row, col = divmod(cost.ravel().argsort()[:135], len(table))
        singles = np.tile(reduced, (len(row), 1))
        singles[np.arange(len(row)), row] = col
        trial = [reduced[None], singles, pair(table, reduced, h, g, N=112)]
        for group in groups:
            i, j, k = np.searchsorted(keep, group)
            u = diff[i] @ q[i, :, j, :] @ diff[j].T
            v = diff[i] @ q[i, :, k, :] @ diff[k].T
            w = diff[j] @ q[j, :, k, :] @ diff[k].T
            cube = ((u + cost[i, :, None])[:, :, None]
                    + (v + cost[k, None, :])[:, None, :]
                    + (w + cost[j, :, None])[None, :, :])
            near = np.argpartition(cube.ravel(), 13)[:13]
            examples = np.tile(reduced, (len(near), 1))
            examples[:, [i, j, k]] = np.stack(np.unravel_index(near, cube.shape), axis=1)
            trial.append(examples)
        short = np.unique(np.vstack(trial), axis=0)
        sets.append(restore(short, table, bank, D, offset, scatter, weights))
    population = np.unique(np.vstack(sets), axis=0)
    return population[(population != ids).any(1)]


def final_candidates(x, y, table, ids):
    """Try single and paired substitutions under a sharper margin objective."""
    active = np.array([1, 2, 3, 4, 5, 6, 9, 10, 11, 19, 20, 21, 22, 23, 24, 25,
                       27, 28, 29, 33, 34, 35, 37, 38, 39, 40, 41, 42, 43, 44,
                       45, 46, 47, 49, 50, 51, 52, 53])
    G, H = curvature(x, y, table[ids], 0.12, 0.12, 0.06, 0.000002)
    pairs = pair(table, ids, H, G, N=140)
    single = np.tile(ids, (len(active) * len(table), 1))
    single[np.arange(len(single)), np.repeat(active, len(table))] = np.tile(
        np.arange(len(table)), len(active))
    single = single[(single != ids).any(1)]
    dw = (table[single] - table[ids]).reshape(len(single), -1)
    score = ((dw @ H * 0.5 + G.ravel()) * dw).sum(1)
    return np.unique(np.vstack([pairs, single[score.argsort()[:90]]]), axis=0)


def training_scores(x, y, table, candidates, batch_size):
    """Compute error rate, softplus margin loss and smoothed error rate."""
    batches = []
    rows = np.arange(len(y))
    for start in range(0, len(candidates), batch_size):
        ids = candidates[start:start + batch_size]
        scores = x @ table[ids]
        gold = scores[:, rows, y].copy()
        scores[:, rows, y] = -100
        gap = scores.max(2) - gold
        batches.append(np.stack([(gap >= 0).mean(1),
                                 np.logaddexp(0, gap / 0.28).mean(1),
                                 (1 / (1 + np.exp(-gap / 0.19))).mean(1)], axis=1))
    return np.vstack(batches)


def select(x, y, table, candidates, metric):
    """Shortlist the top 100 by each metric, then rescore all training rows."""
    costs = training_scores(x[:6100], y[:6100], table, candidates, 32)
    top = candidates[np.unique(costs.argsort(0)[:100].ravel())]
    full = training_scores(x, y, table, top, 8)
    return top[full[:, metric].argmin()]


def fit(x, y):
    table = codebook()
    ids = initial_symbols(x, y, table)
    print("Initial training hits", int(((x @ table[ids]).argmax(1) == y).sum()), flush=True)
    ids = refine(x, y, table, ids[None], np.random.default_rng(78632))
    print("Local training hits", int(((x @ table[ids]).argmax(1) == y).sum()), flush=True)

    # Use the column-major table layout of the joint search to preserve
    # floating-point reduction order during the discrete ranking.
    table = np.asfortranarray(table)
    candidates = joint_candidates(x, y, table, ids)
    ids = select(x, y, table, candidates, metric=1)  # softplus margin loss
    print("Joint training hits", int(((x @ table[ids]).argmax(1) == y).sum()), flush=True)
    candidates = final_candidates(x, y, table, ids)
    ids = select(x, y, table, candidates, metric=0)  # hard error rate
    print("Final training hits", int(((x @ table[ids]).argmax(1) == y).sum()), flush=True)
    return bytes(alphabet[ids].astype("B"))


if __name__ == "__main__":
    images = np.fromfile(DATA + "/train-images-idx3-ubyte", "B", offset=16)
    labels = np.fromfile(DATA + "/train-labels-idx1-ubyte", "B", offset=8)
    if len(images) != 60000 * 28 * 28 or len(labels) != 60000:
        raise ValueError("Expected the original 60,000 MNIST training examples")
    images = images.reshape(60000, 28, 28)
    encoded = fit(features(images[:n]), labels[:n])
    source = (b"from numpy import*;g=gradient;p=argmin(c_[66:76]**19%[*b'"
              + encoded + b"']@fft.irfftn(X*g(~X*g(X))).T[:3,:3].flat)")
    assert len(source) == 153 and all(32 <= c <= 126 for c in source)
    with open("retrained_residue.py", "wb") as out:
        out.write(source)

    # Check the actual emitted program with a fresh namespace for every image.
    program = compile(source, "retrained_residue.py", "exec")
    correct = 0
    for image, target in zip(images[n:], labels[n:]):
        scope = {"X": image}
        exec(program, scope)
        correct += int(scope["p"] == target)
    print("Validation hits", correct, "of", len(labels) - n)
    print(source.decode("ascii"))
