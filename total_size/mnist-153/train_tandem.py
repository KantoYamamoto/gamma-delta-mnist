"""Rebuild the two-triplet classifier on the first 50,000 MNIST training images.

This reference trajectory uses CPython 3.11.18, NumPy 2.4.6, Apple Silicon,
and single-threaded Accelerate. Rounding can affect the symbol search.
"""
import numpy as np

DATA = "data"
n = 50000
images = np.fromfile(DATA + "/train-images-idx3-ubyte", "B", offset=16).reshape(60000, 28, 28)
Y = np.fromfile(DATA + "/train-labels-idx1-ubyte", "B", offset=8)
chars = np.array([i for i in range(32, 127) if i not in (39, 92)])


def basis(images):
    """Factor the 54 measurements into real curvature terms.

    Explicit Fourier weights compute only the six 3-by-3 blocks
    needed from the full inverse transform.
    """
    row, col = np.indices((28, 28))
    u = np.arange(3)[:, None, None, None]
    v = np.arange(3)[None, :, None, None]
    spectral = np.exp(2j * np.pi * (v * row / 28 + u * col / 54))
    spectral[:, :, :, [0, -1]] *= .5
    channels = np.fft.ifftn(np.eye(6).reshape(6, 3, 2), axes=(1, 2)).reshape(6, 6)
    probes = np.stack([spectral.real, spectral.imag]).reshape(18, 784).astype('f').T.copy()

    def measure(fields):
        sig = np.stack([w.reshape(len(w), 784) @ probes for w in fields], axis=-1)
        f = (sig[:, :9] + 1j * sig[:, 9:]) @ channels.astype('F')
        return f.reshape(len(f), 9, 3, 2).swapaxes(2, 3).reshape(len(f), 54)

    base = []
    for j in range(0, len(images), 192):
        x = images[j:j+192].astype('f')
        a, b = np.gradient(x, axis=(1, 2))
        d = b-a
        ay, ax = np.gradient(a, axis=(1, 2))
        by, bx = np.gradient(b, axis=(1, 2))
        base.append(measure([x*d, x*d, x*ay, x*by, x*ax, x*bx]))
    return np.concatenate(base).real.copy()


def counts(x, w):
    good = (x @ w).argmax(1) == Y
    return int(good[:n].sum()), int(good[n:].sum())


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


def game(data, y, b, w, margin=0.1, T=0.19, part=0.1, discrete=0.15):
    """Smooth error count with a penalty for low confidence."""
    z = data @ b[w]
    row = np.arange(len(y))
    gold = z[:, row, y].copy()
    z[:, row, y] = -100
    gap = z.max(2) - gold
    soft = 1 / (1 + np.exp(np.clip(-(gap + margin) / T, -40, 40)))
    return ((gap >= 0) * discrete + soft + part * np.maximum(0, gap + 0.25)).mean(1)


def homeostasis(x, b, codes, rng, steps=25, verbose=False, N=40):
    """Recompute the local fit using the most promising training assignments."""
    xtrain = x[:n]
    targets = Y[:n]

    def loss(ids, sel, T=0.19, M=0.08):
        return game(xtrain[sel], targets[sel], b, ids, M, T, 0.045, 0.16)

    def select(candidates, t):
        pool = np.unique(candidates, axis=0)
        idx = rng.integers(n, size=3300)
        val = loss(pool, idx, T=0.24 - 0.09 * t, M=0.19 - 0.08 * t)
        subset = pool[val.argsort()[:7]]
        fine = loss(subset, slice(None), T=0.16 - 0.045 * t, M=0.1 - 0.05 * t)
        return (subset[fine.argsort()], fine.min())
    population, record = select(codes, 0)
    current = population[0]
    for i in range(steps):
        t = i / steps
        pts = rng.integers(n, size=9700)
        ud = rng.random()
        W = b[current]
        temp = rng.uniform(0.32, 0.65) - t * 0.117
        g, H = curvature(x[pts], Y[pts], W, temp, rng.uniform(0.05, 0.24), rng.uniform(0.04, 0.19), 2e-06)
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
        population, val = select(merged, t)
        if not np.array_equal(population[0], current):
            current = population[0]
    return current


def pair(b, ids, h, g, rng, N=40, k=12):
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


def make(x, b, seeds, rng, N=64, steps=75, show=False):
    """Balance exploration and local changes with a population of discrete models."""
    current = seeds[0].copy()
    best = current.copy()
    a = x[:n]
    y = Y[:n]

    def evaluate(choices, idx, temperature=0.125, margin=0.061, slope=0.17):
        return game(a[idx], y[idx], b, choices, margin, temperature, 0.055, slope)
    bestval = evaluate(best[None], slice(None))[0]
    memory = np.tile(seeds, (N // len(seeds) + 1, 1))[:N].copy()
    for j in range(steps):
        rank = j % 32 / 32
        if rank == 0:
            current = best.copy()
        pts = rng.integers(n, size=rng.integers(8500, 18500))
        w = b[current]
        temp = rng.uniform(0.28, 0.58) - 0.06 * rank
        p = rng.uniform(0.055, 0.29) + rank * 0.07
        G, H = curvature(a[pts], y[pts], w, temp, p, rng.uniform(0.04, 0.2), 7e-06)
        H *= rng.uniform(0.63, 1.26)
        h, g = smooth(H, G, np.exp(rng.uniform(-0.9, 2.6) + 1.4 * rank))
        damp = 10 ** rng.uniform(-2.1, -0.3)
        h += damp * H
        g += damp * G.ravel()
        goal = g * rng.uniform(0.72, 1.96, (N, 1)).astype('f') - w.ravel() @ h
        seed = memory.copy()
        seed[:N // 3] = current
        seed[N // 3:2 * N // 3] = best
        if rng.random() < 0.3:
            seed = pair(b, current, h, g, rng, N=N - 14, k=rng.integers(8, 21))
        peak = np.exp(rng.uniform(-2.2, -0.26) - 0.31 * rank)
        amp = peak * np.median(h.diagonal())
        trial = gsolve(b, h, goal, seed, rng, amp, amp * 0.055, rng.integers(25, 68))
        memory = trial.copy()
        beam = np.unique(np.vstack([trial, seed, current, best]), axis=0)
        if len(beam) < 2:
            continue
        pts = rng.integers(n, size=4700)
        approx = evaluate(beam, pts, 0.19, 0.14, 0.05)
        short = beam[approx.argsort()[:9]]
        scores = evaluate(short, slice(None))
        loc = scores.argmin()
        if scores[loc] < bestval - 1e-07:
            bestval = scores[loc]
            best = short[loc].copy()
        current = best.copy()
        if rank < 0.75 and rng.random() < 0.65:
            toss = rng.uniform(0.0003, 0.0038)
            current = short[(scores + rng.normal(0, toss, len(scores))).argmin()]
    return best



def std(x):
    z = x.reshape(len(x), -1)
    return np.asarray(z / np.maximum(1e-10, np.linalg.norm(z, axis=1, keepdims=True)) * 8, 'f', order='C')


def learner(x):
    W = train(x[:n], Y[:n], 0.00038, 180)
    g, H = curvature(x[:n], Y[:n], W, 1.55, 0, 0, 2e-06)
    return (W, H)


def projection(h, g, relax):
    """Allow the other 17 groups to compensate for changes in one triplet."""
    w = np.median(np.diag(h)) * relax
    P = np.linalg.inv(np.eye(len(h), dtype='f') + h / w)
    Q = P.reshape(18, 30, 18, 30)[np.arange(18), :, np.arange(18)]
    R = np.linalg.inv(Q)
    return (w * (R - np.eye(30, dtype='f')), np.einsum('bij,bj->bi', R, (P @ g.ravel()).reshape(18, 30)))


def components(b, ids, M, a):
    d = b[None] - b[ids, None]
    o = np.arange(len(ids))
    D = M.reshape(18, 3, 10, 3, 10)
    sigma = D[:, np.arange(3), :, np.arange(3)].transpose(1, 0, 2, 3).reshape(-1, 10, 10)
    costs = (d * (0.5 * d @ sigma + a.reshape(54, 1, 10))).sum(2).reshape(18, 3, -1)
    pair = []
    for k, l in ((0, 1), (1, 2), (0, 2)):
        pair.append(d[k::3] @ D[:, k, :, l, :] @ d[l::3].transpose(0, 2, 1))
    return (pair[0] + costs[:, 0, :, None], pair[1] + costs[:, 1, :, None], pair[2] + costs[:, 2, None, :])


def sets(b, ids, h, g, force=2.0, k=74):
    """Rank combinations of three characters by their quadratic costs."""
    ah, ag = projection(h, g, force)
    u, v, w = components(b, ids, ah, ag)
    picks = []
    for row in range(18):
        S = u[row, :, :, None] + v[row, None, :, :] + w[row, :, None, :]
        if row < 2:
            S[:, np.tril_indices(len(b), -1)[0], np.tril_indices(len(b), -1)[1]] = 1000000.0
        near = np.argpartition(S.ravel(), k)[:k]
        choices = np.stack(np.unravel_index(near, S.shape), axis=1)
        picks.append(np.vstack([ids[3 * row:3 * row + 3], choices]))
    return np.stack(picks)


def setup(w, H, damp=0.19, wt=0.41, temp=0.19):
    """Calculate the response of all other positions to one symbol choice."""
    w = w.reshape(-1) / w.std() * wt
    A = np.linalg.inv(np.eye(540) + H.astype('d') / (np.median(H.diagonal()) * damp))
    Q = A.reshape(54, 10, 54, 10)[np.arange(54), :, np.arange(54), :]
    B = np.linalg.inv(Q)
    K = B - np.eye(10)
    return [z.astype('f') for z in [w, A, Q, B, K]] + [temp]


def potential(b, par, rng, N=64, steps=65, rate=0.32, sigma=0.117):
    """Alternate a continuous fit with probabilities over 93 symbols."""
    w, A, Q, B, K, temp = par

    def product(a, M):
        return (a.transpose(1, 0, 2) @ M).transpose(1, 0, 2)
    q = (b @ K * b).sum(-1) * 0.5
    p = rng.standard_normal((N, 54, 10), dtype='f') * 0.24
    factor = rng.uniform(0.8, 1.18, (N, 1, 1)).astype('f')
    weight = w.reshape(54, 10) * factor
    unit = rng.uniform(0.85, 1.25, (N, 1, 1)).astype('f')
    for t in range(steps):
        frac = t / steps
        z = weight - p
        mu = weight - (z.reshape(-1, 540) @ A).reshape(p.shape)
        h = product(mu, B) - p
        T = temp * (1 - frac * 0.96) ** 1.26
        logits = (h @ b.T - q) / (T * unit)
        L = np.exp(logits - logits.max(2, keepdims=True))
        m = L @ b / L.sum(2, keepdims=True)
        p += rate * product(m - mu, B)
        p += rng.standard_normal(p.shape, dtype='f') * (sigma * (1 - frac) ** 1.45)
    return (logits.argmax(2), factor)


def seed(x, b, w, H):
    """Use three levels of regularization and compare on training data."""
    h, _ = attenuation(H, 1.0, 0.69)
    pars = [(setup(w, mat, scale, sigma, temp), sigma) for mat, scale, sigma, temp in [(H, 1.2, 0.451, 0.176), (H, 2.51, 0.428, 0.171), (h, 2.64, 0.47, 0.206)]]
    rng = np.random.default_rng(915455)
    stack = []
    for pa, k in pars:
        ids, f = potential(b, pa, rng, 29, 47)
        amp = np.median(h.diagonal()) * 0.18
        pop = gsolve(b, h, -(f[:, 0] * k / w.std()) * (w.ravel() @ h), ids, rng, amp, amp * 0.052, 22)
        stack.append(pop)
    seeds0 = np.vstack(stack)
    prices = game(x[:6500], Y[:6500], b, seeds0, 0.15, 0.216, 0.097, 0.081)
    choices = seeds0[prices.argsort()[:5]]
    cost = game(x[:n], Y[:n], b, choices, 0.117, 0.184, 0.081, 0.098)
    return (choices[cost.argsort()], rng)



def order(H, rng):
    """Cluster symbols using couplings in the local loss, keeping the first six together."""
    if rng.random() < 0.21:
        return np.arange(54)
    a = H.reshape(54, 10, 54, 10)
    if rng.random() < 0.6:
        sims = np.sqrt((a * a).sum((1, 3)))
    else:
        sims = np.abs(np.trace(a, axis1=1, axis2=3))
    d = sims.diagonal().copy()
    sims /= np.sqrt(np.outer(d, d))
    sims += rng.normal(0, rng.uniform(0.021, 0.22), sims.shape)
    pins = list(range(6))
    available = np.arange(54) >= 6
    for j in range(16):
        k = rng.choice(np.where(available)[0])
        available[k] = False
        l = np.where(available, sims[k], -1000000000.0).argmax()
        available[l] = False
        m = np.where(available, sims[k] + sims[l], -1000000000.0).argmax()
        available[m] = False
        pins.extend([k, l, m])
    return np.asarray(pins)


def curve(x, p, y, b, ids, rng):
    """Allow the offset to respond to every character change by eliminating one variable."""
    w = b[ids]
    temp = rng.uniform(0.19, 0.53)
    G, H = curvature(np.column_stack([x, p]), y, np.vstack([w, np.zeros(10, 'f')]), temp, rng.uniform(0.075, 0.413), rng.uniform(0.04, 0.148), 2e-06)
    g = G.ravel()
    v = H[:-10, -10:] @ w[0]
    bias = g[-10:] @ w[0]
    D = w[0] @ H[-10:, -10:] @ w[0]
    inv = 1.0 / (D + rng.uniform(0.001, 0.17) * D)
    return (H[:-10, :-10] - np.outer(v, v) * inv, g[:-10] - v * (bias * inv), -v * inv, -bias * inv)


def calibrate(f, y, C, lo=0, hi=999):
    """Count overlapping intervals of offsets where each correct digit wins."""
    d = C - C[y, None]
    i = np.arange(len(y))
    rhs = f[i, y, None] - f
    stable = ((d != 0) | (rhs > 0) | (rhs == 0) & (np.arange(10) >= y[:, None])).all(1)
    ratio = np.divide(rhs, d, where=d != 0, out=np.zeros_like(rhs))
    left = np.floor(np.max(np.where(d < 0, ratio, -100000.0), 1)).clip(lo - 1, hi).astype(int) + 1 - lo
    right = np.ceil(np.min(np.where(d > 0, ratio, 100000.0), 1)).clip(lo, hi + 1).astype(int) - lo
    ok = stable & (left < right)
    span = np.cumsum(np.bincount(left[ok], minlength=hi - lo + 2) - np.bincount(right[ok], minlength=hi - lo + 2))
    k = span[:-1].argmax()
    return (span[k], lo + k)


def couples(b, ids, H, g, rng):
    """Test pairs of short-listed triplets in all 153 pairs of groups."""
    P = order(H, rng) if rng.random() < 0.5 else np.arange(54)
    idx = (P[:, None] * 10 + np.arange(10)).ravel()
    h = H[idx][:, idx]
    grad = g.ravel()[idx]
    lab = ids[P]
    primary = sets(b, lab, h, grad, rng.uniform(0.4, 3.1), 130)
    secondary = sets(b, lab, h, grad, 100.0, 81)
    table = np.concatenate((primary, secondary), axis=1)
    D = b[table].reshape(18, -1, 30) - b[lab].reshape(18, 1, 30)
    groups = h.reshape(18, 30, 18, 30)
    ii = np.arange(18)
    cost = ((0.5 * D @ groups[ii, :, ii, :] + grad.reshape(18, 1, 30)) * D).sum(2)
    i, j = np.triu_indices(18, 1)
    matrix = D[i] @ groups[i, :, j, :] @ D[j].transpose(0, 2, 1)
    matrix += cost[i, :, None]
    matrix += cost[j, None, :]
    v = matrix.argmin(2)
    z = np.take_along_axis(matrix, v[:, :, None], 2)[:, :, 0]
    near = np.argpartition(z.ravel(), 2400)[:2400]
    first, k = np.unravel_index(near, z.shape)
    last = v[first, k]
    init = np.tile(lab.reshape(18, 3), (len(k), 1, 1))
    rows = np.arange(len(k))
    init[rows, i[first]] = table[i[first], k]
    init[rows, j[first]] = table[j[first], last]
    return np.unique(init.reshape(len(k), 54)[:, np.argsort(P)], axis=0)


def aim(a, u, b, initial, seed, steps):
    """Refine six symbols and a shared offset, then rescore the proposals on training images."""
    rng = np.random.default_rng(seed)

    def offset(code):
        return int(calibrate(a[:n] @ b[code] / 756, Y[:n], b[code[0]])[1])

    def cost(x, v):
        return game(x[:n], Y[:n], b, v[None], 0.052, 0.111, 0.045, 0.48)[0]
    best = initial.copy()
    center = offset(best)
    x = std(a + u * center)
    record = cost(x, best)
    print('begin', center, counts(x, b[best]), record, bytes(chars[best].astype("B")), flush=True)
    ids = best.copy()
    for it in range(steps):
        if it % 5 == 0:
            ids = best.copy()
        k = offset(ids)
        x = std(a + u * k)
        pts = rng.integers(n, size=22400)
        raw = a[pts] + u[pts] * k
        norm = 8 / np.linalg.norm(raw, axis=1)
        p = u[pts, 0] * norm * 93
        h, g, v, z = curve(x[pts], p, Y[pts], b, ids, rng)
        h *= rng.uniform(0.58, 1.1)
        if rng.random() < 0.55:
            M, V = smooth(h, g, 10 ** rng.uniform(-0.48, 1.3))
            alpha = rng.uniform(0.09, 0.4)
            h = M + h * alpha
            g = V + g * alpha
        pop = couples(b, ids, h, g, rng)
        dr = 93 * np.clip(z + (b[pop] - b[ids]).reshape(len(pop), -1) @ v, -1.7, 1.7)
        y = Y[:n]
        X = x[:n]
        score = X @ b[ids]
        score -= score[np.arange(n), y, None]
        score[np.arange(n), y] = -10000.0
        ix = np.abs(score.max(1)).argsort()[:3500]
        targets = y[ix]
        weights = X[ix]
        shifts = u[ix, 0] * 8 / np.linalg.norm(a[ix] + k * u[ix], axis=1)

        def rough(c, d):
            val = weights @ b[c]
            val += d[:, None, None] * shifts[None, :, None] * b[c[:, 0]][:, None, :]
            gold = val[:, np.arange(len(ix)), targets].copy()
            val[:, np.arange(len(ix)), targets] = -100000.0
            margin = val.max(2) - gold
            return ((margin >= 0) + 0.31 * np.clip(margin * 3, -1, 1)).mean(1)
        hit = np.concatenate([rough(t, d) for t, d in zip(np.array_split(pop, 1 + len(pop) // 48), np.array_split(dr, 1 + len(pop) // 48))])
        choices = pop[hit.argsort()[:7]]
        scores = []
        for seq in choices:
            candidate = offset(seq)
            adjusted = std(a + u * candidate)
            r = cost(adjusted, seq)
            scores.append(r)
            if r < record - 1e-07:
                best = seq.copy()
                record = r
                center = candidate
                print('up', it, center, counts(adjusted, b[best]), r, bytes(chars[best].astype("B")), flush=True)
        ids = best.copy()
        if rng.random() < 0.75:
            ids = choices[(np.array(scores) + rng.normal(0, 0.0019, len(scores))).argmin()]
    return (best, center)



def table():
    """The ten weights for a position are real-valued remainders."""
    b = (4e4 / np.arange(8, 18)) % chars[:, None]
    b -= b.mean(1, keepdims=True)
    b *= .5 / b.std()
    return b.astype("f")


if __name__ == "__main__":
    a = basis(images)
    u = np.zeros_like(a)
    # The inverse transform of a constant affects only the first feature.
    u[:, 0] = 28 * 27
    x = std(a + u * 625)
    b = table()
    start, rng = seed(x, b, *learner(x))
    print("Initial counts", counts(x, b[start[0]]), flush=True)
    ids = homeostasis(x, b, start[:1], rng, steps=17, N=42)
    print("Local fit", counts(x, b[ids]), flush=True)
    ids = make(x, b, ids[None], rng, 51, 43)
    print("Before triplets", counts(x, b[ids]), flush=True)
    ids, k = aim(a, u, b, ids, seed=778, steps=49)
    print("Final counts", counts(std(a + u*k), b[ids]), flush=True)
    program = (b"from numpy import*;g=gradient;p=argmax(4e4/c_[8:18]%[*b'"
               + bytes(chars[ids].astype("B")) + b"']@fft.irfftn(X*g(g(X))+"
               + str(k).encode() + b").T[:3,:3].flat)")
    assert len(program) < 154 and all(32 <= v <= 126 for v in program)
    print(program.decode(), flush=True)
    with open("retrained_tandem.py", "wb") as stream:
        stream.write(program)
