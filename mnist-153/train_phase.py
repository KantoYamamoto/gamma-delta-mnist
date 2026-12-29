"""Rebuild the experimental phase-sensitive classifier on the first 50,000 MNIST training images.

This reference trajectory uses CPython 3.11.18, NumPy 2.4.6, Apple Silicon,
and single-threaded Accelerate. Rounding can affect the symbol search.
"""
import numpy as np

DATA = "data"
n = 50000
images = np.fromfile(DATA + "/train-images-idx3-ubyte", "B", offset=16).reshape(60000, 28, 28)
Y = np.fromfile(DATA + "/train-labels-idx1-ubyte", "B", offset=8)
alphabet = np.array([i for i in range(32, 127) if i not in (39, 92)])


def basis(images):
    """Factor the 54 measurements into real curvature and quadrature terms.

    Explicit Fourier weights let us change the phase coefficient repeatedly
    during fitting without recomputing every transform.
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
    shift = []
    for j in range(0, len(images), 192):
        x = images[j:j+192].astype('f')
        a, b = np.gradient(x, axis=(1, 2))
        d = b-a
        ay, ax = np.gradient(a, axis=(1, 2))
        by, bx = np.gradient(b, axis=(1, 2))
        zero = x*0
        base.append(measure([x*d, x*d, x*ay, x*by, x*ax, x*bx]))
        shift.append(measure([zero, zero, x*a, x*a, x*b, x*b]))
    return np.concatenate(base), np.concatenate(shift)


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


def vamp(H, book, target, rng, steps=126, level=1, temp=0.33, gain=1.0, noise=0.1):
    """Alternate a linear estimate and a soft choice among printable symbols."""
    n, d, k = target.shape
    b = book
    norm = (b * b).sum(1)
    sizes = rng.uniform(0.86, 1.18, (n, 1, 1)).astype('f')
    probe = rng.normal(0, 0.21, (n, d * k)).astype('f')
    z = target.reshape(n, -1)
    eye = np.eye(d * k, dtype='f')
    states = []
    cuts = np.geomspace(3.0, 0.17, 6)
    for t in range(steps):
        if t % (steps // 6) == 0 and t // (steps // 6) < 6:
            precision = level * cuts[t // (steps // 6)] * np.median(H.diagonal())
            R = np.linalg.inv(eye + H / precision)
            alpha = (np.trace(R) / len(R) - 0.1) / 0.9
            amp = (eye - R) / (1 - alpha)
        frac = t / steps
        message = (probe + (z - probe) @ amp).reshape(n, d, k)
        T = temp * sizes * (1 - frac * 0.94) ** 1.35
        logits = message @ b.T - 0.5 * norm
        scores = np.exp((logits - logits.max(2, keepdims=True)) / T)
        scores /= scores.sum(2, keepdims=True)
        symbol = scores @ b
        var = (scores @ norm - (symbol * symbol).sum(2)).mean(1)[:, None, None]
        beta = np.clip(var * gain / (T * 9), 0, 0.72)
        feedback = (symbol - beta * message) / (1 - beta)
        weight = 0.24 + frac * 0.19
        probe += weight * (feedback.reshape(n, -1) - probe)
        probe += rng.standard_normal(probe.shape, dtype='f') * (noise * (1 - frac) ** 2)
        if t > steps * 0.6 and t % 10 == 0:
            states.append(scores.argmax(2))
    states.append(scores.argmax(2))
    candidates = np.stack(states)
    diff = (b[candidates] - target).reshape(-1, d * k)
    E = (diff @ H * diff).sum(1).reshape(-1, n)
    return (candidates[E.argmin(0), np.arange(n)], E.min(0))


def continue_fit(x, y, ids, table):
    """Replay the selected branch of the training-only continuation search.

    Each entry records a round, a continuous coefficient, a target divisor,
    a checkpoint of the NumPy PCG64 stream seeded with 13, and the chosen
    intermediate stage. Reusing the stream positions skips the unrelated
    branches explored between rounds. The initial model and every symbol
    assignment are reconstructed from the training pixels.
    """
    schedule = [
        (0, 0.35224982992757947, 9, 64092179715499466100075159758695459063, 1, 3714277353, 2),
        (3, 0.09534092512789338, 9, 240844578484195046536661004661958091659, 1, 1434091702, 1),
        (4, 0.16460221283072615, 4, 159528207298192478206745753707145453751, 0, 1715843306, 1),
        (23, 0.2103446453261367, 3, 154379564145515880436606035899388441137, 1, 1515823264, 1),
    ]
    rng = np.random.default_rng(13)
    for step, alpha, d, state, pending, bits, stage in schedule:
        checkpoint = rng.bit_generator.state
        checkpoint["state"]["state"] = state
        checkpoint["has_uint32"] = pending
        checkpoint["uinteger"] = bits
        rng.bit_generator.state = checkpoint
        relaxed = std(x + y * alpha)
        target = std(x + y / d)
        moving = homeostasis(relaxed, table, ids[None], rng, 6, N=36)
        moved = homeostasis(target, table, np.vstack([ids, moving]), rng, 13, N=40)
        if stage == 2:
            ids = make(target, table, moved[None], rng, 36, 29, False)
        else:
            ids = (moving, moved)[stage]
        print("Round", step, "divisor", d, "counts", counts(target, table[ids]), flush=True)
    rng = np.random.default_rng(84)
    target = std(x + y / 4)
    ids = homeostasis(target, table, ids[None], rng, 12, N=44)
    ids = make(target, table, ids[None], rng, 38, 29)
    print("Final training and validation counts", counts(target, table[ids]), flush=True)
    return 4, ids


def initialize(x, b):
    """Build a Gaussian estimate, then alternate linear and symbol constraints."""
    w = train(x[:n], Y[:n], .00038, 180)
    _, h = curvature(x[:n], Y[:n], w, 1.55, 0, 0, .000002)
    rng = np.random.default_rng(72390)
    h, _ = attenuation(h, 1., .72)
    starts = []
    for rep in range(6):
        count = 56
        factor = rng.uniform(.33, .58, (count, 1, 1)).astype('f') / w.std()
        pop, _ = vamp(h, b, w*factor, rng, steps=132,
                      level=rng.uniform(.5, 3.5), gain=rng.uniform(.28, .86),
                      noise=rng.uniform(.02, .13))
        amp = np.median(h.diagonal()) * rng.uniform(.15, .43)
        pop = gsolve(b, h, -factor[:, 0] * (w.ravel() @ h), pop, rng, amp, amp*.045, 28)
        loss = game(x[:5200], Y[:5200], b, pop, .115, .21, .1, .09)
        starts.append(pop[loss.argsort()[:6]])
    seeds = np.vstack(starts)
    ids = homeostasis(x, b, seeds, rng, steps=28, N=52)
    return make(x, b, ids[None], rng, 48, 92, False)


if __name__ == "__main__":
    real, quadrature = basis(images)
    x = std((real + .2j * quadrature).real)
    table = (np.arange(3, 13)[None, :] ** 4 % alphabet[:, None]).astype("d")
    table -= table.mean(1, keepdims=True)
    table *= .5 / table.std()
    table = table.astype("f")
    initial = initialize(x, table)
    print("Starting counts", counts(x, table[initial]), flush=True)
    phase, ids = continue_fit(real.real.copy(), -quadrature.imag, initial, table)
    letters = bytes(alphabet[ids].astype("B"))
    program = (b"from numpy import*;g=gradient;p=argmax(c_[3:13]**4%[*b'"
               + letters + b"']@fft.irfftn(X*g(g(X)-X/" + str(phase).encode()
               + b"j)).T[:3,:3].flat)")
    assert len(program) <= 153 and all(32 <= c <= 126 for c in program)
    print(program.decode(), flush=True)
    with open("retrained_phase.py", "wb") as stream:
        stream.write(program)
