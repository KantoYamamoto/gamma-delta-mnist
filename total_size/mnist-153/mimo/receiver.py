"""Learn a 153-byte MNIST classifier using interference cancellation.

Only the two MNIST training files are read. All symbol choices and method
rankings use the first 50,000 labels. The final 10,000 are for reporting.
"""
import numpy as np
import train_consensus as t


def problem():
    x = t.basis(t.images)
    x[:, 0] += 756 * 475
    x = t.std(x)
    teacher, curvature = t.learner(x)
    return x, teacher, curvature


def encode(ids, offset=475):
    source = (b"from numpy import*;g=gradient;p=argmin(47**c_[6:16]%[*b'"
              + bytes(t.chars[ids].astype('B')) + b"']@fft.irfftn(X*g(g(X))+"
              + str(offset).encode('ascii') + b").T[:3,:3].flat)")
    assert len(source) <= 153 and all(32 <= c <= 126 for c in source)
    return source


def check(source, expected):
    code = compile(source, "trial.py", "exec")
    predicted = []
    for im in t.images[t.n:]:
        env = {'X': im.copy()}
        exec(code, env)
        assert isinstance(env['p'], (int, np.integer)) and 0 <= env['p'] < 10
        predicted.append(env['p'])
    # Check predicted digits, including all disagreements, not just the hit count.
    np.testing.assert_array_equal(predicted, expected)
    return int((predicted == t.Y[t.n:]).sum())


def score(x, b, pool):
    return t.game(x[:t.n], t.Y[:t.n], b, pool, .117, .184, .081, .098)


def select(x, b, pool):
    return pool[score(x, b, pool).argmin()]


def detect(w, H, b, ridge, scale, order, width, rng, jitter=0.):
    """Use the digit classifier's local loss as an interference model.

    A character simultaneously modifies ten class scores. Keep a conditional
    estimate of the undecided weights for each live string. All strings use
    the same order so that they share one set of response matrices.
    """
    H = H.astype('d') / np.median(np.diag(H))
    cov = np.linalg.inv(H + np.eye(540) * ridge)
    target = w.astype('d').ravel() * (scale / w.std())
    means = (target - ridge * (cov @ target))[None, :]
    live = np.arange(54)
    strings = np.zeros((1, 54), int)
    value = np.zeros(1)
    alphabet = b.astype('d')
    while len(live):
        d = len(live)
        row = np.arange(d)
        blocks = cov.reshape(d, 10, d, 10)[row, :, row, :]
        precision = np.linalg.inv(blocks)
        alternatives = (alphabet @ (precision - ridge * np.eye(10)) * alphabet).sum(2) * .5
        avg = means[0].reshape(d, 10)
        if order == 'fixed':
            j = 0
        else:
            # Choose the best-separated symbol on the current best path.
            cost = alternatives - np.einsum('ij,ijk->ik', avg, precision) @ alphabet.T
            best = np.partition(cost, 1, axis=1)[:, :2]
            gap = best[:, 1] - best[:, 0]
            if jitter:
                gap *= np.exp(rng.normal(0, jitter, d))
            j = gap.argmax()
        sl = slice(10*j, 10*j+10)
        mu = means[:, sl]
        linear = mu @ precision[j]
        cost = (value + .5 * (linear * mu).sum(1))[:, None]
        cost = cost + alternatives[j] - linear @ alphabet.T
        # Preserve several plausible symbol sequences for uncertain decisions.
        top = np.argsort(cost.ravel())[:width]
        branch, sym = np.divmod(top, len(b))
        value = cost.ravel()[top]
        strings = strings[branch]
        strings[:, live[j]] = sym
        response = precision[j] @ cov[sl]
        means = means[branch] + (alphabet[sym] - mu[branch]) @ response
        cov -= cov[:, sl] @ response
        # Swap in the last undecided position, retaining a compact array.
        if order == 'fixed':
            means = means[:, 10:]
            cov = cov[10:, 10:].copy()
            live = live[1:]
        else:
            if j != d-1:
                means[:, sl] = means[:, -10:]
                cov[sl, :] = cov[-10:, :]
                cov[:, sl] = cov[:, -10:]
                live[j] = live[-1]
            means = means[:, :-10]
            cov = cov[:-10, :-10].copy()
            live = live[:-1]
    return strings


def receive(w, H, b, mode, rng):
    """Draw matched scales and regularizers for each interference treatment."""
    draws = [(s, r) for s in (.40, .47, .54) for r in (.15, .55, 1.6, 4.)]
    scales = np.array([s * rng.uniform(.93, 1.07) for s, _ in draws])
    if mode == "nearest":
        return np.stack([((w[:, None] * (s/w.std()) - b)**2).sum(2).argmin(1) for s in scales])
    order = 'fixed' if mode == "fixed" else "ordered"
    return np.vstack([detect(w, H, b, r, s, order,
                             24 if mode == "feedback" else 1, rng,
                             .40 if order == "ordered" else 0)
                      for s, (_, r) in zip(scales, draws)])


def bench(problem, tag, seed, refine=True):
    x, w, H = problem
    b = t.table()
    rng = np.random.default_rng(seed)
    if tag == 'reference':
        pool = t.seed(x, b, w, H, seed)[0]
    else:
        pool = receive(w, H, b, tag, rng)
    selection = select(x, b, pool)
    print(tag, seed, 'before', len(pool), t.counts(x, b[selection]), flush=True)
    if not refine:
        return selection
    rng = np.random.default_rng(52000 + seed)
    middle = t.homeostasis(x, b, selection[None], rng, steps=17, N=42)
    final = t.make(x, b, middle[None], rng, 51, 34)
    print(tag, seed, 'refined', t.counts(x, b[middle]), t.counts(x, b[final]), flush=True)
    return final


def main():
    tasks = problem()
    print('Float teacher', t.counts(tasks[0], tasks[1]), flush=True)
    for tag in ["feedback", "ordered", "fixed", "nearest", "reference"]:
        results = [bench(tasks, tag, s) for s in (23, 67, 109)]
        x = tasks[0]
        b = t.table()
        ids = select(x, b, np.stack(results))
        source = encode(ids)
        hits = check(source, (x[t.n:] @ b[ids]).argmax(1))
        print('SELECTED', tag, len(source), t.counts(x,b[ids]), hits, flush=True)
        with open('mimo/trial_' + tag + '.py', 'wb') as f:
            f.write(source)


if __name__ == "__main__":
    main()
