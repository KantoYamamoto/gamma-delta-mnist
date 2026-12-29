"""Train the 153-byte power classifier from the original MNIST training IDX files.

Place the uncompressed files in data/ and run this script from its parent directory.
The output is retrained_power.py. The first 50,000 images determine all weights.
This script uses the last 10,000 to report validation accuracy. The broader search used them for model selection.

The discrete search is sensitive to floating-point rounding. For reproducibility
on Apple Silicon, use Python 3.11.18, NumPy 2.4.6 and a single BLAS thread.

    VECLIB_MAXIMUM_THREADS=1 python train_power.py
"""
import numpy as np

DATA = 'data'
TRAIN_SIZE = 50_000
# A single-quoted bytes literal needs no escapes with this alphabet.
ALPHABET = np.array([c for c in range(32, 127) if c not in (39, 92)])


def features(images):
    """Compute the 54 low-frequency coefficients used by the classifier."""
    parts = []
    for first in range(0, len(images), 128):
        x = images[first:first + 128].astype('f')
        # Weight gradients by the surrounding paper, then measure their
        # change at ink pixels. The leading gradient axis also contributes.
        gradient = np.stack(np.gradient(x, axis=(1, 2)), axis=1)
        exterior = (255 - x[:, None]) * gradient
        change = np.stack(np.gradient(exterior, axis=(1, 2, 3)), axis=1)
        field = x[:, None, None] * change

        # Only three rows of the intermediate transform are needed.
        spectrum = np.fft.ifftn(field, axes=(1, 2, 3))
        low = np.fft.irfft(spectrum[..., :3, :], axis=-1)[..., :3]
        parts.append(np.moveaxis(low.T, -1, 0))

    z = np.concatenate(parts).reshape(len(images), 54)
    # Normalization fixes the scale of the training loss. Multiplication by
    # a positive scalar per image leaves the predicted class unchanged.
    norm = np.maximum(1e-10, np.linalg.norm(z, axis=1, keepdims=True))
    return np.asarray(z / norm * 8, 'f', order='C')


def fit_teacher(x, y):
    """Fit a real-valued classifier by preconditioned gradient descent."""
    n, d = x.shape
    gram = x.T @ x
    reg = n * .00038 * gram.diagonal().mean() / n
    preconditioner = np.linalg.inv(gram.astype('d') + reg * np.eye(d)).astype('f')
    weights = np.zeros((d, 10), 'f')
    target = np.eye(10, dtype='f')[y]
    velocity = 0
    for _ in range(180):
        scores = x @ weights
        probs = np.exp(scores - scores.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        gradient = x.T @ (target - probs) - reg * weights
        velocity = .7 * velocity + 3 * (preconditioner @ gradient)
        weights += velocity
    return weights


def curvature(x, y, weights, temperature, penalty, margin, reg):
    """Compute the gradient and weighted softmax curvature of a margin loss."""
    rows = np.arange(len(y))
    d, classes = weights.shape
    scores = x @ weights
    scores[rows, y] -= margin
    probs = np.exp((scores - scores.max(1, keepdims=True)) / temperature)
    probs /= probs.sum(1, keepdims=True)
    loss = -np.log(probs[rows, y].clip(1e-17))
    importance = (1 + penalty * loss) ** (-2) / len(y)
    residual = probs * importance[:, None]
    residual[rows, y] -= importance
    gradient = x.T @ residual

    h = np.zeros((classes, classes, d, d), 'f')
    for i in range(classes):
        for j in range(i):
            factor = probs[:, i] * probs[:, j] * importance / temperature
            block = (x.T * factor) @ x
            h[i, i] += block
            h[j, j] += block
            h[i, j] = h[j, i] = -block
    h = h.transpose(2, 0, 3, 1).copy().reshape(d * classes, d * classes)
    h.ravel()[::d * classes + 1] += reg
    return gradient, h


def smooth(h, gradient, strength):
    """Dampen directions where the local quadratic penalty rises fastest."""
    scale = np.median(h.diagonal()) * strength
    identity = np.eye(len(h), dtype='f')
    inverse = np.linalg.inv(identity + h / scale)
    return (identity - inverse) * scale, inverse @ gradient.ravel()


def anneal(book, h, linear, seeds, rng, start, end, steps):
    """Optimize one symbol at a time while tracking the full quadratic cost."""
    count, d = seeds.shape
    states = seeds.copy()
    rows = np.arange(d)
    diagonal = h.reshape(d, 10, d, 10)[rows, :, rows, :]
    products = book @ diagonal
    cost = .5 * (products * book).sum(2)
    factor = (np.maximum(cost.mean(1), 1e-7) / np.median(cost.mean(1))) ** .3
    residual = linear + book[states].reshape(count, -1) @ h
    for step in range(steps):
        # The last three sweeps are deterministic coordinate minimization.
        noisy = step < steps - 3
        if noisy:
            strength = start * (end / start) ** (step / (steps - 1))
            noise = rng.standard_normal((d, count, len(book)), dtype='f')
            noise *= (strength * factor)[:, None, None]
        for j in rng.permutation(d):
            block = slice(10 * j, 10 * j + 10)
            old = states[:, j]
            scores = (residual[:, block] - products[j, old]) @ book.T + cost[j]
            if noisy:
                scores += noise[j]
            chosen = scores.argmin(1)
            residual += (book[chosen] - book[old]) @ h[block]
            states[:, j] = chosen
    return states


def losses(x, y, book, codes, margin, temperature, slope, error_weight):
    """Score a batch of discrete models using their true-class margins."""
    scores = x @ book[codes]
    rows = np.arange(len(y))
    correct = scores[:, rows, y].copy()
    scores[:, rows, y] = -100
    gap = scores.max(2) - correct
    smooth_error = 1 / (1 + np.exp(np.clip(-(gap + margin) / temperature, -40, 40)))
    return ((gap >= 0) * error_weight + smooth_error
            + slope * np.maximum(0, gap + .25)).mean(1)


def initialize(x, y, book):
    """Quantize the teacher at several scales and select a starting assignment."""
    teacher = fit_teacher(x, y)
    _, h = curvature(x, y, teacher, 1.55, 0, 0, 2e-6)
    values, vectors = np.linalg.eigh(h.astype(float))
    values = np.maximum(values, 0)
    attenuated = (1 + values / (.82 * values.mean())) ** (-.68) * values
    h = ((vectors * attenuated) @ vectors.T).astype('f')

    rng = np.random.default_rng(5239)
    norm = np.sqrt(teacher.ravel() @ h @ teacher.ravel() / (h.trace() * .25))
    scales = np.linspace(.68, 1.63, 28, dtype='f') / norm
    goal = -(teacher.ravel() @ h) * scales[:, None]
    seeds = rng.integers(len(book), size=(len(scales), len(teacher)))
    amp = h.trace() / len(h) * .77
    codes = anneal(book, h, goal, seeds, rng, amp, amp * .056, 77)
    rough = losses(x[:5200], y[:5200], book, codes, .145, .25, .1, .07)
    top = codes[rough.argsort()[:4]]
    fine = losses(x, y, book, top, .125, .213, .11, .08)
    return top[fine.argmin()]


def local_search(x, y, book, start):
    """Refit the local loss around a small population of symbol assignments."""
    rng = np.random.default_rng(3244)
    count = 32

    def select(candidates, progress):
        pool = np.unique(candidates, axis=0)
        sample = rng.integers(len(x), size=3300)
        rough = losses(x[sample], y[sample], book, pool, .19 - .08 * progress,
                       .24 - .09 * progress, .045, .16)
        top = pool[rough.argsort()[:7]]
        fine = losses(x, y, book, top, .1 - .05 * progress,
                      .16 - .045 * progress, .045, .16)
        return top[fine.argsort()]

    population = select(start[None], 0)
    for step in range(22):
        progress = step / 22
        current = population[0]
        sample = rng.integers(len(x), size=9700)
        diversify = rng.random() < .3
        w = book[current]
        temp = rng.uniform(.32, .65) - progress * .117
        gradient, h = curvature(x[sample], y[sample], w, temp,
                                rng.uniform(.05, .24), rng.uniform(.04, .19), 2e-6)
        adjusted, linear = smooth(h, gradient, .35 + 3.5 * rng.random())
        damp = np.exp(rng.uniform(-3., -.75))
        adjusted += damp * h
        linear += damp * gradient.ravel()
        seeds = np.tile(current, (count, 1))
        if diversify:
            seeds[count//2:] = population[rng.integers(len(population), size=count//2)]
        goal = linear * rng.uniform(.75, 1.85, (count, 1)).astype('f') - w.ravel() @ adjusted
        amp = np.median(adjusted.diagonal()) * rng.uniform(.1, .72)
        trial = anneal(book, adjusted, goal, seeds, rng, amp, amp * .049, rng.integers(34, 67))
        population = select(np.vstack([current, population[:4], trial]), progress)
    return population[0]


def pair_candidates(book, code, h, gradient, k):
    """Combine promising single edits, including the interaction between them."""
    d = len(code)
    blocks = h.reshape(d, 10, d, 10)
    rows = np.arange(d)
    diff = book[None] - book[code, None]
    diagonal = blocks[rows, :, rows, :]
    singles = (diff * (gradient.reshape(d, 1, 10) + .5 * diff @ diagonal)).sum(2)
    singles[rows, code] = 100000.
    small = np.argpartition(singles, k, axis=1)[:, :k]
    short = np.take_along_axis(singles, small, axis=1)
    delta = book[small] - book[code, None]
    u, v = np.triu_indices(d, 1)
    pairs = delta[u] @ blocks[u, :, v, :] @ delta[v].transpose(0, 2, 1)
    pairs += short[u, :, None] + short[v, None, :]
    matrix = pairs.reshape(len(u), -1)
    nearest = matrix.argmin(1)
    gains = matrix[np.arange(len(u)), nearest]
    top = gains.argsort()[:38]
    r = np.arange(len(top))
    pool = np.tile(code, (52, 1))
    pool[r, u[top]] = small[u[top], nearest[top] // k]
    pool[r, v[top]] = small[v[top], nearest[top] % k]
    i, j = divmod(singles.ravel().argsort()[:14], len(book))
    pool[len(top) + np.arange(14), i] = j
    return pool


def population_search(x, y, book, start):
    """Alternate between local proposals and a wider search over symbol pairs."""
    rng = np.random.default_rng(19107)
    count = 52
    best = start.copy()
    memory = np.tile(start, (count, 1))

    def evaluate(codes):
        return losses(x, y, book, codes, .061, .125, .055, .17)

    best_loss = evaluate(best[None])[0]
    for step in range(80):
        progress = step % 32 / 32
        if progress == 0:
            current = best.copy()
        sample = rng.integers(len(x), size=rng.integers(8500, 18500))
        w = book[current]
        temp = rng.uniform(.28, .58) - .06 * progress
        penalty = rng.uniform(.055, .29) + progress * .07
        gradient, h = curvature(x[sample], y[sample], w, temp, penalty,
                                rng.uniform(.04, .2), 7e-6)
        h *= rng.uniform(.63, 1.26)
        adjusted, linear = smooth(h, gradient, np.exp(rng.uniform(-.9, 2.6) + 1.4 * progress))
        damp = 10 ** rng.uniform(-2.1, -.3)
        adjusted += damp * h
        linear += damp * gradient.ravel()
        goal = linear * rng.uniform(.72, 1.96, (count, 1)).astype('f') - w.ravel() @ adjusted
        if rng.random() < .3:
            seeds = pair_candidates(book, current, adjusted, linear, rng.integers(8, 21))
        else:
            seeds = memory.copy()
            seeds[:count//3] = current
            seeds[count//3:2*count//3] = best
        peak = np.exp(rng.uniform(-2.2, -.26) - .31 * progress)
        amp = peak * np.median(adjusted.diagonal())
        memory = anneal(book, adjusted, goal, seeds, rng, amp, amp * .055, rng.integers(25, 68))
        pool = np.unique(np.vstack([memory, seeds, current, best]), axis=0)
        if len(pool) < 2:
            continue
        sample = rng.integers(len(x), size=4700)
        rough = losses(x[sample], y[sample], book, pool, .14, .19, .055, .05)
        top = pool[rough.argsort()[:9]]
        scores = evaluate(top)
        i = scores.argmin()
        if scores[i] < best_loss - 1e-7:
            best_loss = scores[i]
            best = top[i].copy()
        current = best.copy()
        if progress < .75 and rng.random() < .65:
            toss = rng.uniform(.0003, .0038)
            current = top[(scores + rng.normal(0, toss, len(scores))).argmin()]
    return best


def single_edit(x, y, book, code):
    """Screen every one-symbol change, then rescore 120 finalists on all training rows."""
    baseline = x @ book[code]
    best = (baseline.argmax(1) == y).sum()
    winner = code.copy()
    candidates = []
    for j in range(len(code)):
        for i in range(len(book)):
            if i == code[j]:
                continue
            delta = book[i] - book[code[j]]
            scores = baseline[:5800] + x[:5800, j, None] * delta
            candidates.append(((scores.argmax(1) == y[:5800]).sum(), j, i))
    for _, j, i in sorted(candidates, reverse=True)[:120]:
        scores = baseline + x[:, j, None] * (book[i] - book[code[j]])
        correct = (scores.argmax(1) == y).sum()
        if correct > best:
            best = correct
            winner = code.copy()
            winner[j] = i
    return winner


def triple_edit(x, y, book, code):
    """Generate a distinct model by jointly replacing three dependent coefficients."""
    # Features 3, 4 and 5 occur in the ratio -2 to 1 to 1. Their combined
    # contribution therefore depends on just one ten-dimensional vector.
    assert np.max(np.abs(x[:, 3] + 2 * x[:, 4])) < 1e-5
    assert np.max(np.abs(x[:, 4] - x[:, 5])) < 1e-5
    target = book[code[4]] + book[code[5]] - 2 * book[code[3]]
    alternatives = book[None, :, None] + book[None, None, :] - 2 * book[:, None, None]
    error = np.sum((alternatives - target)**2, axis=3)
    # Require a change at each position. This final variant can have a
    # lower training accuracy than the starting assignment.
    error[code[3], :, :] = np.inf
    error[:, code[4], :] = np.inf
    error[:, :, code[5]] = np.inf
    shortlist = np.argpartition(error.ravel(), 30)[:30]
    triples = np.array(np.unravel_index(shortlist, error.shape)).T
    variants = np.tile(code, (len(triples), 1))
    variants[:, 3:6] = triples
    correct = [((x @ book[v]).argmax(1) == y).sum() for v in variants]
    return variants[np.argmax(correct)]


def fit(x, y):
    # Inference uses the same signed 64-bit wrapping powers. Each character
    # selects one row of ten weights, one per class.
    raw = ALPHABET[:, None] ** np.arange(9, 19) * 564
    initial = raw.astype('d')
    initial -= initial.mean(1, keepdims=True)
    initial *= .5 / initial.std()
    code = initialize(x, y, initial.astype('f'))

    # Preserve float32 reduction order for the discrete optimization.
    book = (raw.T.copy().T.astype('d') / 2**63).astype('f')
    book -= book.mean(1, keepdims=True)
    book *= .5 / np.std(book, dtype='d')
    code = local_search(x, y, book, code)
    code = population_search(x, y, book, code)

    # The final two steps compare class predictions directly.
    book = raw.astype('f') / 2.**63
    book -= book.mean(1, keepdims=True)
    code = single_edit(x, y, book, code)
    code = triple_edit(x, y, book, code)
    return bytes(ALPHABET[code].astype('B'))


def main():
    images = np.fromfile(DATA + '/train-images-idx3-ubyte', 'B', offset=16).reshape(60000, 28, 28)
    labels = np.fromfile(DATA + '/train-labels-idx1-ubyte', 'B', offset=8)
    x = features(images)
    encoded = fit(x[:TRAIN_SIZE], labels[:TRAIN_SIZE])
    source = (b"from numpy import*;g=gradient;p=argmax([*b'" + encoded
              + b"']**c_[9:19]*564@fft.irfftn(X*g(~X*g(X))).T[:3,:3].flat)")
    assert len(source) == 153 and all(32 <= c <= 126 for c in source)
    with open('retrained_power.py', 'wb') as out:
        out.write(source)

    weights = (np.frombuffer(encoded, 'B').astype('int64')[:, None] ** np.arange(9, 19)) * 564
    correct = (x @ weights).argmax(1) == labels
    print(f'Training {correct[:TRAIN_SIZE].sum()}/{TRAIN_SIZE}')
    print(f'Validation {correct[TRAIN_SIZE:].sum()}/{len(labels) - TRAIN_SIZE}')
    print(source.decode('ascii'))


if __name__ == '__main__':
    main()
