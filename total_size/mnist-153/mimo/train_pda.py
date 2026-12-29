"""Train 54 printable weights with uncertainty-aware symbol cancellation.

Run python -m mimo.train_pda from total_size/mnist-153/ with the
two uncompressed training IDX files in data/. No test files are consulted.
"""
import numpy as np
import train_consensus as t

OFFSET = 475
SEEDS = (11, 27, 43)


def detector(b, w, metric, rng, scale, uncertainty=True, trials=29, rounds=47):
    """Approximate interfering letters by their means and a scalar variance.

    Each character has ten centered class scores. For feature i, H_ij maps
    feature j's ten-vector to interference in i's matched observation.
    Project the covariance onto the local noise model by matching traces.
    """
    d, c = w.shape
    h = metric / np.median(metric.diagonal())
    off = h.copy().reshape(d, c, d, c)
    idx = np.arange(d)
    diag = off[idx, :, idx, :]
    off[idx, :, idx, :] = 0
    link = off.transpose(0, 2, 1, 3)
    # trace(H_ii^-1 H_ij H_ji) / (c-1) in the centered class subspace
    projected = np.linalg.inv(diag)[:, None] @ link
    power = np.maximum((projected * link).sum((2, 3)) / (c-1), 0)
    off = off.reshape(d*c, d*c)
    self_cost = .5 * ((b @ diag) * b).sum(2)
    factors = rng.uniform(.80, 1.18, (trials, 1)).astype("f") * scale / w.std()
    reference = factors * (w.ravel() @ h)
    mean = rng.normal(0, .17, (trials, d, c)).astype("f")
    energy = (b*b).sum(1)
    second = np.full((trials, d), energy.mean(), "f")
    # Independent trial temperatures encourage different discrete fits.
    temp = rng.uniform(.76, 1.22, (trials, 1)).astype("f")
    for k in range(rounds):
        f = k / (rounds-1)
        observation = (reference - mean.reshape(trials, -1) @ off).reshape(mean.shape)
        logits = observation @ b.T - self_cost
        variance = (second - (mean*mean).sum(2)).clip(0) / (c-1)
        # Heterogeneous uncertainty vanishes as candidate letters harden.
        floor = .35 * (1-f)**1.6 + .013
        noise = floor + (variance @ power.T) * (.68 * (1-f)**1.24) if uncertainty else floor
        logits /= (noise * temp)[:, :, None]
        logits += rng.normal(0, .75*(1-f), logits.shape).astype("f")
        prob = np.exp(logits - logits.max(2, keepdims=True))
        prob /= prob.sum(2, keepdims=True)
        mix = .20
        mean += mix * (prob @ b - mean)
        second += mix * (prob @ energy - second)
    return logits.argmax(2), factors


def shortlist(x, b, candidates):
    losses = t.game(x[:6500], t.Y[:6500], b, candidates, .15, .216, .097, .081)
    choices = candidates[losses.argsort()[:5]]
    loss = t.game(x[:t.n], t.Y[:t.n], b, choices, .117, .184, .081, .098)
    return choices[loss.argsort()]


def start(x, b, w, H, seed, uncertainty=True):
    rng = np.random.default_rng(915453 + seed)
    h, _ = t.attenuation(H, 1., .69)
    direct, adjusted = [], []
    for power, scale in [(.95, .451), (1.28, .428), (1.53, .47)]:
        metric, _ = t.attenuation(H, 1., power)
        ids, factors = detector(b, w, metric, rng, scale, uncertainty)
        direct.append(ids)
        amp = np.median(h.diagonal()) * .18
        adjusted.append(t.gsolve(b, h, -factors * (w.ravel() @ h), ids, rng,
                                 amp, amp*.052, 22))
    return shortlist(x, b, np.vstack(direct)), shortlist(x, b, np.vstack(adjusted))


def full_detector(b, w, metric, rng, scale, coef, trials=29, rounds=47):
    """Keep the ten score components' covariance for each interfering letter.

    The teacher supplies 54 vectors of ten scores. Treat the uncertainty in
    the measured teacher as inversely proportional to the training curvature.
    Marginalize other letters as independent Gaussian ten-vectors. To avoid
    a separate inverse per trial, average their within-trial covariances.
    """
    d, c = w.shape
    idx = np.arange(d)
    floor = np.linalg.inv(metric.astype(float)) * np.median(metric.diagonal())
    factors = rng.uniform(.8, 1.18, (trials, 1)).astype("f") * scale / w.std()
    target = w.ravel() * factors
    temp = rng.uniform(.75, 1.25, (trials, 1, 1)).astype("f")
    probability = rng.uniform(.1, 1.9, (trials, d, len(b))).astype("f")
    probability /= probability.sum(2, keepdims=True)
    mean = probability @ b
    for k in range(rounds):
        f = k / (rounds - 1)
        if k % 4 == 0:
            cov = np.empty((d, c, c))
            for j in range(d):
                a = mean[:, j]
                cov[j] = (b.T * probability[:, j].mean(0)) @ b - a.T @ a / trials
            cov *= coef
            noise = .32 * (1-f)**1.4 + .021
            A = floor * noise
            A.reshape(d, c, d, c)[idx, :, idx, :] += cov
            K = np.linalg.inv(A)
            D = K.reshape(d, c, d, c)[idx, :, idx, :].copy()
            K.reshape(d, c, d, c)[idx, :, idx, :] = 0
            # Correct each block for the removal of its own uncertainty.
            # The focal character is scored discretely against all 93 choices.
            fix = np.linalg.inv(np.eye(c) - cov @ D)
            diag = D @ fix
            blocks = K.reshape(-1, d, c).transpose(1, 0, 2) @ fix
            links = blocks.transpose(1, 0, 2).reshape(d*c, d*c).astype("f")
            self_cost = .5 * ((b @ diag) * b).sum(2).astype("f")
            own = target.reshape(trials, d, c).transpose(1, 0, 2) @ diag
            reference = target @ links + own.transpose(1, 0, 2).reshape(trials, d*c).astype("f")
        residual = (reference - mean.reshape(trials, -1) @ links).reshape(trials, d, c)
        logits = (residual @ b.T - self_cost) / temp
        logits += rng.standard_normal(logits.shape, dtype="f") * .80 * (1-f)**.84
        p = np.exp(logits - logits.max(2, keepdims=True))
        probability += .26 * (p / p.sum(2, keepdims=True) - probability)
        mean = probability @ b
    return logits.argmax(2), factors


def full_start(x, b, w, H, seed):
    rng = np.random.default_rng(915453 + seed)
    h, _ = t.attenuation(H, 1., .69)
    direct, adjusted = [], []
    for power, scale, coef in [(.52, .451, .55), (.66, .428, .44), (.39, .47, .36)]:
        metric, _ = t.attenuation(H, 1., power)
        ids, factors = full_detector(b, w, metric, rng, scale, coef)
        direct.append(ids)
        amp = np.median(h.diagonal()) * .18
        adjusted.append(t.gsolve(b, h, -factors * (w.ravel() @ h), ids, rng,
                                 amp, amp*.052, 22))
    return shortlist(x, b, np.vstack(direct)), shortlist(x, b, np.vstack(adjusted))


def refinement(x, b, ids, seed):
    rng = np.random.default_rng(473811 + seed)
    one = t.homeostasis(x, b, ids[:1], rng, steps=17, N=42)
    return t.make(x, b, one[None], rng, 51, 34)


def code(bins):
    symbols = bytes(t.chars[bins].astype("B"))
    text = (b"from numpy import*;g=gradient;p=argmin(47**c_[6:16]%[*b'"
            + symbols + b"']@fft.irfftn(X*g(g(X))+475).T[:3,:3].flat)")
    assert len(text) == 153 and all(32 <= v <= 126 for v in text)
    return text


def check(text):
    program = compile(text, "pda_candidate.py", "exec")
    correct = 0
    for image, label in zip(t.images[t.n:], t.Y[t.n:]):
        scope = {"X": image}
        exec(program, scope)
        assert isinstance(scope["p"], (int, np.integer))
        correct += int(scope["p"] == label)
    return correct


def run(x, b, w, H, methods):
    fitted = []
    for seed in SEEDS:
        for method in methods:
            if method == "control":
                initial, _ = t.seed(x, b, w, H, seed)
            elif method == "covariance":
                _, initial = full_start(x, b, w, H, seed)
            else:
                _, initial = start(x, b, w, H, seed, uncertainty=method == "scalar")
            result = refinement(x, b, initial, seed)
            costs = t.game(x[:t.n], t.Y[:t.n], b, result[None], .061, .125, .055, .17)
            fitted.append((float(costs[0]), method, seed, initial[0], result))
            print("fit", method, seed, float(costs[0]), flush=True)
    for method in methods:
        # Choose exactly one string per method by fitting loss alone.
        records = [r for r in fitted if r[1] == method]
        loss, _, seed, _, winner = min(records, key=lambda r: r[0])
        text = code(winner)
        path = "mimo/candidate_" + method + ".py"
        with open(path, "wb") as stream:
            stream.write(text)
        for cost, _, j, before, after in records:
            print(method, j, t.counts(x, b[before]), t.counts(x, b[after]), flush=True)
        independent = check(text)
        assert independent == t.counts(x, b[winner])[1]
        print("verified", path, seed, independent, len(text), text.decode("ascii"), flush=True)


if __name__ == "__main__":
    raw = t.basis(t.images)
    raw[:, 0] += 756 * OFFSET
    features = t.std(raw)
    teacher, metric = t.learner(features)
    run(features, t.table(), teacher, metric, ("control", "scalar", "constant", "covariance"))
