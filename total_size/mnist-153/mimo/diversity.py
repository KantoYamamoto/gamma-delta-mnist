"""Multi-branch symbol detection, then compress the training runs to 153 bytes."""
import numpy as np
import train_consensus as t
from .receiver import detect, select, check, encode
from .tangent import shifted

BRANCHES = [(41, 395), (86, 441), (101, 465), (211, 493), (249, 532), (392, 689)]


def one_pass(x, b, seed):
    rng = np.random.default_rng(74328 + seed)
    w, H = t.learner(x)
    h, _ = t.attenuation(H, 1., .69)
    population = []
    # Match the same teacher under three different class-coupling strengths.
    for metric in [H, h, t.attenuation(H, 1., 1.15)[0]]:
        for r in [.16, .56, 1.86]:
            s = rng.uniform(.396, .529)
            ids = detect(w, metric, b, r, s, 'ordered', 36, rng, .54)
            population.append(ids)
            amp = np.median(h.diagonal()) * .21
            goal = -s / w.std() * (w.ravel() @ h)
            # Correct the remaining interference using the entire string.
            population.append(t.gsolve(b, h, goal, ids, rng, amp, amp*.055, 26))
    pool = np.unique(np.vstack(population), axis=0)
    prices = t.game(x[:6500], t.Y[:6500], b, pool, .15, .216, .097, .081)
    chosen = select(x, b, pool[prices.argsort()[:12]])
    local = t.homeostasis(x, b, chosen[None], rng, steps=17, N=42)
    return t.make(x, b, local[None], rng, 51, 34)


def main():
    a = t.basis(t.images)
    u = np.zeros_like(a)
    u[:, 0] = 756.
    b = t.table()
    group, offsets = [], []
    for seed, k in BRANCHES:
        x = shifted(a, k)
        ids = one_pass(x, b, seed)
        _, off = t.calibrate(a[:t.n] @ b[ids]/756, t.Y[:t.n], b[ids[0]])
        group.append(ids)
        offsets.append(int(off))
        print('branch', seed, k, off, t.counts(shifted(a, int(off)), b[ids]), flush=True)
    seq = np.stack(group)
    k = int(np.mean(offsets))
    print('mean', k, t.counts(shifted(a, k), b[seq].mean(0)), flush=True)
    # Choose each offset on the training partition. Scores on the last 10k
    # are printed for auditing and are excluded from all comparisons.
    results = []
    for i, shift in enumerate([420, 477, 539]):
        ids, offset = t.distill(a, u, b, shift, seq, 8600+i)
        fit = (shifted(a[:t.n], offset) @ b[ids]).argmax(1)
        results.append((int((fit == t.Y[:t.n]).sum()), offset, ids))
    count, offset, ids = max(results, key=lambda z: z[0])
    src = encode(ids, offset)
    with open('mimo/trial_diversity.py', 'wb') as f:
        f.write(src)
    expected = (shifted(a[t.n:], offset) @ b[ids]).argmax(1)
    print("final", count, offset, check(src, expected), len(src), flush=True)


if __name__ == "__main__":
    main()
