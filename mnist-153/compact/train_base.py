"""Save a byte by replacing the two-digit base of the power decoder.

Screen on the first 8,200 training images. Then refine the top four
decoders on the first 50,000 and choose a program by fitting loss.
"""
import numpy as np
import train_consensus as t
from mimo.train_pda import full_start, refinement, check
from .train_ink149 import loss


def table(base, low, sign):
    b = (base**np.arange(low, low+10) % t.chars[:, None]).astype('d')
    b -= b.mean(1, keepdims=True)
    return (b * (sign * .5 / b.std())).astype('f')


def screen(x, w, H):
    """Try one-digit bases, starting exponents and both decision rules."""
    h, _ = t.attenuation(H, 1., .69)
    metric = t.setup(w, h, 2.64, .47, .206)
    amp = np.median(h.diagonal()) * .18
    results = []
    for base in range(2, 10):
        for low in range(3, 10):
            for sign in (-1, 1):
                b = table(base, low, sign)
                # Skip tables with very little variation for a digit.
                if np.min(b.std(0)) < .26:
                    continue
                rng = np.random.default_rng(89862)
                ids, f = t.potential(b, metric, rng, 16, 35)
                target = -(f[:, 0] * .47 / w.std()) * (w.ravel() @ h)
                pop = t.gsolve(b, h, target, ids, rng, amp, amp*.052, 15)
                scores = t.game(x[:8200], t.Y[:8200], b, pop, .15, .216, .097, .081)
                results.append((float(scores.min()), base, low, sign))
    return sorted(results)


def run():
    raw = t.basis(t.images)
    u = np.zeros_like(raw)
    u[:, 0] = 756
    x = t.std(raw + 475*u)
    w, H = t.learner(x)
    rows = screen(x, w, H)
    print('screened', len(rows), 'shortlist', rows[:4], flush=True)
    trials = []
    for _, base, low, sign in rows[:4]:
        b = table(base, low, sign)
        for seed in (11, 43):
            _, initial = full_start(x, b, w, H, seed)
            ids = refinement(x, b, initial, seed)
            _, k = t.calibrate(raw[:t.n] @ b[ids] / 756, t.Y[:t.n], b[ids[0]], 100, 999)
            adjusted = t.std(raw + k*u)
            cost = loss(adjusted, b, ids)
            mode = 'min' if sign == -1 else 'max'
            symbols = bytes(t.chars[ids].astype('B')).decode('ascii')
            code = (f"from numpy import*;g=gradient;p=arg{mode}({base}**c_[{low}:{low+10}]%"
                    f"[*b'{symbols}']@fft.irfftn(X*g(g(X))+{k}).T[:3,:3].flat)").encode('ascii')
            assert len(code) == 152 and all(32 <= c <= 126 for c in code)
            print('fit', base, low, sign, seed, k, cost, t.counts(adjusted, b[ids]), flush=True)
            trials.append((cost, code))
    cost, code = min(trials)
    print('winner', cost, check(code), flush=True)
    with open('compact/student_base.py', 'wb') as stream:
        stream.write(code)


if __name__ == '__main__':
    run()
