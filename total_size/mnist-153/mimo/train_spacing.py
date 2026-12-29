"""Compare the effect of weighting first derivatives in a 153-byte classifier.

Run from total_size/mnist-153 with single-threaded NumPy 2.4.6, Python 3.11.
Only the first 50,000 training examples supply fitting targets. We compare
the resulting discrete models on the last 10,000 training examples.
"""
import numpy as np
import train_consensus as t
from compact.train_ink149 import alphabet, loss
from mimo.train_pda import full_start, refinement, check

SPACING = [(1, 1), (2, 1), (3, 2), (4, 3), (3, 4), (5, 4), (5, 3), (4, 5)]


def features(spacing):
    """Evaluate only the 54 needed terms from the inverse Fourier transform."""
    row, col = np.indices((28, 28))
    u, v = np.indices((3, 3))
    phase = np.exp(2j * np.pi * (u[:, :, None, None] * col / 54 +
                                 v[:, :, None, None] * row / 28))
    phase[:, :, :, [0, -1]] *= .5
    probes = np.stack([phase.real, phase.imag]).reshape(18, 784).astype('f').T.copy()
    mix = np.fft.ifftn(np.eye(6).reshape(6, 3, 2), axes=(1, 2)).reshape(6, 6).astype('F')
    parts = []
    for images in np.array_split(t.images, 300):
        x = images.astype('f')
        first = np.stack(np.gradient(x, axis=(1, 2)), 1)
        second = np.stack(np.gradient(first, spacing, 1, 1, axis=(1, 2, 3)), 1)
        maps = second * x[:, None, None]
        spatial = maps.reshape(-1, 784) @ probes
        coeff = spatial[:, :9] + 1j * spatial[:, 9:]
        mixed = coeff.reshape(-1, 6, 9).transpose(0, 2, 1) @ mix
        parts.append(mixed.real.reshape(-1, 9, 3, 2).swapaxes(2, 3).reshape(-1, 54))
    return np.vstack(parts)


def source(a, b, ids):
    symbols = bytes(t.chars[ids].astype('B')).decode('ascii')
    program = (f"from numpy import*;g=gradient;p=argmin([*b'{symbols}']**c_[11:21]"
               f"@fft.irfftn(X*g(g(X),{a},{b},{b})).T[:3,:3].flat)").encode()
    assert len(program) == 153 and all(32 <= x <= 126 for x in program)
    return program


def run():
    whole = features(1)
    half = features(2)
    table = alphabet(11, -1)
    records = []
    for a, b in SPACING:
        # Multiply all channels by b. This leaves the argmin unchanged.
        # The first two fields are now scaled by b/a. Interpolate between
        # the transforms with first-derivative factors of one and one half.
        x = t.std(whole + (2 - 2*b/a) * (half - whole))
        fit = t.learner(x)
        _, start = full_start(x, table, *fit, 11)
        ids = refinement(x, table, start, 11)
        cost = loss(x, table, ids)
        hits = t.counts(x, table[ids])
        program = source(a, b, ids)
        assert check(program) == hits[1]
        records.append((cost, program))
        print(a, b, 'teacher', t.counts(x, fit[0]), 'compressed', hits, 'loss', cost, flush=True)
    print('Selected by fitting loss', min(records)[1].decode())


if __name__ == '__main__':
    run()
