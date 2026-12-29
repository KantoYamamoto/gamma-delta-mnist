"""Run a from-scratch 145-byte experiment on real parts of a complex FFT."""
import numpy as np
import train_consensus as t
from mimo import train_pda as p


def code(ids):
    chars = bytes(t.chars[ids].astype('B'))
    result = (b"from numpy import*;g=gradient;p=argmin([*b'" + chars +
              b"']**c_[11:21]@fft.fftn(X*g(g(X))).T[:3,:3].flat)")
    assert len(result) == 145 and all(32 <= v <= 126 for v in result)
    return result


def features(images):
    # Reproduce the real part of the four-dimensional FFT for coordinates
    # used in the score. Complex argmin compares the real components first.
    row, col = np.indices((28, 28))
    u = np.arange(3)[:, None, None, None]
    v = np.arange(3)[None, :, None, None]
    spectral = np.exp(2j * np.pi * (v * row / 28 + u * col / 28))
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
        base.append(measure([x*w for w in [d,d,ay,by,ax,bx]]))
    return np.concatenate(base).real.copy()


def fit():
    x = t.std(features(t.images))
    w, H = t.learner(x)
    raw = (t.chars[:,None] ** np.arange(11,21)).astype(float)
    raw -= raw.mean(1,keepdims=True)
    b = (-raw * (.5 / raw.std())).astype('f')
    results = []
    for seed in (43, 59):
        _, initial = p.full_start(x, b, w, H, seed)
        ids = p.refinement(x,b,initial,seed)
        results.append(ids)
    best = max(results, key=lambda q: int(((x[:t.n] @ b[q]).argmax(1) == t.Y[:t.n]).sum()))
    source = code(best)
    for q in results:
        print('candidate',t.counts(x,b[q]))
    hits = p.check(source)
    assert hits == t.counts(x,b[best])[1]
    print('selected',hits)
    with open('compact/fourier145.py','wb') as file:
        file.write(source)


if __name__ == '__main__':
    fit()
