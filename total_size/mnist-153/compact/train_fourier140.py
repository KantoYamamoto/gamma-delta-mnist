"""Fit a 140-byte classifier to the first 50,000 training images.

Run from total_size/mnist-153/ with the uncompressed MNIST training files.
The final check executes the chosen program on the last 10,000 training
examples. No test images or previous weights enter this experiment.
"""
import numpy as np
import train_consensus as t
from mimo import train_pda as p
from compact.train_ink149 import loss


def features(images):
    # NumPy orders complex scores by real part first. Project only that
    # component during training, then check predictions with the full FFT.
    row, col = np.indices((28, 28))
    u, v = np.indices((2, 4))
    spectral = np.exp(2j*np.pi*(u[..., None, None]*col/28 + v[..., None, None]*row/28))
    probes = np.stack([spectral.real, spectral.imag]).reshape(16, 784).astype('f').T.copy()
    basis = np.eye(6).reshape(6, 3, 2)
    channels = np.fft.ifftn(basis, axes=(1, 2)).reshape(6, 6).astype('F')
    parts = []
    for j in range(0, len(images), 256):
        x = images[j:j+256].astype('f')
        a, b = np.gradient(x, axis=(1, 2))
        ay, ax = np.gradient(a, axis=(1, 2))
        by, bx = np.gradient(b, axis=(1, 2))
        maps = np.stack([b-a, b-a, ay, by, ax, bx], axis=1)
        maps *= x[:, None]
        z = (maps.reshape(-1, 784) @ probes).reshape(len(x), 6, 2, 8)
        signal = z[:, :, 0] + 1j*z[:, :, 1]
        f = (signal.transpose(0, 2, 1) @ channels).real
        parts.append(f.reshape(len(x), 8, 3, 2).swapaxes(2, 3).copy())
    return t.std(np.concatenate(parts))


def alphabet():
    w = (np.arange(3, 13)**4 % t.chars[:, None]).astype(float)
    w -= w.mean(1, keepdims=True)
    return (w * (.5 / w.std())).astype('f')


def program(ids):
    text = (b"from numpy import*;g=gradient;p=argmax(c_[3:13]**4%[*b'"
            + bytes(t.chars[ids].astype('B'))
            + b"']@fft.fftn(X*g(g(X))).T[:2,:4].flat)")
    assert len(text) == 140 and all(32 <= c <= 126 for c in text)
    return text


def run():
    x = features(t.images)
    b = alphabet()
    teacher = t.learner(x)
    print('Uncompressed', t.counts(x, teacher[0]), flush=True)
    trials = []
    for seed in (11, 27, 43):
        _, initial = p.full_start(x, b, *teacher, seed)
        ids = p.refinement(x, b, initial, seed)
        cost = loss(x, b, ids)
        trials.append((cost, seed, ids))
        print('Fit', seed, cost, t.counts(x, b[ids]), flush=True)
    _, seed, ids = min(trials)
    text = program(ids)
    code = compile(text, 'fourier140.py', 'exec')
    predictions = []
    for image in t.images[t.n:]:
        scope = {'X': image}
        exec(code, scope)
        predictions.append(int(scope['p']))
    np.testing.assert_array_equal(predictions, (x[t.n:] @ b[ids]).argmax(1))
    hits = np.count_nonzero(predictions == t.Y[t.n:])
    print('Selected', seed, hits, 'correct of 10000', len(text), 'bytes')
    with open('compact/fourier140.py', 'wb') as stream:
        stream.write(text)


if __name__ == '__main__':
    run()
