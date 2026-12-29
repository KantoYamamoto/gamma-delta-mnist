"""A classifier using synthetic paired strokes. Expects uint8 arrays (N, 28, 28)."""
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter

_shapes = ctypes.CDLL(str(Path(__file__).resolve().with_name('shapes.so')))
_shapes.features.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
_shapes.features.restype = None


def describe(images):
    if images.dtype != np.uint8 or images.shape[1:] != (28, 28):
        raise ValueError('expected (N, 28, 28) uint8')
    images = np.ascontiguousarray(images)
    cells = np.zeros((len(images), 25, 15), np.float32)
    _shapes.features(len(images), images.ctypes.data, cells.ctypes.data)

    def normalise(part):
        h = np.sqrt(part.reshape(len(images), -1))
        return h / (np.sqrt((h*h).sum(1, keepdims=True)) + 1e-6)

    return np.column_stack((normalise(cells[:, :, :6]), .6 * normalise(cells[:, :, 6:])))


def stroke_pairs(count=4096):
    """Draw each random cosine path twice, at different slants, widths and intensities."""
    rng = np.random.default_rng(147)
    frequency = np.arange(1., 7.)[:, None]
    wave = np.cos(np.pi * np.linspace(0, 1, 200) * frequency)
    coeff = rng.normal(size=(count, 2, 6)) / frequency.ravel()**1.25
    path = coeff @ wave
    path -= path.mean(axis=-1, keepdims=True)
    path /= path.std(axis=-1, keepdims=True)
    width = rng.uniform(6, 20, (count, 1))

    def draw():
        pts = path + rng.standard_normal((count, 2, 3)) @ wave[:3] * .45 * .09
        pts -= pts.min(axis=-1, keepdims=True)
        pts /= pts.max(axis=-1, keepdims=True)
        pts -= .5
        pts[:, 0] *= width * rng.uniform(.82, 1.18, (count, 1))
        pts[:, 1] *= 20
        pts[:, 0] += pts[:, 1] * rng.uniform(-.5, .5, (count, 1))
        pts = (pts + rng.uniform(13., 14., (count, 2, 1))).round().astype(int).clip(0, 27)
        ink = np.zeros((count, 28, 28), np.float32)
        ink[np.arange(count)[:, None], pts[:, 1], pts[:, 0]] = 1.
        ink = gaussian_filter(ink, (0, 1, 1))
        return np.minimum(255, ink * rng.uniform(450, 1450, (count, 1, 1))).astype(np.uint8)

    return draw(), draw()


@lru_cache(maxsize=1)
def projection():
    """Rank directions by variation between random paths relative to that within a pair."""
    a, b = (describe(batch).astype(float) for batch in stroke_pairs())
    midpoint = (a + b) * .5
    delta = (a - b) * .5
    center = midpoint.mean(axis=0)
    midpoint -= center
    within = delta.T @ delta
    within += np.eye(len(within)) * .1 * within.trace() / len(within)
    _, axes = eigh(midpoint.T @ midpoint, within)
    axes = axes[:, ::-1]
    axes *= np.sign(axes[np.abs(axes).argmax(0), np.arange(len(axes))])
    axes /= np.sqrt(np.sum(axes**2, axis=0))
    return center.astype('f'), axes.astype('f')


def project(images, count):
    center, axes = projection()
    return (describe(images) - center) @ axes[:, :count]


def codebook(seed, bits):
    rng = np.random.default_rng(seed)
    weights = rng.standard_normal((1 << bits, 10))
    weights -= weights.mean(1, keepdims=True)
    weights /= np.sqrt((weights * weights).mean(1, keepdims=True))**.6
    return np.round(weights.astype('f') * 20).clip(-64, 64).astype('b')


def bit_counts(dim, total):
    # Larger alphabets for leading axes, with a three-bit spread.
    desired = total / dim + 3 * (.5 - np.linspace(0, 1, dim))
    sizes = np.floor(desired).astype(int)
    sizes[np.argsort(sizes - desired, kind='stable')[:total - sizes.sum()]] += 1
    return sizes


def encode(seed, indices, size):
    stream = 0
    sizes = bit_counts(len(indices), size * 8 - 8)
    for code, nbits in reversed(list(zip(indices, sizes))):
        if code < 0 or code >= 1 << int(nbits):
            raise ValueError('index exceeds its bit budget')
        stream = (stream << int(nbits)) | int(code)
    return bytes([int(seed)]) + stream.to_bytes(size - 1, 'little')


@lru_cache(maxsize=2)
def unpack(payload):
    if len(payload) != 29:
        raise ValueError('unsupported model size')
    dim = 18
    sizes = bit_counts(dim, len(payload) * 8 - 8)
    stream = int.from_bytes(payload[1:], 'little')
    indices = []
    for k in map(int, sizes):
        indices.append(stream % (1 << k))
        stream >>= k
    return codebook(payload[0], max(sizes))[indices]


def predict(images, payload):
    weights = unpack(payload)
    return (project(images, len(weights)) @ weights).argmax(1)
