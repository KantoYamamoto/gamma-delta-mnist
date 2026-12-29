"""One synthetic pen path per class. The 20-byte file holds all ten selected paths."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline

lib = ct.CDLL(str(Path(__file__).with_name('raster.so').resolve()))
for fn in (lib.features, lib.render):
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
    fn.restype = None

UNIVERSE = 1 << 20
WIDTH = 14
GROUP_SIZE = 1 << WIDTH


def decode(payload):
    """Undo the shared permutation. Every odd multiplier has an inverse mod 2**20."""
    if len(payload) != 20:
        raise ValueError('expected exactly 20 bytes')
    bits = int.from_bytes(payload, 'big')
    header = bits >> (WIDTH * 10)
    group, half = divmod(header, GROUP_SIZE)
    inverse = pow(2*half + 1, -1, UNIVERSE)
    offsets = [(bits >> (WIDTH*i)) % GROUP_SIZE for i in reversed(range(10))]
    return (group * GROUP_SIZE + np.array(offsets)) * inverse % UNIVERSE


def knots(codes):
    """Use the same linear congruential generator for every path."""
    state = np.array(codes, dtype=np.uint32, copy=True)

    def sample():
        nonlocal state
        state = state * 1664525 + 1013904223
        return state.astype(float) / 2**32

    for _ in range(5):
        sample()
    counts = (3 + sample()*7).astype(int)
    turns = np.stack([(sample()*2-1)*2.45 for _ in range(9)], axis=1)
    turns[:, 0] *= np.pi/2.45
    angle = turns.cumsum(1)
    length = np.stack([.45 + 1.1*sample() for _ in range(9)], axis=1)
    steps = np.stack([np.cos(angle), np.sin(angle)], axis=2) * length[:, :, None]
    return counts, np.pad(steps.cumsum(1), ((0, 0), (1, 0), (0, 0)))


@lru_cache(maxsize=7)
def spline_matrix(n):
    basis = make_interp_spline(np.arange(n+1), np.eye(n+1), bc_type='natural')
    return basis(np.linspace(0, n, 33)).astype('f')


def paths(codes, *, perturb=True):
    """Without perturbation, return the original guide curves for display."""
    counts, points = knots(codes)
    if perturb:
        # Matched + and - perturbations preserve the center of each knot.
        shifts = np.random.default_rng(0).standard_normal((3, 10, 2)) * .24
        points = (points[:, None] + np.concatenate([shifts, -shifts])).reshape(-1, 10, 2)
        counts = np.repeat(counts, 6)
    result = np.empty((len(counts), 33, 2), 'f')
    for n in range(3, 10):
        mask = counts == n
        result[mask] = spline_matrix(n) @ points[mask, :n+1].astype('f')
    return result


def draw(codes, *, perturb=True):
    curves = paths(codes, perturb=perturb)
    images = np.empty((len(curves), 28, 28), np.uint8)
    lib.render(len(curves), curves.ctypes.data, images.ctypes.data)
    return images


def describe(images):
    if images.dtype != np.uint8 or images.shape[1:] != (28, 28):
        raise ValueError('expected (N, 28, 28) uint8')
    images = np.ascontiguousarray(images)
    cells = np.empty((len(images), 250), 'f')
    lib.features(len(images), images.ctypes.data, cells.ctypes.data)
    # Orientation, ink, holes, open pockets. Suppress near-empty background channels.
    for section, floor, gain in [(cells[:, :100], 0, 1), (cells[:, 100:125], 0, .2),
                                 (cells[:, 125:150], 36, .3), (cells[:, 150:], 50, .35)]:
        total = np.maximum(section.sum(1, keepdims=True) + floor, 1)
        section[:] = np.sqrt(section / total) * gain
    return cells


def variants(codes):
    return describe(draw(codes)).reshape(len(codes), 6, 250)


@lru_cache(maxsize=1)
def metric():
    """Downweight variation that can be explained by wobble of the pen."""
    samples = variants(np.arange(2048)).astype(float)
    means = samples.mean(1)
    center = means.mean(0)
    delta = (samples - means[:, None]).reshape(-1, 250)
    means -= center
    scatter = means.T @ means / len(means) + 4 * (delta.T @ delta / len(delta))
    eigenvalues, vectors = np.linalg.eigh(scatter)
    scale = (eigenvalues + .03 * eigenvalues[-1]) ** (-.55/2)
    return center.astype('f'), (vectors * scale).astype('f')


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def project(features):
    center, transform = metric()
    return unit((features - center) @ transform)


@lru_cache(maxsize=2)
def classifier(payload):
    # Fold the common linear transform into ten columns for single-image inference.
    center, transform = metric()
    prototypes = project(variants(decode(payload)).mean(1))
    return center, transform @ prototypes.T


def predict(images, payload):
    center, weights = classifier(payload)
    return ((describe(images) - center) @ weights).argmax(1)
