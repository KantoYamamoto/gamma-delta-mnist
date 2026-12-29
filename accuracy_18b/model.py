"""Handwritten digit classification with the original 18-byte curve model.

Pass the exact 18 bytes to Classifier once. Call the resulting object with a
single (28, 28) uint8 image or its predict method with an (N, 28, 28) array.
The only third-party package is NumPy. All reference strokes and comparison
matrices are generated in memory, without reading training or test data.
"""
import numpy as np


def decode(payload):
    """Return the ten curve IDs, projection dimension and mixture weight."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("expected the 18 raw bytes of the model")
    raw = bytes(payload)
    if len(raw) != 18:
        raise ValueError("expected exactly 18 model bytes")
    header, mode = divmod(int.from_bytes(raw[:3], "big"), 16)
    pair, profile = divmod(mode, 2)
    if pair >= 5:
        raise ValueError("invalid short digit pair")

    # Each of the eight long IDs shares a seven-bit prefix after permutation.
    prefix, half = divmod(header, 8192)
    inverse = pow(2 * half + 1, -1, 1 << 20)
    offsets = int.from_bytes(raw[5:], "big")
    ids = list(raw[3:5])
    for i in reversed(range(8)):
        low = (offsets >> (13 * i)) & 8191
        ids.append(((prefix << 13) + low) * inverse % (1 << 20))
    axes, weight = ((192, .25), (32, .4))[profile]
    return np.roll(ids, 2 * pair), axes, weight


def _pen_knots(codes):
    """Generate one polyline per curve ID with parallel uint32 random streams."""
    state = np.array(codes, dtype=np.uint32, copy=True)

    def sample():
        nonlocal state
        state = state * 1664525 + 1013904223
        return state.astype(float) / 2**32

    for _ in range(5):
        sample()
    counts = (3 + sample() * 7).astype(int)
    turns = np.stack([(sample() * 2 - 1) * 2.45 for _ in range(9)], axis=1)
    turns[:, 0] *= np.pi / 2.45
    angle = turns.cumsum(1)
    length = np.stack([.45 + 1.1 * sample() for _ in range(9)], axis=1)
    steps = np.stack([np.cos(angle), np.sin(angle)], axis=2) * length[:, :, None]
    return counts, np.pad(steps.cumsum(1), ((0, 0), (1, 0), (0, 0)))


def _pen_spline(n):
    """Interpolation matrix for 33 samples of a natural cubic over n intervals."""
    knots = np.eye(n + 1)
    # The second derivatives divided by six vanish at the two endpoints.
    system = 4 * np.eye(n - 1) + np.eye(n - 1, k=1) + np.eye(n - 1, k=-1)
    curvature = np.linalg.solve(system, np.diff(knots, n=2, axis=0))
    curvature = np.pad(curvature, ((1, 1), (0, 0)))
    t = np.linspace(0, n, 33)
    i = np.minimum(t.astype(int), n - 1)
    b = (t - i)[:, None]
    a = 1 - b
    weights = (a * knots[i] + b * knots[i + 1]
               + (a**3 - a) * curvature[i] + (b**3 - b) * curvature[i + 1])
    return weights.astype(np.float32)


def _pen_paths(codes, perturb):
    counts, points = _pen_knots(codes)
    if perturb:
        # Use the same three matched pairs of jitters for every prototype.
        shifts = np.random.default_rng(0).standard_normal((3, 10, 2)) * .24
        points = (points[:, None] + np.concatenate([shifts, -shifts])).reshape(-1, 10, 2)
        counts = np.repeat(counts, 6)
    paths = np.empty((len(counts), 33, 2), np.float32)
    for n in range(3, 10):
        mask = counts == n
        paths[mask] = _pen_spline(n) @ points[mask, :n + 1].astype(np.float32)
    return paths


def draw(codes, *, perturb=True):
    """Draw six ink samples per ID, or a single unperturbed curve for display."""
    paths = _pen_paths(codes, perturb)
    low, high = paths.min(1, keepdims=True), paths.max(1, keepdims=True)
    span = high - low
    extent = np.maximum(span.max(2, keepdims=True), 1e-4)
    scale = 17 / np.maximum(span, extent * np.array([.78, .6], np.float32))
    paths = 13.5 + (paths - (low + high) / 2) * scale

    # Visit only the pixels in each line segment's padded bounding box.
    start = paths[:, :-1].reshape(-1, 2)
    end = paths[:, 1:].reshape(-1, 2)
    origin = np.minimum(start, end).astype(np.int32) - 2
    size = np.maximum(start, end).astype(np.int32) + 3 - origin
    width, height = size.T
    area = width * height
    segment = np.repeat(np.arange(len(start), dtype=np.int32), area)
    first = np.cumsum(area, dtype=np.int32) - area
    offset = np.arange(len(segment), dtype=np.int32) - first[segment]
    row, col = np.divmod(offset, width[segment])
    col += origin[segment, 0]
    row += origin[segment, 1]

    # Project onto the nearest point of each segment. A round nib deposits
    # full ink up to radius 0.85, fading to zero at radius 1.85.
    dx, dy = (end - start).T
    inverse = 1 / (dx * dx + dy * dy + 1e-8)
    dx, dy = dx[segment], dy[segment]
    x = col.astype(np.float32) - start[segment, 0]
    y = row.astype(np.float32) - start[segment, 1]
    t = ((x * dx + y * dy) * inverse[segment]).clip(0, 1)
    x -= dx * t
    y -= dy * t
    ink = ((1.85 - np.sqrt(x * x + y * y)) * 255).clip(0, 255).astype(np.uint8)
    pixels = np.zeros((len(paths), 28, 28), np.uint8)
    np.maximum.at(pixels, (segment // 32, row, col), ink)
    return pixels


def _sketch_warp(images):
    """Deskew and resize with zero-padded bilinear interpolation."""
    ink = images.astype(np.float32) / 255
    grid = np.arange(28, dtype=np.float32)
    x, y = grid[None, :], grid[:, None]

    def moment(a):
        # Preserve row-major, single-precision accumulation order.
        return a.reshape(len(ink), 784).cumsum(axis=1)[:, -1, None, None]

    mass = moment(ink)
    mass[mass == 0] = 1
    mx, my = ink*x, ink*y
    cx, cy = moment(mx)/mass, moment(my)/mass
    sy = np.sqrt(np.maximum(1, moment(my*y)/mass - cy*cy))
    slant = (moment(mx*y)/mass - cx*cy)/(sy*sy)
    sx = np.sqrt(np.maximum(np.float32(2.1)**2,
                            moment(mx*x)/mass - cx*cx - slant*slant*sy*sy))
    py = (y - 13.5)/6 * sy + cy
    px = (x - 13.5)/6 * sx + cx + slant*(py - cy)
    i, j = np.floor(px), np.floor(py)
    u, v = px - i, py - j
    i = i.astype(np.int32) + 1
    j = j.astype(np.int32) + 1
    padded = np.pad(ink, ((0, 0), (1, 1), (1, 1)))
    batch = np.arange(len(ink))[:, None, None]

    def pixel(col, row):
        return padded[batch, row.clip(0, 29), col.clip(0, 29)]

    a = (1-u)*pixel(i, j) + u*pixel(i+1, j)
    b = (1-u)*pixel(i, j+1) + u*pixel(i+1, j+1)
    return np.minimum(1, (1-v)*a + v*b)


def _sketch_pool(channels):
    """Accumulate each 5 by 5 cell in pixel order, omitting zero weights."""
    coord = (np.arange(1, 27, dtype=np.float32) - 13.5)/(6*np.float32(.78)) + 2
    taps = np.maximum(0, 1 - abs(np.arange(5, dtype=np.float32)[:, None] - coord))
    cells = np.empty((len(channels), 10, 25), np.float32)
    for k in range(25):
        row, col = divmod(k, 5)
        weights = (taps[row, :, None] * taps[col]).ravel()
        ids = np.flatnonzero(weights)
        counts = channels[:, :, ids] * weights[ids]
        cells[:, :, k] = counts.cumsum(axis=2)[:, :, -1]
    return cells.reshape(len(channels), 250)


def sketch_features(images):
    """Describe gradient direction, ink, enclosed gaps and open pockets."""
    ink = _sketch_warp(images)
    center = ink[:, 1:-1, 1:-1]
    dx = ink[:, 1:-1, 2:] - ink[:, 1:-1, :-2]
    dy = ink[:, 2:, 1:-1] - ink[:, :-2, 1:-1]
    diff = abs(dx) - abs(dy)
    diag = np.minimum(abs(dx), abs(dy))*np.sqrt(np.float32(2))
    negative = dx*dy < 0
    channels = [np.maximum(diff, 0), diag*negative,
                np.maximum(-diff, 0), diag*~negative, center]

    # Each ray includes the starting pixel, unlike the eight-ray descriptor.
    scan = np.maximum.accumulate
    left = scan(ink, axis=2)[:, 1:-1, 1:-1]
    up = scan(ink, axis=1)[:, 1:-1, 1:-1]
    right = scan(ink[:, :, ::-1], axis=2)[:, 1:-1, -2:0:-1]
    down = scan(ink[:, ::-1, :], axis=1)[:, -2:0:-1, 1:-1]
    channels.append((1-center)*left*up*right*down)
    rays = [left, up, right, down]*2
    for k in range(4):
        channels.append((1-rays[k])*rays[k+1]*rays[k+2]*rays[k+3])

    cells = _sketch_pool(np.stack(channels, axis=1).reshape(len(ink), 10, 676))
    for start, stop, floor, gain in [(0, 100, 0, 1), (100, 125, 0, .2),
                                     (125, 150, 36, .3), (150, 250, 50, .35)]:
        section = cells[:, start:stop]
        total = np.maximum(section.sum(1, keepdims=True) + floor, 1)
        section[:] = np.sqrt(section / total) * gain
    return cells


def _paired_rays(images):
    """Maximum ink beyond each interior pixel in eight compass directions."""
    rays = []
    for k in range(4):
        view = np.rot90(images, k, axes=(1, 2))
        east = np.zeros_like(view)
        east[:, :, :-1] = np.maximum.accumulate(view[:, :, :0:-1], axis=2)[:, :, ::-1]
        southeast = np.zeros_like(view)
        for row in reversed(range(27)):
            southeast[:, row, :-1] = np.maximum(view[:, row+1, 1:], southeast[:, row+1, 1:])
        for ray in (east, southeast):
            rays.append(np.rot90(ray, -k, axes=(1, 2))[:, 1:-1, 1:-1])
    return np.stack(rays, axis=-1)


def paired_features(images):
    """Compute six gradient and nine background channels in each of 25 cells."""
    ink = images.astype(float)
    y, x = np.mgrid[:28, :28].astype(float)
    mass = ink.sum((1, 2), keepdims=True).clip(min=1)

    def moment(field):
        return (ink * field).sum((1, 2), keepdims=True) / mass

    cx, cy = moment(x), moment(y)
    xx = moment(x*x) - cx*cx
    yy = np.maximum(1, moment(y*y) - cy*cy)
    xy = moment(x*y) - cx*cy
    shear = xy / yy
    height = np.sqrt(yy)
    width = np.sqrt(np.maximum(2.35**2, xx - shear*(2*xy - shear*yy)))
    fy = y[1:-1, 1:-1] - cy
    fx = x[1:-1, 1:-1] - cx - shear*fy
    u, v = 2 + (fx / width)*1.4, 2 + (fy / height)*1.4

    def gradient(z):
        d = z[:, :, 2:] - z[:, :, :-2]
        return d[:, 1:-1] + .25*(d[:, :-2] + d[:, 2:])

    dx = gradient(ink)
    dy = (gradient(ink.swapaxes(1, 2)).swapaxes(1, 2) + shear*dx)*height
    dx *= width
    magnitude = np.sqrt(dx*dx + dy*dy)
    angle = np.arctan2(dy, dx) * 6 / np.pi
    orient = np.floor(angle).astype(int)
    fraction = angle - orient

    rays = _paired_rays(images)
    closed = (rays >= 96).mean(axis=-1)
    bg = (1 - ink[:, 1:-1, 1:-1]/255) * (closed >= .5)
    cells = np.zeros((len(images)*25, 15), dtype=np.float32)

    def votes(mask):
        # Keep pixel order so each addition rounds to float32 as in the original.
        row, col = np.floor(v[mask]).astype(int), np.floor(u[mask]).astype(int)
        row = row[:, None] + np.array([0, 0, 1, 1])
        col = col[:, None] + np.array([0, 1, 0, 1])
        weight = (1 - abs(row-v[mask, None])) * (1 - abs(col-u[mask, None]))
        idx, corner = np.nonzero((row >= 0) & (row < 5) & (col >= 0) & (col < 5))
        target = 25*np.nonzero(mask)[0][idx] + 5*row[idx, corner] + col[idx, corner]
        return idx, target, weight[idx, corner]

    edge = magnitude > 0
    idx, target, weight = votes(edge)
    strength = weight * magnitude[edge][idx]
    bins, frac = orient[edge][idx] % 6, fraction[edge][idx]
    addresses = np.column_stack((target*15 + bins, target*15 + (bins+1) % 6))
    values = np.column_stack((strength*(1-frac), strength*frac))
    np.add.at(cells.ravel(), addresses.ravel(), values.ravel())

    inside = bg > 0
    idx, target, weight = votes(inside)
    opacity, area = bg[inside, None], closed[inside, None]
    gaps = opacity * (1 - rays[inside] / 255) * (area*area)
    directions = np.column_stack((gaps, opacity*area**4))
    np.add.at(cells[:, 6:], target, weight[:, None] * directions[idx])

    def normalise(part):
        h = np.sqrt(part.reshape(len(images), -1))
        return h / (np.sqrt((h*h).sum(1, keepdims=True)) + 1e-6)

    return np.column_stack((normalise(cells[:, :6]), .6 * normalise(cells[:, 6:])))


def _paired_blur(ink):
    """Separable Gaussian blur with reflected edges and one-pixel sigma."""
    kernel = np.exp(-.5 * np.arange(-4, 5)**2)
    kernel /= kernel.sum()
    for axis in (1, 2):
        data = np.pad(ink.swapaxes(axis, 2), ((0, 0), (0, 0), (4, 4)), mode='symmetric')
        windows = np.lib.stride_tricks.sliding_window_view(data, 9, axis=-1)
        ink = (windows @ kernel).astype(np.float32).swapaxes(axis, 2)
    return ink


def _paired_stroke_pairs(count=4096):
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
        ink = _paired_blur(ink)
        return np.minimum(255, ink * rng.uniform(450, 1450, (count, 1, 1))).astype(np.uint8)

    return draw(), draw()


def paired_projection():
    """Find axes that emphasize shape changes over variation within a pair."""
    def descriptors(ink):
        return np.vstack([paired_features(ink[i:i+128]) for i in range(0, len(ink), 128)]).astype(float)

    a, b = (descriptors(batch) for batch in _paired_stroke_pairs())
    midpoint = (a + b) * .5
    delta = (a - b) * .5
    center = midpoint.mean(axis=0)
    midpoint -= center
    within = delta.T @ delta
    within += np.eye(len(within)) * .1 * within.trace() / len(within)
    # Whiten the generalized eigenproblem with a Cholesky factor.
    chol = np.linalg.cholesky(within)
    whitened = np.linalg.solve(chol, midpoint.T)
    _, axes = np.linalg.eigh(whitened @ whitened.T)
    axes = np.linalg.solve(chol.T, axes[:, ::-1])
    axes *= np.sign(axes[np.abs(axes).argmax(0), np.arange(len(axes))])
    axes /= np.sqrt(np.sum(axes**2, axis=0))
    return center.astype('f'), axes.astype('f')


def _sketch_metric():
    """Suppress variation due to jitter using six views of each random path."""
    views = np.empty((2048, 6, 250), np.float64)
    for start in range(0, len(views), 32):
        images = draw(np.arange(start, start + 32))
        views[start:start+32] = sketch_features(images).reshape(32, 6, 250)
    means = views.mean(axis=1)
    center = means.mean(axis=0)
    delta = (views - means[:, None]).reshape(-1, 250)
    means -= center
    scatter = means.T @ means / len(means) + 4 * (delta.T @ delta / len(delta))
    values, vectors = np.linalg.eigh(scatter)
    scales = (values + .03 * values[-1]) ** (-.55 / 2)
    return center.astype(np.float32), (vectors * scales).astype(np.float32)


def _unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-6)


class Classifier:
    """Build the two feature transforms once, then reuse them for every image."""

    def __init__(self, payload):
        ids, count, self._weight = decode(payload)
        self._sketch_center, self._sketch_axes = _sketch_metric()
        self._paired_center, axes = paired_projection()
        self._paired_axes = axes[:, :count]
        a, b = self._features(draw(ids), guides=True)
        self._sketch_guides = a.T
        self._paired_guides = b.T

    def _features(self, images, guides=False):
        a = sketch_features(images)
        b = paired_features(images)
        if guides:
            # Average the six jittered drawings before centering and projection.
            a = a.reshape(10, 6, 250).mean(axis=1)
            b = b.reshape(10, 6, 375).mean(axis=1)
        a = _unit((a - self._sketch_center) @ self._sketch_axes)
        b = _unit((b - self._paired_center) @ self._paired_axes)
        return a, b

    def predict(self, images):
        """Return one digit per image. Input is white ink on black, uint8."""
        images = np.asarray(images)
        if images.ndim != 3 or images.shape[1:] != (28, 28) or images.dtype != np.uint8:
            raise ValueError("expected a uint8 array of shape (N, 28, 28)")
        labels = np.empty(len(images), dtype=np.intp)
        for start in range(0, len(images), 128):
            part = slice(start, start + 128)
            a, b = self._features(np.ascontiguousarray(images[part]))
            sketch = a @ self._sketch_guides
            paired = b @ self._paired_guides
            labels[part] = ((1 - self._weight) * sketch + self._weight * paired).argmax(1)
        return labels

    def __call__(self, image):
        """Return a Python int for one 28 by 28 image."""
        return int(self.predict(np.asarray(image)[None])[0])


_last_model = None


def predict(images, payload):
    """Batch interface compatible with compact.model.predict for 18-byte files."""
    global _last_model
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("expected the 18 raw bytes of the model")
    raw = bytes(payload)
    cached = _last_model
    if cached is None or cached[0] != raw:
        cached = (raw, Classifier(raw))
        _last_model = cached
    return cached[1].predict(images)
