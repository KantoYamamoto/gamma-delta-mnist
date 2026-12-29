"""Score the same 18-byte curve IDs with sloped and width-adjusted guides."""
import numpy as np

from .model import Classifier, decode, draw


def _reshape_guides(images, slope, width):
    """Vary the nib width and apply a small rotation with uniform scaling."""
    ink = images.astype(np.float32)
    if width:
        padded = np.pad(ink, ((0, 0), (1, 1), (1, 1)))
        neighbors = np.stack([ink, padded[:, 1:-1, :-2], padded[:, 1:-1, 2:],
                              padded[:, :-2, 1:-1], padded[:, 2:, 1:-1]])
        extreme = neighbors.max(0) if width > 0 else neighbors.min(0)
        ink += (extreme - ink) * abs(width)

    # Inverse sampling matrix [[1, slope], [-slope, 1]] about the center.
    y, x = np.indices((28, 28), dtype=np.float32) - 13.5
    u, v = x + y*slope + 13.5, y - x*slope + 13.5
    left, top = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = (u - left).astype(np.float32), (v - top).astype(np.float32)
    padded = np.pad(ink, ((0, 0), (1, 1), (1, 1)))

    def pixel(dx, dy):
        return padded[:, (top + 1 + dy).clip(0, 29), (left + 1 + dx).clip(0, 29)]

    upper = (1 - a)*pixel(0, 0) + a*pixel(1, 0)
    lower = (1 - a)*pixel(0, 1) + a*pixel(1, 1)
    return np.rint((1 - b)*upper + b*lower).clip(0, 255).astype(np.uint8)


class TransformedClassifier(Classifier):
    """Extract input features once, reusing the 13 guide sets built at startup."""

    def __init__(self, payload):
        super().__init__(payload)
        images = draw(decode(payload)[0])
        sketch, paired = [self._sketch_guides], [self._paired_guides]
        for slope in (-.12, .12, -.22, .22):
            for width in (-.6, 0, .6):
                a, b = self._features(_reshape_guides(images, slope, width), guides=True)
                sketch.append(a.T)
                paired.append(b.T)
        self._views = (np.stack(sketch), np.stack(paired))

    def predict(self, images):
        images = np.asarray(images)
        if images.ndim != 3 or images.shape[1:] != (28, 28) or images.dtype != np.uint8:
            raise ValueError("expected a uint8 array of shape (N, 28, 28)")
        labels = np.empty(len(images), dtype=np.intp)
        sketch, paired = self._views
        for start in range(0, len(images), 128):
            part = slice(start, start + 128)
            a, b = self._features(np.ascontiguousarray(images[part]))
            scores = (1 - self._weight)*(a @ sketch) + self._weight*(b @ paired)
            # Each class gets equal credit for the original and best matching views.
            labels[part] = (scores[0] + scores.max(0)).argmax(1)
        return labels
