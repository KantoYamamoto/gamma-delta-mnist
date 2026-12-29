"""Run the verified models on the visible ink at every stage of the animation."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from accuracy_18b import model as numpy18
from accuracy_18b import transformed
from mnist_data import ROOT, dataset
from model_size.paired import model as paired
from model_size.sketch import model as sketch

OUT = ROOT / '.work' / 'demo'
FPS = 20
FRAMES = 350
DRAW = 14

# Each record is (first frame, MNIST test index, approximate pen paths).
# Positions are in the coordinate system of the original 28 x 28 images.
# MNIST has no timestamps or pen trajectories. The paths control only when
# the real pixels appear and never enter the score calculation.
WRITING = [
    (9, 1, [[(8.6,7.7),(10,5.8),(13.5,4.3),(16.5,5.2),(16.8,7.3),
             (14.3,11.4),(10,17),(9.3,20.5),(14,21.4),(20,20.9),(26,20.1)]]),
    (39, 2, [[(17.6,4.4),(16.4,8.4),(14.3,14),(12.8,18.9),(11.6,23.6)]]),
    (67, 11, [[(13.2,3.7),(10.8,6.2),(9.2,10.6),(8.1,16.1),(8.7,20.4),
               (11.8,21.8),(16.5,20.8),(20.4,18.4),(22.1,14.3),(21.2,11.4),
               (18.9,10.9),(15.5,12.4),(12.4,15.6),(14.8,18.6)]]),
    (105, 3, [[(14.2,5.2),(12.7,8.4),(9.4,11.4),(8.4,17),(9.8,20.7),
               (12.7,21.4),(17,19.3),(20.5,15.7),(20,12.3),(16.6,9),
               (13.6,8.5),(10.1,11)]]),
    (131, 61, [[(11.2,11.5),(14.1,14.7),(16.2,18.6),(14.2,20.1),
                (9.5,20.6),(5.8,19.1),(8.5,17.5),(15.1,14.9),(20.8,11.9),
                (22.4,8.9),(20.6,7.3),(15.8,6.6),(12.1,7.7),(10.9,10.9),(13,14)]]),
    (173, 30, [[(8.2,8.9),(10.3,7.6),(14.4,7.4),(16.2,9.1),(14.6,11),
                (12,12.9),(15.4,13.9),(18.4,16.2),(17.4,19.2),(14.2,21.8),
                (9.1,24.4)]]),
    (205, 8, [[(24.6,5.9),(18.4,6.6),(13.4,7.9)],
              [(10.2,8.9),(7.7,11.6),(6.3,14.5),(8.6,16.4),(13,17.2),
               (17.4,17.9),(18.1,20),(15,21.7),(13,19.2),(11,17.7)]]),
    (241, 7, [[(16.2,12.2),(14.9,14.3),(11.2,15.8),(9.4,13.4),(10.6,10),
               (13.3,7.6),(15.5,10.7),(16.9,14.7),(19.4,19.8),(22.6,25.5)]]),
    (285, 4, [[(11.4,5.6),(10.3,9.4),(7.6,13.2),(7.8,16.6),(10.2,17.5),(17.6,17.2)],
              [(20.1,6.2),(20.2,9.4),(18.6,13.4),(17.4,18.5),(16.8,24.1)]]),
    (319, 0, [[(6.8,8.4),(10.3,8.6),(15.6,9.2),(20.3,9.3),(19.1,12.2),
               (16.5,16.8),(13.3,21.6),(11.8,26.3)]])
]


def reveal(original, strokes):
    # Arc length makes the pen speed independent of the spacing of the knots.
    samples = []
    for stroke in strokes:
        pts = np.asarray(stroke)
        distance = np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
        f = PchipInterpolator(distance, pts)
        samples.append(f(np.linspace(0, distance[-1], round(distance[-1]*10))))
    path = np.vstack(samples)
    y, x = np.nonzero(original)
    points = np.column_stack([x+.5,y+.5])
    squared = ((points[:, None] - path)**2).sum(axis=2)
    # Assign each ink pixel to its first close pass, including at crossings.
    close = squared <= squared.min(1, keepdims=True) + 1.15
    arrival = np.argmax(close, axis=1)
    for step in range(1, DRAW+1):
        end = round((len(path)-1)*step/DRAW)
        alpha = np.clip((end-arrival+7)/7, 0, 1)
        img = np.zeros_like(original)
        img[y,x] = np.rint(original[y,x]*alpha).astype('u1')
        tip = path[end].round(3).tolist() if step < DRAW else None
        yield img, tip
    np.testing.assert_array_equal(img, original)


def sequence(images):
    # Start and end on the same completed digit for a seamless loop.
    stages = [(images[0],None)]
    timeline = [0]*FRAMES
    for first, index, strokes in WRITING:
        offset = len(stages)
        stages.extend(reveal(images[index],strokes))
        for frame in range(first, FRAMES):
            timeline[frame] = offset + min(frame-first, DRAW-1)
    np.testing.assert_array_equal(stages[-1][0],stages[0][0])
    return np.stack([s[0] for s in stages]), [s[1] for s in stages], timeline


def curve_scores(model, frames):
    """Map the two winning cosine scores back to the 25 input regions."""
    x = numpy18.sketch_features(frames) - model._sketch_center
    y = numpy18.paired_features(frames) - model._paired_center

    def project(features, axes, guides):
        projected = features @ axes
        norm = np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-6)
        return (projected / norm) @ guides, norm

    if isinstance(model, transformed.TransformedClassifier):
        sketch_guides, paired_guides = model._views
    else:
        sketch_guides = model._sketch_guides[None]
        paired_guides = model._paired_guides[None]
    a, norm_a = project(x, model._sketch_axes, sketch_guides)
    b, norm_b = project(y, model._paired_axes, paired_guides)
    weight = model._weight
    views = (1 - weight) * a + weight * b
    scores = views[0] if len(views) == 1 else views[0] + views.max(0)
    winners = scores.argmax(1)

    # Both descriptors use the same view, selected by their combined score.
    # If the original wins, the transformed classifier credits it twice.
    best = views[:, np.arange(len(frames)), winners].argmax(0)

    def winning_guides(guides):
        original = guides[0][:, winners]
        if len(guides) == 1:
            return original
        return original + guides[best, :, winners].T

    # The two descriptors flatten their regions in different orders.
    first = x * (model._sketch_axes @ winning_guides(sketch_guides)).T / norm_a
    second = y * (model._paired_axes @ winning_guides(paired_guides)).T / norm_b
    shape = first.reshape(-1, 10, 25).sum(1)
    paired_grid = second[:, :150].reshape(-1, 25, 6).sum(2)
    paired_grid += second[:, 150:].reshape(-1, 25, 9).sum(2)
    tiles = (1 - weight) * shape + weight * paired_grid
    np.testing.assert_allclose(tiles.sum(1), scores.max(1), rtol=1e-5, atol=1e-6)
    return scores, tiles


def run_model(name, model, images, labels, frames):
    curve_model = name in ('numpy18', 'transformed18')
    filename = '18B.bin' if curve_model else 'model.bin'
    weights = Path(model.__file__).with_name(filename).read_bytes()
    results = json.loads((ROOT / 'results.json').read_text())['t10k'][name]
    if curve_model:
        cls = numpy18.Classifier if name == 'numpy18' else transformed.TransformedClassifier
        classifier = cls(weights)
        predict = classifier.predict
    else:
        def predict(batch):
            return model.predict(batch, weights)

    full = predict(images).astype('u1')
    correct = int((full == labels).sum())
    if (weights.hex() != results['hex'] or len(weights) != results['bytes'] or
            correct != results['correct'] or
            hashlib.sha256(full.tobytes()).hexdigest() != results['predictions_sha256']):
        raise ValueError(f'Full test set mismatch for {name}')
    if curve_model:
        logits, tiles = curve_scores(classifier, frames)
    elif name == 'sketch':
        center, matrix = sketch.classifier(weights)
        features = sketch.describe(frames) - center
        logits = features @ matrix
        # Spatial evidence for the winning digit. Each tile is the sum of
        # the 10 signed channel contributions for that region of the 5x5 grid.
        selected = matrix[:,logits.argmax(1)].T
        tiles = (features * selected).reshape(-1,10,25).sum(axis=1)
        np.testing.assert_allclose(tiles.sum(1),logits.max(1),rtol=1e-5,atol=1e-6)
    else:
        tiles = paired.project(frames,18)
        logits = tiles @ paired.unpack(weights)
    predictions = predict(frames)
    np.testing.assert_array_equal(predictions,logits.argmax(1))
    for n, (_, index, _) in enumerate(WRITING):
        if predictions[(n+1)*DRAW] != full[index]:
            raise ValueError('Unexpected change at the end of a stroke')
    # Scores are relative within each frame, not class probabilities.
    bars = (logits-logits.min(axis=1,keepdims=True))/np.ptp(logits,axis=1,keepdims=True)
    intensity = np.clip(tiles/np.quantile(abs(tiles),.94),-1,1)
    symbol = {'numpy18': 'NumPy', 'transformed18': 'Transformed guides',
              'sketch': 'γM', 'paired': 'ΔM'}[name]
    return dict(name=name, symbol=symbol,
                size=len(weights), hex=weights.hex(), correct=correct,
                total=len(labels), bars=bars.astype(float).round(6).tolist(),
                prediction=predictions.tolist(), tiles=intensity.astype(float).round(6).tolist())


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    original, targets = dataset('t10k')
    frames, tips, order = sequence(original)
    common = dict(fps=FPS, order=order, pen=tips,
                  pixels=[base64.b64encode(img.tobytes()).decode() for img in frames])
    for name, model in [('numpy18', numpy18), ('transformed18', transformed),
                        ('sketch', sketch), ('paired', paired)]:
        data = run_model(name,model,original,targets,frames)
        print(name, data['correct'], data['hex'])
        print(' '.join(''.join(map(str, data['prediction'][1+i*DRAW:1+(i+1)*DRAW])) for i in range(10)))
        (OUT / (name+'.json')).write_text(json.dumps({**common, **data},separators=(',',':')))
