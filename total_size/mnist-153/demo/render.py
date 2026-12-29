"""Render a complete program on ten MNIST training images for the README.

Run from total_size/mnist-153/ with Python, NumPy and Pillow. Only the renderer
uses Pillow. The input to every inference is a single uint8 array.
"""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "consensus": ("consensus.py", "Consensus"),
    "tabu140": ("compact/tabu140.py", "Fourier + tabu search"),
    "mnist147": ("../standalone/mnist147.py", "Integer powers"),
    "mnist149": ("../standalone/mnist149.py", "Add the input image"),
    "pda": ("mimo/candidate_covariance.py", "MIMO detection"),
    "refocus": ("mimo/trial_refocus.py", "Partial refit"),
    "tvq140": ("tvq/tvq140.py", "TVQ + search"),
    "tvq153": ("tvq/tvq153.py", "TVQ + search"),
}
INK, GRAY, VIOLET = "#191725", "#626173", "#6531dc"
PALE, LINE, ERROR = "#c4b3ef", "#dedce8", "#bb3b1d"
STEPS = 18

# The first example of each digit in the last 10,000 training images.
# Each list sketches an approximate pen path in image coordinates. MNIST
# supplies no pen order. These paths affect timing alone, never the model.
STROKES = {
    7: [[(8.6,14),(10,10.5),(12,8.7),(15,8.5),(17,11),(16.5,16),
         (15,21),(13,26.5)]],
    2: [[(11,7.5),(12,3.5),(15,5.5),(17,9.5),(17,16),(15,19.8),(11,21),
         (9,20),(9,17),(11,15.8),(15,16),(19,18),(23,21.3)]],
    1: [[(12.6,4),(14,9),(14.5,15.2),(16.5,22)]],
    6: [[(16.5,2.5),(13,6.3),(10.8,10.5),(9.4,16),(9.4,20.5),(13,20.6),
         (18.3,18.6),(21,16.5),(20,14.5),(17.5,15),(15.4,18.2),(15.3,20)]],
    0: [[(11.8,16),(13.8,8.3),(16,5.4),(19,8),(21,13),(21,18.5),(19,21.6),
         (15,23),(10.5,21.7),(8.6,17.6),(8.5,12.4),(9.7,8),(12,6.1),(15,6.3)]],
    8: [[(16,14),(18.7,10),(19.3,7.4),(16,6),(12.8,6.2),(10.1,8.4),
         (10,11),(13,14),(17,18),(19,22),(17.5,24),(13,24),(12,22.5),
         (12.5,19),(14,15.5),(16.8,12)]],
    3: [[(10.4,6),(12.4,5.4),(16.4,6.4),(18,8.4),(16.1,11),
         (11.8,14.4),(15.4,16.1),(18,18.2),(17.5,20.8),(13,21.8),(9,22)]],
    5: [[(25,7.6),(20,8.6),(14,11.6),(9,13.5)],
        [(8.5,10.4),(9.1,15.4),(11,17.3),(14.5,20),(14.9,22),(11,23.6),(7,25)]],
    9: [[(18,13),(15,9),(12.2,8.2),(9.1,10.3),(8.4,13.8),(9.7,16.6),
         (14.3,17.4),(17,15.4),(17.3,11.2),(17,18),(17.7,26.7)]],
    4: [[(11.6,6),(10.4,11.7),(9.9,17.8),(17.3,18.1)],
        [(15.3,5.6),(15.6,11.6),(16.6,18.3),(17.4,24.7)]],
}


def trace(image, strokes):
    paths = []
    for stroke in strokes:
        coords = np.asarray(stroke)
        distance = np.r_[0, np.linalg.norm(np.diff(coords, axis=0), axis=1).cumsum()]
        samples = np.linspace(0, distance[-1], round(10*distance[-1]))
        paths.append(np.stack([np.interp(samples, distance, v) for v in coords.T], axis=1))
    path = np.vstack(paths)
    y, x = np.nonzero(image)
    dist = ((np.c_[x+.5, y+.5][:, None] - path)**2).sum(axis=2)
    arrival = np.argmax(dist <= dist.min(1, keepdims=True) + 1.1, axis=1)
    for t in range(1, STEPS+1):
        n = round((len(path)-1)*t/STEPS)
        frame = np.zeros_like(image)
        frame[y, x] = np.rint(image[y, x]*np.clip((n-arrival+9)/9, 0, 1))
        yield frame, path[n] if t < STEPS else None
    np.testing.assert_array_equal(frame, image)


class Classifier:
    """Run the actual source and independently reconstruct its display values."""

    def __init__(self, name):
        filename, self.title = MODELS[name]
        source = (ROOT / filename).read_bytes()
        self.size = len(source)
        if not all(32 <= v <= 126 for v in source) or np.dtype(int).itemsize != 8:
            raise ValueError("Expected printable source and 64-bit NumPy integers")
        quote = chr(source.split(b"[*b", 1)[1][0])
        prefix, symbols, suffix = source.decode("ascii").split(quote)
        self.lines = (prefix + quote, symbols, quote + suffix)
        codes = np.array(list(symbols.encode("ascii")))
        self.split = "test set"
        if name.startswith("tvq"):
            # These experiments were scored only on the training holdout.
            records = json.loads((ROOT / f"tvq/results{self.size}.json").read_text())
            selected, = [r for r in records if r["method"] == "tvq+search" and r.get("selected")]
            base = ROOT / MODELS["tabu140" if self.size == 140 else "consensus"][0]
            template = base.read_bytes().split(b"'")
            if source != b"'".join([template[0], selected["letters"].encode(), template[2]]):
                raise ValueError("TVQ source does not match the selected training run")
            self.correct = selected["holdout"]
            self.split = "training holdout"
        else:
            record = json.loads((ROOT.parents[1] / "results.json").read_text())["t10k"][name]
            if hashlib.sha256(source).hexdigest() != record["source_sha256"]:
                raise ValueError(f"Source digest mismatch for {name}")
            self.correct = record["correct"]
        self.program = compile(source, filename, "exec")
        if self.size == 140:
            self.weights = np.arange(3, 13)[:, None]**4 % codes
        elif self.size in (147, 149):
            self.weights = codes**np.arange(11, 21)[:, None]
        else:
            self.weights = 47**np.arange(6, 16)[:, None] % codes

    def classify(self, frame):
        scope = {"X": frame.copy()}
        exec(self.program, scope)
        prediction = int(scope["p"])
        maps = frame * np.gradient(np.gradient(frame))
        if self.size == 140:
            # NumPy compares complex scores by real part first. Normalize
            # the forward FFT for display only. It has eight frequency bins.
            coeff = np.fft.fftn(maps).T[:2, :4].flatten()
            scores = self.weights @ coeff
            features = coeff.real / maps.size
        else:
            if self.size == 149:
                maps += frame
            elif self.size == 153:
                maps += 475
            features = np.fft.irfftn(maps).T[:3, :3].flatten()
            scores = -(self.weights @ features)
        if not np.isfinite(scores).all() or np.argmax(scores) != prediction:
            raise ValueError("Displayed scores disagree with program")
        values = scores.real
        relative = (values - values.min()) / max(np.ptp(values), 1e-8)
        return prediction, features, relative


@lru_cache(maxsize=None)
def face(size, style):
    mac = Path("/System/Library/Fonts")
    if style == "mono":
        choices = [(mac / "Menlo.ttc", 1), ("DejaVuSansMono-Bold.ttf", 0)]
    else:
        bold = style == "bold"
        choices = [(mac / "HelveticaNeue.ttc", int(bold)),
                   ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", 0)]
    for path, index in choices:
        try:
            return ImageFont.truetype(str(path), size, index=index)
        except OSError:
            continue
    raise OSError("Install Helvetica Neue and Menlo, or the DejaVu fonts.")


def paint(model, frame, tip, actual):
    prediction, features, values = model.classify(frame)
    active = ERROR if tip is None and prediction != actual else VIOLET
    canvas = Image.new("RGB", (1000, 842), "white")
    d = ImageDraw.Draw(canvas)

    def text(x, y, value, size, color=INK, style="bold", align="m"):
        font = face(size, style)
        left, top, right, bottom = font.getbbox(value)
        x -= {"m": (left+right)/2, "l": left, "r": right}[align]
        d.text((round(x), round(y-(top+bottom)/2)), value, fill=color, font=font)
        return x+right

    def arrow(x):
        d.line((x, 255, x+36, 255), fill="#9794a8", width=4)
        d.line((x+25, 243, x+37, 255, x+25, 267), fill="#9794a8", width=4)

    end = text(43, 42, "MNIST in", 48, align="l")
    text(end+15, 46, f"{model.size} bytes", 48, VIOLET, align="l")
    text(45, 91, model.title, 25, GRAY, align="l")
    text(957, 44, f"{model.correct / 100:.2f}%", 46, align="r")
    text(957, 90, f"{model.correct:,} / 10,000 on the {model.split}", 21, GRAY, "normal", "r")
    d.line((44, 117, 956, 117), fill=LINE, width=2)
    d.rounded_rectangle((44, 135, 284, 375), radius=15, outline=LINE, width=2)
    for y, x in zip(*np.nonzero(frame)):
        gray = 255-int(frame[y, x])
        d.rectangle((52+8*x, 143+8*y, 59+8*x, 150+8*y), fill=(gray,)*3)
    if tip is not None:
        x, y = (52, 143)+8*tip
        d.ellipse((x-9, y-9, x+9, y+9), fill=VIOLET, outline="white", width=2)
    arrow(309)
    arrow(733)
    # Each frequency has six channels. A symmetric nonlinear
    # display scale keeps small coefficients visible alongside the DC term.
    levels = np.arcsinh(features / 30)
    levels /= max(1, abs(levels).max())
    for j, v in enumerate(levels):
        col, row = divmod(j, 6)
        x = 383 + 36*col + (9 - len(features)//6)*18
        y = 149 + 36*row
        base = np.array([237, 235, 244])
        end = np.array([96, 35, 221] if v >= 0 else [35, 48, 76])
        color = tuple(np.rint(base + abs(v)**.72*(end-base)).astype(int))
        d.rounded_rectangle((x, y, x+30, y+30), radius=5, fill=color)
    text(874, 252, str(prediction), 192, active)
    text(164, 406, "28 × 28 input", 26)
    text(542, 406, f"{len(features)} features", 26)
    text(874, 406, "Prediction", 26)

    text(44, 463, "Relative scores", 24, align="l")
    if tip is None:
        label = f"Label {actual}   /   Predicted {prediction}"
    else:
        label = "Drawing…"
    text(956, 463, label, 23, active if tip is None else GRAY, align="r")
    for k, value in enumerate(values):
        x = 89 + k*91.3
        height = 6 + round(72*value)
        won = k == prediction
        d.rounded_rectangle((x-31, 566-height, x+31, 566), radius=5, fill=active if won else PALE)
        text(x, 592, str(k), 25, active if won else GRAY)

    d.rounded_rectangle((28, 628, 972, 821), radius=17, fill="#f6f5fb")
    text(52, 662, "Full Python source", 25, align="l")
    text(949, 662, f"{len(features)} learned characters", 23, VIOLET, align="r")
    for j, line in enumerate(model.lines):
        text(52, 710+38*j, line, 25, VIOLET if j == 1 else INK, "mono", "l")
    return canvas


def shared_palette():
    """Keep all fixed text and the white background identical across frames."""
    colors = []
    for start, end, steps in [
        ("#ffffff", "#000000", 48), ("#ffffff", INK, 24),
        ("#ffffff", GRAY, 14), ("#ffffff", VIOLET, 32),
        ("#ffffff", ERROR, 24), ("#f6f5fb", VIOLET, 22),
        ("#f6f5fb", INK, 22), ("#edebf4", "#6023dd", 32),
        ("#edebf4", "#23304c", 32),
    ]:
        for rgb in np.linspace(ImageColor.getrgb(start), ImageColor.getrgb(end), steps):
            colors.extend(np.rint(rgb).astype(int).tolist())
    for color in [LINE, PALE, "#9794a8"]:
        colors.extend(ImageColor.getrgb(color))
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors + [255]*(768-len(colors)))
    return palette


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--model", choices=MODELS, default="consensus")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model = Classifier(args.model)
    output = args.output or ROOT / "assets" / f"{args.model}.gif"
    images = np.fromfile(args.data / "train-images-idx3-ubyte", "B",
                         offset=16+50000*784).reshape(10000, 28, 28)
    labels = np.fromfile(args.data / "train-labels-idx1-ubyte", "B", offset=8+50000)
    frames, times = [], []
    palette = shared_palette()
    for digit, strokes in STROKES.items():
        i = np.flatnonzero(labels == digit)[0]
        for frame, tip in trace(images[i], strokes):
            visual = paint(model, frame, tip, digit)
            frames.append(visual.quantize(palette=palette, dither=Image.Dither.NONE))
            times.append(60 if tip is not None else 940)
        print(f"Training image {50000+i}, label {digit}, prediction {model.classify(frame)[0]}")
    # Rotate the loop to start with a complete example and hold it for readability.
    frames = frames[STEPS-1:] + frames[:STEPS-1]
    times = times[STEPS-1:] + times[:STEPS-1]
    frames[0].save(output, save_all=True, append_images=frames[1:],
                   duration=times, loop=0, optimize=True, disposal=1)


if __name__ == "__main__":
    main()
