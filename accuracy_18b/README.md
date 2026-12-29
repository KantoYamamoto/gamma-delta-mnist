# Accuracy at 18 bytes

[MNIST Lab](../README.md) · [How the model works](technical.md) · [日本語の技術解説](technical.ja.md)

Both classifiers use [the same 18 bytes](18B.bin) to draw ten reference digits. The [original classifier](model.py) is on the left. The [transformed version](transformed.py) on the right varies the angle and stroke width.

<p align="center">
  <a href="../assets/numpy18.gif"><img src="../assets/numpy18.gif" width="48%" alt="Original 18-byte guides. The grid shows how 25 regions contribute to each prediction."></a>
  <a href="../assets/transformed18.gif"><img src="../assets/transformed18.gif" width="48%" alt="Transformed 18-byte guides. Rotated and width-adjusted references score the same strokes."></a>
</p>

| Scoring method | MNIST test | Additional QMNIST | Inference source |
| --- | ---: | ---: | ---: |
| [Original guides](model.py) | 95.48% | 94.968% | 17,517 B |
| [Transformed guides](transformed.py) | **95.72%** | **95.348%** | 20,149 B |

## Transformed guides

Four rotations and three stroke widths give twelve variations. For each digit, the classifier adds the original score to the best score across all thirteen views. It extracts the input features once.

This corrected 74 mistakes and introduced 50 on MNIST. On the 50,000 additional QMNIST images it corrected 407 and introduced 217. [How we chose the transformations](technical.md#varying-the-guides) · [日本語の実験記録](technical.ja.md#手本の変形)

## Run from the repository root

Follow the [setup](../README.md#setup) to install NumPy and run the [offline example](example.py). It prints `Single image 1` and `Batch [1 7 0]`.

For transformed guides, initialize once and reuse the classifier. Supply a 28 × 28 `uint8` array `X` with bright strokes on black.

```python
from pathlib import Path
from accuracy_18b.transformed import TransformedClassifier

model = TransformedClassifier(Path("accuracy_18b/18B.bin").read_bytes())
digit = model(X)
```

## Verify the predictions

```sh
.venv/bin/python -m accuracy_18b.verify --extra
.venv/bin/python -m accuracy_18b.verify --transformed --extra
```

Both commands check [prediction hashes](../results.json) and repeat MNIST one image at a time in reverse order. Omit `--extra` for MNIST alone or replace it with `--all` to include the 60,000 training images.

Use `.venv/bin/python -m accuracy_18b.verify_transformed` for a training-only comparison. We [froze the transformed classifier](https://github.com/KantoYamamoto/mnist-lab/commit/7768d00530af2c731e387818572705bcd6f41182) before testing it. The original curve search is not included.
