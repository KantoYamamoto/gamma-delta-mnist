# Accuracy at 18 bytes

[MNIST Lab](../README.md) · [How the model works](technical.md) · [日本語の技術解説](technical.ja.md)

The [same 18 bytes](18B.bin) now reach **95.72%** on the official MNIST test. Both versions decode ten curve IDs in [Python and NumPy](model.py). The [new version](transformed.py) also compares the input with drawings that vary in angle and stroke width.

| Scoring method | MNIST test | Additional QMNIST | Inference source |
| --- | ---: | ---: | ---: |
| Original guides | 9,548 / 10,000 · 95.48% | 47,484 / 50,000 · 94.968% | 17,517 B |
| Transformed guides | **9,572 / 10,000 · 95.72%** | **47,674 / 50,000 · 95.348%** | 20,149 B |

The change corrected 74 MNIST mistakes and introduced 50. On the 50,000 additional QMNIST images it corrected 407 and introduced 217. The original model file, baseline classifier and animation remain unchanged.

## Transformed guides

The [extra 2,632 bytes](transformed.py) create twelve sets of references at startup using four rotations with a small change in scale and three stroke widths. The classifier extracts features from the input once. Each digit gets the sum of its original score and its best score across all thirteen sets. See the [calculation and selection protocol](technical.md#varying-the-guides) and [日本語の実験記録](technical.ja.md#手本の変形).

This track counts the learned file. The inference code defines the transformations and scoring rule. Including both Python files and the payload costs **20,167 bytes**, compared with 17,535 for the original. The [complete program experiments](../total_size/) include inference in their size limit.

## Run from the repository root

Use Python 3.11. The example creates three images locally and prints the predictions for a single image and a batch.

```sh
python -m pip install -r accuracy_18b/requirements.txt
python -m accuracy_18b.example
python -m accuracy_18b.verify
python -m accuracy_18b.verify --transformed --extra
```

To use the new version with a single `uint8` image named `X` of shape `(28, 28)`, keep the initialized classifier for subsequent images.

```python
from pathlib import Path
from accuracy_18b.transformed import TransformedClassifier

model = TransformedClassifier(Path("accuracy_18b/18B.bin").read_bytes())
digit = model(X)
```

The verifier checks the learned bytes and compares the entire sequence of predictions against [the recorded digests](../results.json). It also repeats the official test one image at a time in reverse order.

- Pass `--transformed` to use the new classifier. The default runs the original.
- Add `--extra` to check 50,000 additional QMNIST images.
- Add `--all` to check both test sets and the 60,000 training images against the saved predictions for the chosen classifier.

Use `python -m accuracy_18b.verify_transformed` to compare both on the training split without accessing test images. The original curve search is not included. The [new classifier was frozen](https://github.com/KantoYamamoto/mnist-lab/commit/7768d00530af2c731e387818572705bcd6f41182) before evaluating it on MNIST test or QMNIST.
