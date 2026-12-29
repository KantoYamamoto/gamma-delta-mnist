# Accuracy at 18 bytes

[MNIST Lab](../README.md) · [How the model works](technical.md) · [日本語の技術解説](technical.ja.md)

How accurately can we classify digits when the learned file must fit in **exactly 18 bytes**? This directory contains the current baseline. It stores ten curve IDs in [18B.bin](18B.bin) and uses [Python and NumPy](model.py) to reconstruct and compare the curves.

| Baseline | MNIST test | Additional QMNIST | Inference source |
| --- | ---: | ---: | ---: |
| NumPy curves | 9,548 / 10,000 · 95.48% | 47,484 / 50,000 · 94.968% | 17,517 B |

The same file also serves as the smallest example in the [model-size comparison](../model_size/). This track holds its size constant and measures accuracy. The [total-size experiments](../total_size/) include the inference algorithm in their byte count.

## Run from the repository root

Use Python 3.11. The example creates three images locally and prints the predictions for a single image and a batch.

```sh
python -m pip install -r accuracy_18b/requirements.txt
python -m accuracy_18b.example
python -m accuracy_18b.verify
```

The verifier checks the learned bytes and compares the entire sequence of predictions against [the recorded digests](../results.json). It also repeats the official test one image at a time in reverse order.

- Add `--extra` to check 50,000 additional QMNIST images.
- Add `--all` to check both test sets and the 60,000 training images for compatibility with the original implementation.

Use the training split to develop future variants. Report their validation scores separately from the official test scores. This baseline includes inference and verification. The original curve search is not included.
