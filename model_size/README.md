# Minimizing learned model size

[All experiments](../README.md) · [How the models work](technical.md) · [日本語の技術解説](technical.ja.md)

How much information must training save when a separate inference program can reconstruct the rest? Here we count every byte in the learned file. The runtime, libraries, generated tables and working memory are outside that count.

| Learned file | What the runtime reconstructs | MNIST test | Additional QMNIST |
| --- | --- | ---: | ---: |
| [18 B baseline](../accuracy_18b/18B.bin) | Ten curves scored in two feature spaces | 95.48% | 94.968% |
| [20 B γM](sketch/model.bin) | Ten curves and a measure of shape similarity | 95.61% | 95.278% |
| [29 B ΔM](paired/model.bin) | Eighteen rows of ten classification weights | 96.79% | 96.522% |

The [18-byte baseline](../accuracy_18b/technical.md) is the smallest learned file here. Its [NumPy implementation](../accuracy_18b/model.py) has its own [evaluation instructions](../accuracy_18b/README.md). This directory includes the inference and training code for [γM](sketch/) and [ΔM](paired/).

## Run γM and ΔM

Run these commands from the repository root with Python 3.11, Make and a C11 compiler.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make check
```

The first run builds the C feature extractors and caches the [verified data](../data.sha256) in `.work/mnist/`. Expect **9,561** and **9,679** correct answers on 10,000 test images. The [evaluator](evaluate.py) repeats predictions individually in reverse order and compares their hashes with [results.json](../results.json).

| From the repository root | What it checks |
| --- | --- |
| `make external` | Adds 50,000 QMNIST test images after skipping the reconstructed MNIST examples. |
| `make reference` | Checks all 120,000 predictions with a [separate NumPy and SciPy implementation](verification/reference.py). |
| `make train` | Retrains both models and compares the files byte for byte. Numerical libraries and hardware can affect the search. |

See the [worked example](technical.md#evaluation-and-limits) to compare the models on three test digits.
