# Minimizing learned model size

[All experiments](../README.md) · [How the models work](technical.md) · [日本語の技術解説](technical.ja.md)

If the recipient already has the inference code, [γM](sketch/) needs just ten curve IDs. [ΔM](paired/) uses a seed and eighteen indices into a table of weights.

<p align="center">
  <a href="../assets/gamma-m.gif"><img src="../assets/gamma-m.gif" width="48%" alt="Gamma M uses 20 bytes to reconstruct ten curves. The grid shows regional contributions."></a>
  <a href="../assets/delta-m.gif"><img src="../assets/delta-m.gif" width="48%" alt="Delta M uses 29 bytes to recover weights for 18 features. Both models see the same input."></a>
</p>

## Counting bytes

The [size comparison](../README.md#learned-model-files) lists each binary file on its own and with the matching source, including comments and helpers. The totals exclude libraries, compiled binaries, training code and working memory.

| Learned file | Inference source | Source bytes |
| --- | --- | ---: |
| [18 B · original guides](../accuracy_18b/18B.bin) | [NumPy classifier](../accuracy_18b/model.py) | 17,517 |
| [18 B · transformed guides](../accuracy_18b/18B.bin) | Same classifier plus [guide transformations](../accuracy_18b/transformed.py) | 20,149 |
| [20 B · γM](sketch/model.bin) | [Python](sketch/model.py) and [C rasterizer](sketch/raster.c) | 9,746 |
| [29 B · ΔM](paired/model.bin) | [Python](paired/model.py) and [C feature extractor](paired/shapes.c) | 7,783 |

<details>
<summary>Compare the 18 B models · Original and transformed guides</summary>

<p align="center">
  <a href="../assets/numpy18.gif"><img src="../assets/numpy18.gif" width="48%" alt="Original 18-byte guides. The grid shows how 25 regions contribute to each prediction."></a>
  <a href="../assets/transformed18.gif"><img src="../assets/transformed18.gif" width="48%" alt="Transformed 18-byte guides. Rotated and width-adjusted references score the same strokes."></a>
</p>

</details>

For example, **one bit** in the 18 B file selects between [two scoring profiles defined in Python](../accuracy_18b/model.py#L11-L32). [Cranmer’s 154-byte classifier](https://x.com/MilesCranmer/status/2137236204248764563) includes the scoring rule in its byte count.

<details>
<summary>Check file and source sizes from the repository root</summary>

```sh
wc -c accuracy_18b/18B.bin accuracy_18b/model.py
wc -c accuracy_18b/18B.bin accuracy_18b/model.py accuracy_18b/transformed.py
wc -c model_size/sketch/model.bin model_size/sketch/model.py model_size/sketch/raster.c
wc -c model_size/paired/model.bin model_size/paired/model.py model_size/paired/shapes.c
```

</details>

## Run γM and ΔM

Run from the repository root with Python 3.11, Make and a C11 compiler. The requirements include NumPy and SciPy. [The 18 B models](../accuracy_18b/) use NumPy alone.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make check
```

The first run builds the C feature extractors and caches the [verified data](../data.sha256) in `.work/mnist/`. The [evaluator](evaluate.py) repeats predictions individually in reverse order and compares their hashes with [results.json](../results.json).

| From the repository root | What it checks |
| --- | --- |
| `make external` | Adds 50,000 QMNIST test images after skipping the reconstructed MNIST examples. |
| `make reference` | Checks all 120,000 predictions with a [separate NumPy and SciPy implementation](verification/reference.py). |
| `make train` | Retrains both models and compares the files byte for byte. Numerical libraries and hardware can affect the search. |

See the [worked example](technical.md#evaluation-and-limits) to compare the models on three test digits.
