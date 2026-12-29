# γM and ΔM · MNIST in 20 and 29 bytes

**γM** recognizes 95.61% of the MNIST test digits with a 20-byte model file. **ΔM** reaches 96.79% with 29 bytes. Both trade computation at startup for a smaller file.

[How it works](docs/technical.md) · [技術解説（日本語）](docs/technical.ja.md) · [Run the evaluation](#run-the-evaluation) · [Rebuild the demos](demo/README.md)

<p align="center">
  <a href="assets/gamma-m.gif"><img src="assets/gamma-m.gif" width="400" alt="γM classifies a digit as it is drawn. The center grid shows how each region contributes to the prediction."></a>
  <a href="assets/delta-m.gif"><img src="assets/delta-m.gif" width="400" alt="ΔM classifies the same digits, showing its 18 features and the relative score for each digit."></a>
</p>

Watch the first **2**. Both classifiers briefly predict **7**, then switch to **2** as the bottom stroke appears. The pen motion is estimated from still images. Each prediction uses only the ink visible at that step.

| Model | Learned file | MNIST test · 10,000 | Additional QMNIST · 50,000 |
| --- | ---: | ---: | ---: |
| γM · Gamma M | [20 bytes](sketch/model.bin) | 9,561 · **95.61%** | 47,639 · 95.278% |
| ΔM · Delta M | [29 bytes](paired/model.bin) | 9,679 · **96.79%** | 48,261 · 96.522% |

**What counts toward the size?** Every byte of each trained `model.bin`, including the parameters needed to unpack it. Each model requires its own inference code, fixed generators, numerical libraries, generated tables and working memory. Those are outside the byte count.

## What fits in a few bytes?

**γM stores a drawing recipe for each digit.** The classifier turns ten IDs into curves γ(t), draws six variants of each and averages their features. The trainer chooses the curves and their shared encoding together, saving five bytes over ten independent 20-bit IDs.

![Ten synthetic curves reconstructed from the 20-byte file. Each digit label sits above its curve and the decoded ID below.](assets/guides.png)

**ΔM uses changes in handwriting to choose features.** The classifier draws each of 4,096 synthetic curves twice. Differences within each pair help it find 18 features that vary between shapes but stay stable across changes in penmanship. The learned file holds one seed and 18 indices that recover 180 weights.

The [technical guide](docs/technical.md) decodes both files by hand and shows examples where the models disagree.

## Run the evaluation

The evaluation needs Python 3.11, Make and a C11 compiler. Tested on Apple Silicon with macOS. The first run downloads the MNIST test files into `.work/mnist/` and verifies their [SHA-256 digests](data.sha256) and IDX headers.

```sh
git clone https://github.com/KantoYamamoto/gamma-delta-mnist.git
cd gamma-delta-mnist
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make check
```

Expect **9,561** correct predictions for `sketch` (γM) and **9,679** for `paired` (ΔM). The check repeats inference one image at a time in reverse order and compares the full prediction vectors with [recorded hashes](results.json).

| Command | What it checks |
| --- | --- |
| `make external` | Evaluate the additional 50,000 [QMNIST](https://github.com/facebookresearch/qmnist) test images, skipping the first 10,000 reconstructed MNIST examples. |
| `make reference` | Repeat both evaluations with a [separate NumPy/SciPy implementation](verification/reference.py) and verify all 120,000 predictions. |
| `make train` | Refit on the first 50,000 MNIST training images, report validation results on the remaining 10,000, and compare both files byte for byte. |

Retraining can take several minutes. Hardware and numerical libraries can affect the search. All commands cache the required datasets locally.

### Predict one digit

After `make check`, run the following from the repository root with `.venv/bin/python`. Inputs have shape `(N, 28, 28)` and dtype `uint8`, with bright ink on a dark background.

```python
from pathlib import Path
from evaluate import dataset, paired, sketch

images, _ = dataset("t10k")
print(sketch.predict(images[:1], Path("sketch/model.bin").read_bytes()))  # [7]
print(paired.predict(images[:1], Path("paired/model.bin").read_bytes()))  # [7]
```

## Credits

The [32-byte MNIST demo](https://x.com/PrateekVJoshi/status/2137722802421842348) inspired the experiment and visual layout. [λM](https://github.com/Gabfuwak/lambda-m) and [λM in binary](https://github.com/RishTheFish21/lambda-m-binary) informed the work on compact models, stroke features and synthetic handwriting.

[MNIST](https://www.tensorflow.org/datasets/catalog/mnist) by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The GIFs and the three MNIST examples in the guides enlarge and invert the digits. The GIFs also animate estimated pen paths. These adaptations are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See the [dataset terms](https://keras.io/api/datasets/mnist/).
