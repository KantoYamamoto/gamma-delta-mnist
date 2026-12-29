# MNIST byte golf

This repository measures two sizes for handwritten digit classifiers. The [complete programs](standalone/) count every byte of Python needed to predict a digit. The [binary models](#learned-model-files) count the learned data used by a separate inference program.

## Complete Python programs

| Python source | MNIST test · 10,000 | Additional QMNIST · 50,000 |
| --- | ---: | ---: |
| [147 bytes](standalone/mnist147.py) | 9,508 · **95.08%** | 47,147 · 94.294% |
| [149 bytes](standalone/mnist149.py) | 9,521 · **95.21%** | 47,227 · 94.454% |

Both programs include the NumPy import, all 54 weight bytes and the complete prediction logic. Each changes one weight byte relative to its [published counterpart](https://github.com/ajanraj/mnist/tree/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/src/mnist/programs). The final search used MNIST training images only. The prior training history of the shared weights remains unverified.

[Rules, sources and reproduction](standalone/README.md) · [ルールの確認と追試（日本語）](standalone/README.ja.md)

## Learned model files

The **18-byte model** reads **9,548 of 10,000** handwritten digits correctly using Python and NumPy. It decodes ten curve IDs, draws a reference for each digit and compares the input with those references in two ways.

[Try the 18-byte model](#try-the-18-byte-model) · [Technical guide](docs/numpy18.md) · [技術解説（日本語）](docs/numpy18.ja.md) · [Rebuild the demos](demo/README.md)

<p align="center">
  <a href="assets/numpy18.gif"><img src="assets/numpy18.gif" width="480" alt="The 18-byte model classifies MNIST digits as they are drawn. A 5 by 5 grid shows which regions support the current prediction."></a>
</p>

Watch the first **2**. Halfway through the stroke, the model reads a **7**. As the pen draws the base, it switches to **2**. Each prediction uses only the visible ink. The animation estimates stroke order from the finished images.

| Model | Learned file | MNIST test · 10,000 | Additional QMNIST · 50,000 |
| --- | ---: | ---: | ---: |
| [NumPy curve model](docs/numpy18.md) | [18 bytes](numpy18/18B.bin) | 9,548 · **95.48%** | 47,484 · 94.968% |
| γM · Gamma M | [20 bytes](sketch/model.bin) | 9,561 · **95.61%** | 47,639 · 95.278% |
| ΔM · Delta M | [29 bytes](paired/model.bin) | 9,679 · **96.79%** | 48,261 · 96.522% |

**What counts toward the size?** The table counts every byte of each learned binary file, including the parameters for unpacking it. The inference code, libraries, generated tables and working memory are separate. For example, the [18-byte model's Python source](numpy18/model.py) takes 17,517 bytes.

## Try the 18-byte model

From a fresh checkout, run this offline example after installing NumPy. No compiler, SciPy or MNIST download is needed for the example.

```sh
git clone https://github.com/KantoYamamoto/gamma-delta-mnist.git
cd gamma-delta-mnist
python3.11 -m venv .venv
.venv/bin/python -m pip install -r numpy18/requirements.txt
.venv/bin/python -m numpy18.example
```

The example draws three simple digits and prints `Single image 1` and `Batch [1 7 0]`. Keep the classifier in memory to reuse the reference curves. Initialization took about five seconds on the test Mac.

```python
from pathlib import Path
import numpy as np
from numpy18.model import Classifier

classifier = Classifier(Path("numpy18/18B.bin").read_bytes())
image = np.zeros((28, 28), dtype=np.uint8)
image[4:24, 12:15] = 255
print(classifier(image))                # 1
print(classifier.predict(image[None]))  # [1]
```

Use bright strokes on a dark background. For a batch, pass a `uint8` array of shape `(N, 28, 28)`.

### Verify the predictions

Run one command from the repository root. The verifier downloads the required data into `.work/mnist/`, checks the [archive digests](data.sha256) and IDX headers, then compares the prediction sequence with [results.json](results.json).

| Command | Data checked |
| --- | --- |
| `.venv/bin/python -m numpy18.verify` | 10,000 MNIST test images in batches and again individually in reverse order |
| `.venv/bin/python -m numpy18.verify --extra` | The same checks plus 50,000 additional QMNIST test images |
| `.venv/bin/python -m numpy18.verify --all` | Both tests plus 60,000 training images for a compatibility check |

The NumPy implementation preserves all 120,000 predictions of the original 18-byte implementation. The [English](docs/numpy18.md) and [Japanese](docs/numpy18.ja.md) guides show the bit layout, the decoded curves and two examples of how the scores interact. This release includes inference and verification for the 18-byte file. The training scripts below cover γM and ΔM.

## γM and ΔM

<p align="center">
  <a href="assets/gamma-m.gif"><img src="assets/gamma-m.gif" width="400" alt="γM classifies a digit as it is drawn. The center grid shows how each region contributes to the prediction."></a>
  <a href="assets/delta-m.gif"><img src="assets/delta-m.gif" width="400" alt="ΔM classifies the same digits, showing its 18 features and the relative score for each digit."></a>
</p>

**γM stores a drawing recipe for each digit.** The classifier turns ten IDs into curves γ(t), draws six variants of each and averages their features. The trainer chooses the curves and their shared encoding together, saving five bytes over ten independent 20-bit IDs.

![Ten synthetic curves reconstructed from the 20-byte file. Each digit label sits above its curve and the decoded ID below.](assets/guides.png)

**ΔM uses changes in handwriting to choose features.** The classifier draws each of 4,096 synthetic curves twice. Differences within each pair help it find 18 features that vary between shapes but stay stable across changes in penmanship. The learned file holds one seed and 18 indices that recover 180 weights.

The [English](docs/technical.md) and [Japanese](docs/technical.ja.md) guides decode the 20- and 29-byte files and show examples where the two classifiers disagree.

## Run the evaluation

To evaluate **γM and ΔM**, use the same checkout and virtual environment as above. These two implementations also need SciPy, Make and a C11 compiler. Tested on Apple Silicon with macOS.

```sh
.venv/bin/python -m pip install -r requirements.txt
make check
```

Expect **9,561** correct predictions for `sketch` (γM) and **9,679** for `paired` (ΔM). The check repeats inference one image at a time in reverse order and compares the full prediction vectors with [recorded hashes](results.json).

| Command | What it checks |
| --- | --- |
| `make external` | Evaluate the additional 50,000 [QMNIST](https://github.com/facebookresearch/qmnist) test images, skipping the first 10,000 reconstructed MNIST examples. |
| `make reference` | Recheck γM and ΔM with a [separate NumPy/SciPy implementation](verification/reference.py) and verify all 120,000 predictions. |
| `make train` | Refit γM and ΔM on the first 50,000 MNIST training images, report validation results on the remaining 10,000, and compare both files byte for byte. |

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

[MNIST](https://www.tensorflow.org/datasets/catalog/mnist) by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The GIFs and the four MNIST examples in the guides enlarge and invert the digits. The GIFs also animate estimated pen paths. These adaptations are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See the [dataset terms](https://keras.io/api/datasets/mnist/).
