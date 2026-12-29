# MNIST Lab

Handwritten digit recognition in a few lines of Python. The most accurate complete program here uses **149 bytes** and scores **95.21%** on MNIST. The [smallest learned file](#learned-model-files) uses **18 bytes** and requires a separate inference program.

[Complete programs](#complete-python-programs) · [Run the comparison](#run-the-comparison) · [18–29 byte models](#learned-model-files) · [日本語ガイド](docs/index.ja.md)

<p align="center">
  <a href="mnist-153/README.md"><img src="mnist-153/assets/consensus.gif" width="760" alt="Consensus classifies ten digits as they are drawn. Each frame shows the image, the 54 measurements, all ten scores and the full 153-byte source."></a>
</p>

The animation runs the [Consensus program](mnist-153/consensus.py) on the visible ink at each step. Watch the thick **1** become an **8**. The ten examples are from training data held out for validation. [How the demo works](mnist-153/demo/README.md)

## Complete Python programs

Each file takes one 28 × 28 `uint8` array in `X` and leaves one predicted digit in `p`. The byte count includes the NumPy import, image processing, all 54 learned characters and the final decision. The files contain printable ASCII and end without a newline.

| Program | Size | How the weights were obtained | MNIST test · 10,000 | Additional QMNIST · 50,000 |
| --- | ---: | --- | ---: | ---: |
| [Integer powers](standalone/mnist147.py) | **147 B** | Updated public weights | 9,508 · 95.08% | 47,147 · 94.294% |
| [Add the input image](standalone/mnist149.py) | 149 B | Updated public weights | **9,521 · 95.21%** | 47,227 · 94.454% |
| [Consensus](mnist-153/consensus.py) | 153 B | Six fits from scratch, compressed to one | 9,504 · 95.04% | 47,271 · 94.542% |
| [MIMO detection](mnist-153/mimo/candidate_covariance.py) | 153 B | Probabilistic data association from scratch | 9,510 · 95.10% | **47,302 · 94.604%** |

**Where to start**

- [147 and 149 bytes](standalone/README.md) show how integer powers turn one character into ten weights. Both differ by one weight byte from their [public counterparts](https://github.com/ajanraj/mnist/tree/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/src/mnist/programs). We replayed the final search on MNIST training data. The full history of the inherited weights is unknown.
- [Consensus](mnist-153/README.md) includes eight trained programs, a [derivation](mnist-153/TECHNICAL.md) and [preprocessing experiments](mnist-153/PREPROCESSING.md). Start here to train a model without existing weights.
- [MIMO detection](mnist-153/mimo/README.md) treats the choice of each character as a signal affected by the others. Only 17 characters differ from Consensus. The technique won six of twelve paired training trials. The [replication results](mnist-153/mimo/results/replicate.txt) show how small the average difference was.

[**Can we go shorter from scratch?**](mnist-153/compact/README.md) Ten new programs use 145 to 152 bytes. The best reached 94.91% on the training holdout. Those scores are kept separate from official test results.

These experiments follow the byte budget of [Miles Cranmer's 154-byte program](https://x.com/MilesCranmer/status/2137236204248764563). The scores were measured locally. QMNIST excludes the first 10,000 reconstructed MNIST examples.

## Run the comparison

Use Python and NumPy with 64-bit default integers. The offline check verifies the source hashes, byte counts, printable characters and imports. It also runs every program on a synthetic **1**.

```sh
git clone https://github.com/KantoYamamoto/mnist-lab.git
cd mnist-lab
python3.11 -m venv .venv
.venv/bin/python -m pip install numpy
.venv/bin/python -m standalone.verify --all --offline
```

To repeat the table, run either command from the same directory. The [verifier](standalone/verify.py) checks downloaded files, supplies only `X` for each image and compares the entire sequence of predictions against [saved hashes](results.json).

```sh
.venv/bin/python -m standalone.verify --all          # MNIST
.venv/bin/python -m standalone.verify --all --extra  # MNIST and QMNIST
```

For your own image, use bright ink on a black background. This example runs the exact 149-byte file.

```python
import numpy as np

image = np.zeros((28, 28), dtype=np.uint8)
image[4:24, 12:15] = 255
scope = {"X": image}
with open("standalone/mnist149.py", "rb") as f:
    exec(f.read(), scope)
print(int(scope["p"]))  # 1
```

## Learned model files

The smallest learned file stores 18 bytes. Its [custom inference program](numpy18/model.py) adds 17,517 bytes. These experiments measure how little data someone needs to send when the recipient already has the matching code.

| Model | Learned file | Inference source | File + source | MNIST · 10,000 | Extra QMNIST · 50,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [NumPy curves](docs/numpy18.md) | [18 B](numpy18/18B.bin) | [17,517 B](numpy18/model.py) | **17,535 B** | 95.48% | 94.968% |
| [γM · Gamma M](docs/technical.md) | [20 B](sketch/model.bin) | [9,746 B](sketch/model.py) | **9,766 B** | 95.61% | 95.278% |
| [ΔM · Delta M](docs/technical.md) | [29 B](paired/model.bin) | [7,783 B](paired/model.py) | **7,812 B** | 96.79% | 96.522% |

The smallest file has the **largest** combined size. We counted the source as published, including comments and helpers. For γM and ΔM this includes `model.py` plus [raster.c](sketch/raster.c) or [shapes.c](paired/shapes.c), respectively. These totals exclude libraries, build tools, training, evaluation and working memory.

All three files contain nonprintable bytes and require a matching inference program. The 18-byte version uses Python and NumPy alone. The other two also use SciPy and compiled C. **None of these three models qualifies under [Cranmer's rules](https://x.com/MilesCranmer/status/2137489204334506114) as published.**

<details>
<summary>Check the byte counts from the repository root</summary>

```sh
wc -c standalone/mnist147.py standalone/mnist149.py mnist-153/consensus.py mnist-153/mimo/candidate_covariance.py
wc -c numpy18/18B.bin numpy18/model.py
wc -c sketch/model.bin sketch/model.py sketch/raster.c
wc -c paired/model.bin paired/model.py paired/shapes.c
```

The first command shows each complete program on its own line. Each remaining command gives the combined size on its last line.

</details>

### Why I find the 154-byte program more elegant

Cranmer fits the whole idea in the space he counts. Gradients and an inverse Fourier transform give him 57 image features. Raising 57 stored bytes to ten different powers produces the weights for all ten digits. With Python, NumPy and an image, you can run the posted formula and see how every number contributes.

Our 18-byte count gives us a lot of knowledge about handwriting for free. The Python code decides how a pen moves, how to correct slant and which gaps and loops to measure. At startup it draws **20,480 synthetic images** (2,048 paths six times each and 4,096 paths twice each) to work out which features stay stable as the handwriting varies.

Consider the **one bit** that controls scoring. It selects between two settings [defined in Python](numpy18/model.py#L11-L32). One uses 192 axes and gives the second score a 25% weight. The other uses 32 axes and gives it 40%. We count the bit and leave both definitions out of the budget.

File size tells you how much data to send someone who already has the exact inference code. Using it to measure the whole algorithm leaves an obvious loophole. We could move the 18 bytes into a Python literal, report a **0-byte external file** and leave every prediction unchanged.

### How ten digits fit in 18 bytes

The file stores one curve ID per digit. Ten unrestricted 20-bit IDs would cost 25 bytes. We save seven bytes by restricting which curves can be chosen together. Two IDs fit in one byte each. After a shared permutation, the other eight all start with the same seven bits, so we store that prefix once.

```text
f10a8093e459fd1c3f8f8ed8ef040df2e531
```

| What the file stores | Bits |
| --- | ---: |
| Shared prefix and multiplier for eight curve IDs | 20 |
| Which pair uses short IDs, plus the scoring choice | 3 + 1 |
| Direct IDs for digits 0 and 1 | 2 × 8 |
| Offsets for digits 2 through 9 after the shared transformation | 8 × 13 |
| **Total** | **144** |

The classifier draws six variations of each curve and averages their features. It compares the input with the ten references, giving 75% of the score to shape similarity and 25% to features that resist changes in handwriting. This gives **9,548 correct predictions out of 10,000** on the MNIST test set.

[See the ten curves and decode the bits](docs/numpy18.md) · [技術解説（日本語）](docs/numpy18.ja.md) · [Rebuild the demos](demo/README.md)

<p align="center">
  <a href="assets/numpy18.gif"><img src="assets/numpy18.gif" width="480" alt="The 18-byte model classifies MNIST digits as they are drawn. A 5 by 5 grid shows which regions support the current prediction."></a>
</p>

Watch the first **2**. Halfway through the stroke, the model reads a **7**. As the pen draws the base, it switches to **2**. Each prediction uses only the visible ink. The animation estimates stroke order from the finished images.

## Try the 18-byte model

From a fresh checkout, run this offline example after installing NumPy. No compiler, SciPy or MNIST download is needed for the example.

```sh
git clone https://github.com/KantoYamamoto/mnist-lab.git
cd mnist-lab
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

The NumPy implementation preserves all 120,000 predictions of the original 18-byte implementation. This repository includes the published file and its verifier. It omits the original search that selected the ten curves. The training scripts below cover γM and ΔM.

## γM and ΔM

<p align="center">
  <a href="assets/gamma-m.gif"><img src="assets/gamma-m.gif" width="400" alt="γM classifies a digit as it is drawn. The center grid shows how each region contributes to the prediction."></a>
  <a href="assets/delta-m.gif"><img src="assets/delta-m.gif" width="400" alt="ΔM classifies the same digits, showing its 18 features and the relative score for each digit."></a>
</p>

**γM packs ten curve IDs into 20 bytes.** The trainer picks curves that share a six-bit prefix after a permutation. A 20-bit header describes the permutation and prefix, leaving 14 bits per digit. The classifier draws six variants of each curve γ(t) and averages their features. Compared with γM, the 18-byte version saves two bytes in the file and adds a second way to compare handwriting.

![Ten synthetic curves reconstructed from the 20-byte file. Each digit label sits above its curve and the decoded ID below.](assets/guides.png)

**ΔM recovers 180 weights from 29 bytes.** The first byte seeds a generator that produces 16,384 rows of ten weights each. The other 28 bytes select 18 rows, one per feature. The code supplies the generator and derives those features by drawing 4,096 synthetic curves twice and looking for differences that survive a change of handwriting.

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
