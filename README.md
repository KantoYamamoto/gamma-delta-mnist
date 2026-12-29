# MNIST Lab

Three research directions explore how small a handwritten digit classifier can be. Choose a folder by **what you want to optimize**.

| Research direction | What stays fixed | Where to start |
| --- | --- | --- |
| 1 · [Minimize model size](model_size/) | The recipient already has the inference code. Count only the learned file. | [γM, 20 B](model_size/sketch/) and [ΔM, 29 B](model_size/paired/) |
| 2 · [Maximize accuracy at 18 bytes](accuracy_18b/) | The learned file must stay at 18 bytes. Compare prediction accuracy. | [Transformed guides](accuracy_18b/transformed.py) · 95.72% on MNIST |
| 3 · [Minimize total size](total_size/) | Count the full program, including inference and weights. | [140 B · 92.57%](total_size/mnist-153/compact/) · [153 B · 95.35%](total_size/mnist-153/mimo/) |

[日本語ガイド](docs/index.ja.md) · [Compare the sizes](#learned-model-files) · [Try the 18-byte model](#try-the-18-byte-model) · [Run complete programs](#run-the-comparison)

The **18-byte file** reaches 95.72% on MNIST with 20,149 bytes of Python inference code. The **153-byte program** reaches 95.35% with its weights and inference code included. The [147-byte program](total_size/standalone/mnist147.py) is the smallest one here to clear 95% on the official test.

The 18-byte file is also the smallest learned file in this repository. Its [single copy](accuracy_18b/18B.bin) lives with the fixed-budget experiment. The tracks share [dataset loading](mnist_data.py) and [recorded scores and prediction hashes](results.json). The [curve and weight demos](demo/README.md) share a renderer. Run commands from the repository root unless a guide changes directories.

## Setup

Start in a terminal with Python 3.11. Choose the dependencies for your experiment below.

```sh
git clone https://github.com/KantoYamamoto/mnist-lab.git
cd mnist-lab
python3.11 -m venv .venv
```

## Learned model files

The smallest learned file stores 18 bytes. Its [baseline inference program](accuracy_18b/model.py) adds 17,517 bytes. These experiments measure how little data someone needs to send when the recipient already has the matching code.

| Model | Learned file | Inference source | File + source | MNIST · 10,000 | Extra QMNIST · 50,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Transformed guides](accuracy_18b/README.md#transformed-guides) | [18 B](accuracy_18b/18B.bin) | [20,149 B](accuracy_18b/transformed.py) | **20,167 B** | 95.72% | 95.348% |
| [NumPy curves](accuracy_18b/technical.md) | [18 B](accuracy_18b/18B.bin) | [17,517 B](accuracy_18b/model.py) | **17,535 B** | 95.48% | 94.968% |
| [γM · Gamma M](model_size/technical.md) | [20 B](model_size/sketch/model.bin) | [9,746 B](model_size/sketch/model.py) | **9,766 B** | 95.61% | 95.278% |
| [ΔM · Delta M](model_size/technical.md) | [29 B](model_size/paired/model.bin) | [7,783 B](model_size/paired/model.py) | **7,812 B** | 96.79% | 96.522% |

Both 18-byte classifiers use the same file. The transformed version adds 2,632 bytes to the baseline's 17,517 bytes of Python. We counted the source as published, including comments and helpers. For γM and ΔM this includes `model.py` plus [raster.c](model_size/sketch/raster.c) or [shapes.c](model_size/paired/shapes.c), respectively. These totals exclude libraries, build tools, training, evaluation and working memory.

The three distinct learned files contain nonprintable bytes and require a matching inference program. Both 18-byte versions use Python and NumPy alone. The other two also use SciPy and compiled C. **None of these models qualifies under [Cranmer's rules](https://x.com/MilesCranmer/status/2137489204334506114) as published.**

<details>
<summary>Check the byte counts from the repository root</summary>

```sh
wc -c total_size/mnist-153/compact/tabu140.py total_size/mnist-153/mimo/trial_refocus.py
wc -c total_size/standalone/mnist147.py total_size/standalone/mnist149.py total_size/mnist-153/consensus.py total_size/mnist-153/mimo/candidate_covariance.py
wc -c accuracy_18b/18B.bin accuracy_18b/model.py
wc -c accuracy_18b/18B.bin accuracy_18b/model.py accuracy_18b/transformed.py
wc -c model_size/sketch/model.bin model_size/sketch/model.py model_size/sketch/raster.c
wc -c model_size/paired/model.bin model_size/paired/model.py model_size/paired/shapes.c
```

The first two commands show each complete program on its own line. Each remaining command gives the combined size on its last line.

</details>

<details>
<summary>Why I find the 154-byte program more elegant</summary>

Cranmer fits the whole idea in the space he counts. Gradients and an inverse Fourier transform give him 57 image features. Raising 57 stored bytes to ten different powers produces the weights for all ten digits. With Python, NumPy and an image, you can run the posted formula and see how every number contributes.

Our 18-byte count gives us a lot of knowledge about handwriting for free. The Python code decides how a pen moves, how to correct slant and which gaps and loops to measure. At startup it draws **20,480 synthetic images** (2,048 paths six times each and 4,096 paths twice each) to work out which features stay stable as the handwriting varies.

Consider the **one bit** that controls scoring. It selects between two settings [defined in Python](accuracy_18b/model.py#L11-L32). One uses 192 axes and gives the second score a 25% weight. The other uses 32 axes and gives it 40%. We count the bit and leave both definitions out of the budget.

File size tells you how much data to send someone who already has the exact inference code. Using it to measure the whole algorithm leaves an obvious loophole. We could move the 18 bytes into a Python literal, report a **0-byte external file** and leave every prediction unchanged.

</details>

### γM and ΔM

<p align="center">
  <a href="assets/gamma-m.gif"><img src="assets/gamma-m.gif" width="400" alt="γM classifies a digit as it is drawn. The center grid shows how each region contributes to the prediction."></a>
  <a href="assets/delta-m.gif"><img src="assets/delta-m.gif" width="400" alt="ΔM classifies the same digits, showing its 18 features and the relative score for each digit."></a>
</p>

**γM packs ten curve IDs into 20 bytes.** The trainer picks curves that share a six-bit prefix after a permutation. A 20-bit header describes the permutation and prefix, leaving 14 bits per digit. The classifier draws six variants of each curve γ(t) and averages their features. Compared with γM, the 18-byte version saves two bytes in the file and adds a second way to compare handwriting.

![Ten synthetic curves reconstructed from the 20-byte file. Each digit label sits above its curve and the decoded ID below.](assets/guides.png)

**ΔM recovers 180 weights from 29 bytes.** The first byte seeds a generator that produces 16,384 rows of ten weights each. The other 28 bytes select 18 rows, one per feature. The code supplies the generator and derives those features by drawing 4,096 synthetic curves twice and looking for differences that survive a change of handwriting.

The [English](model_size/technical.md) and [Japanese](model_size/technical.ja.md) guides decode the 20- and 29-byte files and show examples where the two classifiers disagree.

### Run the evaluation

To evaluate **γM and ΔM**, start with a checkout and a [Python virtual environment](#setup). These two implementations also need SciPy, Make and a C11 compiler. Tested on Apple Silicon with macOS.

```sh
.venv/bin/python -m pip install -r requirements.txt
make check
```

Expect **9,561** correct predictions for `sketch` (γM) and **9,679** for `paired` (ΔM). The check repeats inference one image at a time in reverse order and compares the full prediction vectors with [recorded hashes](results.json).

| Command | What it checks |
| --- | --- |
| `make external` | Evaluate the additional 50,000 [QMNIST](https://github.com/facebookresearch/qmnist) test images, skipping the first 10,000 reconstructed MNIST examples. |
| `make reference` | Recheck γM and ΔM with a [separate NumPy/SciPy implementation](model_size/verification/reference.py) and verify all 120,000 predictions. |
| `make train` | Refit γM and ΔM on the first 50,000 MNIST training images, report validation results on the remaining 10,000, and compare both files byte for byte. |

Retraining can take several minutes. Hardware and numerical libraries can affect the search. All commands cache the required datasets locally.

### Predict one digit

After `make check`, run the following from the repository root with `.venv/bin/python`. Inputs have shape `(N, 28, 28)` and dtype `uint8`, with bright ink on a dark background.

```python
from pathlib import Path
from model_size.evaluate import dataset, paired, sketch

images, _ = dataset("t10k")
print(sketch.predict(images[:1], Path("model_size/sketch/model.bin").read_bytes()))  # [7]
print(paired.predict(images[:1], Path("model_size/paired/model.bin").read_bytes()))  # [7]
```

## Accuracy at 18 bytes

The [transformed guides](accuracy_18b/README.md#transformed-guides) use the same ten curve IDs as the 95.48% baseline. Comparing each image with rotated, thinner and thicker drawings raises the score to **95.72%**. On the 10,000 test images, the change corrected 74 mistakes and introduced 50. The animation and example below use the baseline.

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

[See the ten curves and decode the bits](accuracy_18b/technical.md) · [技術解説（日本語）](accuracy_18b/technical.ja.md) · [Rebuild the demos](demo/README.md)

<p align="center">
  <a href="assets/numpy18.gif"><img src="assets/numpy18.gif" width="480" alt="The 18-byte model classifies MNIST digits as they are drawn. A 5 by 5 grid shows which regions support the current prediction."></a>
</p>

Watch the first **2**. Halfway through the stroke, the model reads a **7**. As the pen draws the base, it switches to **2**. Each prediction uses only the visible ink. The animation estimates stroke order from the finished images.

### Try the 18-byte model

Run the offline example after installing NumPy. No compiler, SciPy or MNIST download is needed for the example.

```sh
.venv/bin/python -m pip install -r accuracy_18b/requirements.txt
.venv/bin/python -m accuracy_18b.example
```

The example draws three simple digits and prints `Single image 1` and `Batch [1 7 0]`. Keep the classifier in memory to reuse the reference curves. Initialization took about five seconds on the test Mac.

```python
from pathlib import Path
import numpy as np
from accuracy_18b.model import Classifier

classifier = Classifier(Path("accuracy_18b/18B.bin").read_bytes())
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
| `.venv/bin/python -m accuracy_18b.verify --transformed --extra` | Both test sets with the transformed guides, including single-image MNIST verification |
| `.venv/bin/python -m accuracy_18b.verify` | 10,000 MNIST test images in batches and again individually in reverse order |
| `.venv/bin/python -m accuracy_18b.verify --extra` | The same checks plus 50,000 additional QMNIST test images |
| `.venv/bin/python -m accuracy_18b.verify --all` | Both tests plus 60,000 training images for a baseline compatibility check |

The baseline NumPy implementation preserves all 120,000 predictions of the original 18-byte implementation. This repository includes the published file and its verifier. It omits the original search that selected the ten curves. The [model-size experiments](model_size/) include the training scripts for γM and ΔM.

## Complete Python programs

The [total-size experiments](total_size/) count the entire classifier. Each file takes one 28 × 28 `uint8` array in `X` and leaves one predicted digit in `p`. The byte count includes the NumPy import, image processing, all 48 or 54 learned characters and the final decision. The files contain printable ASCII and end without a newline.

| Program | Size | How the weights were obtained | MNIST test · 10,000 | Additional QMNIST · 50,000 |
| --- | ---: | --- | ---: | ---: |
| [Fourier with tabu search](total_size/mnist-153/compact/tabu140.py) | **140 B** | Refined from the 48-character fit | 9,257 · 92.57% | 45,966 · 91.932% |
| [Integer powers](total_size/standalone/mnist147.py) | **147 B** | Updated public weights | 9,508 · 95.08% | 47,147 · 94.294% |
| [Add the input image](total_size/standalone/mnist149.py) | 149 B | Updated public weights | 9,521 · 95.21% | 47,227 · 94.454% |
| [Consensus](total_size/mnist-153/consensus.py) | 153 B | Six fits from scratch, compressed to one | 9,504 · 95.04% | 47,271 · 94.542% |
| [MIMO detection](total_size/mnist-153/mimo/candidate_covariance.py) | 153 B | Probabilistic data association from scratch | 9,510 · 95.10% | 47,302 · 94.604% |
| [Partial refit](total_size/mnist-153/mimo/trial_refocus.py) | 153 B | Refit one string with guidance from 12 training runs | **9,535 · 95.35%** | **47,328 · 94.656%** |

**Where to start**

- [Partial refit](total_size/mnist-153/mimo/README.md#refitting-part-of-the-string) changes 11 of the PDA classifier's 54 characters. It gained 25 correct predictions on MNIST and 26 on the larger QMNIST set. It falls 65 images short of 96% on MNIST.
- [147 and 149 bytes](total_size/standalone/README.md) show how integer powers turn one character into ten weights. Both differ by one weight byte from their [public counterparts](https://github.com/ajanraj/mnist/tree/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/src/mnist/programs). We replayed the final search on MNIST training data. The full history of the inherited weights is unknown.
- [Consensus](total_size/mnist-153/README.md) includes eight trained programs, a [derivation](total_size/mnist-153/TECHNICAL.md) and [preprocessing experiments](total_size/mnist-153/PREPROCESSING.md). Start here to train a model without existing weights.
- [MIMO detection](total_size/mnist-153/mimo/README.md) treats the choice of each character as a signal affected by the others. Only 17 characters differ from Consensus. The technique won six of twelve paired training trials. The [replication results](total_size/mnist-153/mimo/results/replicate.txt) show how small the average difference was.
- [Trainable vector quantization](total_size/mnist-153/tvq/README.md) improved the initial character choices. After the same search, the 153-byte TVQ runs averaged 94.60% on the training holdout versus 94.48% for rounding. Both remained below the existing partial refit on that split.

[**Can we go shorter from scratch?**](total_size/mnist-153/compact/README.md) On the training holdout the two 140-byte programs scored 93.18% and 93.29%. Only the second went to the official test, where it missed 95% by 243 images. The strongest of the 12 shorter programs on the holdout reached 94.91% at 152 bytes.

These experiments follow the byte budget of [Miles Cranmer's 154-byte program](https://x.com/MilesCranmer/status/2137236204248764563). The scores were measured locally. QMNIST excludes the first 10,000 reconstructed MNIST examples.

<p align="center">
  <a href="total_size/mnist-153/README.md"><img src="total_size/mnist-153/assets/consensus.gif" width="760" alt="Consensus classifies ten digits as they are drawn. Each frame shows the image, the 54 measurements, all ten scores and the full 153-byte source."></a>
</p>

The animation runs the [Consensus program](total_size/mnist-153/consensus.py) on the visible ink at each step. Watch the thick **1** become an **8**. The ten examples are from training data held out for validation. [How the demo works](total_size/mnist-153/demo/README.md)

### Run the comparison

Use Python and NumPy with 64-bit default integers. Use the environment from [Setup](#setup). The offline check verifies the source hashes, byte counts, printable characters and imports. It also runs every program on a synthetic **1**.

```sh
.venv/bin/python -m pip install numpy
.venv/bin/python -m total_size.standalone.verify --all --offline
```

To repeat the table, run either command from the same directory. The [verifier](total_size/standalone/verify.py) checks downloaded files, supplies only `X` for each image and compares the entire sequence of predictions against [saved hashes](results.json).

```sh
.venv/bin/python -m total_size.standalone.verify --all          # MNIST
.venv/bin/python -m total_size.standalone.verify --all --extra  # MNIST and QMNIST
```

For your own image, use bright ink on a black background. This example runs the exact 149-byte file.

```python
import numpy as np

image = np.zeros((28, 28), dtype=np.uint8)
image[4:24, 12:15] = 255
scope = {"X": image}
with open("total_size/standalone/mnist149.py", "rb") as f:
    exec(f.read(), scope)
print(int(scope["p"]))  # 1
```

## Credits

The [32-byte MNIST demo](https://x.com/PrateekVJoshi/status/2137722802421842348) inspired the experiment and visual layout. [λM](https://github.com/Gabfuwak/lambda-m) and [λM in binary](https://github.com/RishTheFish21/lambda-m-binary) informed the work on compact models, stroke features and synthetic handwriting.

[MNIST](https://www.tensorflow.org/datasets/catalog/mnist) by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The GIFs and the four MNIST examples in the guides enlarge and invert the digits. The GIFs also animate estimated pen paths. These adaptations are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See the [dataset terms](https://keras.io/api/datasets/mnist/).
