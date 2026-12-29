# MNIST in 153 bytes

[MNIST Lab](../../README.md) · [Complete programs](../README.md) · [Shorter programs](compact/README.md) · [MIMO experiments](mimo/README.md) · [MIMOの技術解説](mimo/NOTES.ja.md)

[**Consensus**](consensus.py) recognizes handwritten digits with **95.04% accuracy** on the official MNIST test set (9,504 of 10,000). The entire classifier fits in one line of Python. Its 153 printable ASCII bytes include the NumPy import, image processing, learned weights and final decision.

A later [partial refit](mimo/README.md#refitting-part-of-the-string) reached **95.35%** at the same size. The [140-byte experiment](compact/README.md) reached **92.57%**. The animation and reproduction steps on this page cover Consensus.

[Source](consensus.py) · [How it works](TECHNICAL.md) · [日本語の技術解説](NOTES.ja.md) · [Reproduce the result](#reproduce-the-result)

<p align="center">
  <img src="assets/consensus.gif" width="760" alt="Consensus reads ten handwritten digits as the ink appears. Each frame shows the input, 54 features, ten relative scores, predicted digit and complete Python source. One thick 1 is mistaken for an 8.">
</p>

The animation uses the first example of each digit in the validation split, including a **1** misread as **8**. Each frame runs the actual classifier on the ink visible so far. The [demo notes](demo/README.md) explain the colors, scores and estimated pen paths.

## The complete classifier

```python
from numpy import*;g=gradient;p=argmin(47**c_[6:16]%[*b'[&V5}cPnxU*xcSGt}.,"*r&=$v:fWda&=Y_a1]pZ P(X[0jY<@GuT=']@fft.irfftn(X*g(g(X))+475).T[:3,:3].flat)
```

Give it one 28 × 28 `uint8` NumPy array named `X`, with white strokes on black. The result is an integer `p` from 0 through 9. Use a NumPy build with 64-bit default integers. Only Python and NumPy are needed at inference time. There is no external weights file, custom runtime or training data dependency.

**54 bytes** hold learned characters. Each character selects ten weights, one per digit, using powers of 47 and remainders. The other **99 bytes** compute the features, recover the weights and choose the lowest score. The training procedure draws on six independent fits and compresses them into one string. [See the derivation and training procedure.](TECHNICAL.md#how-consensus-works)

The file ends immediately after the last parenthesis. Preserve the space in the byte string. A final newline brings the file to 154 bytes.

## Reproduce the result

Clone this repository and use Python 3 with NumPy. The following shell commands fetch the four standard MNIST files from the [CVDF mirror](https://github.com/cvdfoundation/mnist) and keep the IDX headers. Start in the repository root. The first command enters the folder shared by these experiments.

```sh
cd total_size/mnist-153
python -m pip install numpy
mkdir -p data
for name in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte
do
    curl -fsSL "https://storage.googleapis.com/cvdf-datasets/mnist/$name.gz" -o "data/$name.gz"
    gzip -dc "data/$name.gz" > "data/$name"
done
shasum -a 256 -c data.sha256
wc -c consensus.py
python -c 'import verify as v; v.verify("consensus.py", v.DATA, test=True)'
```

Expected output from the verifier

```text
Official test consensus.py 153 bytes 9504 / 10000 95.04%
```

For the rest of this guide, stay in `total_size/mnist-153/`. To classify one training image, supply only `X` in a fresh namespace.

```python
import numpy as np

X = np.fromfile("data/train-images-idx3-ubyte", "B", count=784, offset=16).reshape(28, 28)
scope = {"X": X}
with open("consensus.py", "rb") as f:
    exec(f.read(), scope)
print(scope["p"])  # 5
```

Run `python verify.py` to check all eight classifiers. To regenerate Consensus, use the two training files and the commands below. The exact 153 bytes were reproduced on Apple Silicon using single-threaded Accelerate, CPython 3.11.18 and NumPy 2.4.6. Rounding can affect retraining. The saved program produced identical counts on NumPy 2.0.2 and 2.4.6.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python train_consensus.py
cmp retrained_consensus.py consensus.py
```

## Results

| Program | Bytes | Training, first 50,000 | Validation, last 10,000 | Official test, 10,000 |
| --- | ---: | ---: | ---: | ---: |
| [**Consensus**](consensus.py) | 153 | 47,291 (94.582%) | 9,518 (95.18%) | **9,504 (95.04%)** |
| [Trio](trio.py) | 153 | 47,223 (94.446%) | 9,501 (95.01%) | 9,493 (94.93%) |
| [Tandem](tandem.py) | 153 | 47,293 (94.586%) | 9,513 (95.13%) | 9,491 (94.91%) |
| [Ground](ground.py) | 153 | 47,293 (94.586%) | 9,537 (95.37%) | 9,486 (94.86%) |
| [Phase](phase.py) | 153 | 47,091 (94.182%) | 9,501 (95.01%) | 9,473 (94.73%) |
| [Offset](offset.py) | 152 | 47,198 (94.396%) | 9,503 (95.03%) | 9,461 (94.61%) |
| [Power](power.py) | 153 | 46,957 (93.914%) | 9,497 (94.97%) | 9,458 (94.58%) |
| [Residue](residue.py) | 153 | 46,948 (93.896%) | 9,515 (95.15%) | 9,453 (94.53%) |

The raw training images were the starting point. We fitted the symbols on the first 50,000 examples and compared many candidates on the remaining 10,000. Validation was used for model selection, so those scores can be optimistic. Power and Residue were fixed before the first official test. Phase, Trio, Offset, Ground, Tandem and Consensus were developed later on the training split. Each was fixed before its own test. We report all eight results. No official test images or labels were used for fitting. The tests returned aggregate counts only.

## Does preprocessing help?

On the 10,000 validation images, correcting the slant of the handwriting reduced accuracy from 95.18% to 94.57% with the frozen 153-byte classifier. When we trained real-valued weights separately for each input format, the same correction raised validation accuracy from 97.10% to 97.63%. Those larger fits exceed the byte limit. [Experiment and reproduction steps](PREPROCESSING.md)

## Credits

The [154-byte challenge by Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563) motivated the byte budget. The animation follows the visual format of [Prateek Joshi’s MNIST demo](https://x.com/PrateekVJoshi/status/2137722802421842348).

[MNIST](https://www.tensorflow.org/datasets/catalog/mnist) by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The animation enlarges the digits, inverts their display colors and reveals the strokes along estimated paths. The GIF is shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See the [dataset terms](https://keras.io/api/datasets/mnist/).
