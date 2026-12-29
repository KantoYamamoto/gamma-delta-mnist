# MNIST Lab

[日本語](docs/index.ja.md) · [Model size](model_size/) · [Accuracy at 18 bytes](accuracy_18b/) · [Total program size](total_size/) · [Quick start](#setup)

Our smallest self-contained classifier to reach 95% accuracy on handwritten MNIST digits is **147 bytes**. With a separate inference program, the learned file can be as small as **18 bytes**.

[Results](results.json) cover 10,000 MNIST test images and 50,000 extra [QMNIST](https://github.com/facebookresearch/qmnist) images, excluding the reconstructed MNIST test set.

## Complete Python programs

Each file contains the NumPy import, image processing, weights and final decision in printable ASCII.

| Program | Total size | MNIST | Extra QMNIST |
| --- | ---: | ---: | ---: |
| [Fourier + tabu search](total_size/mnist-153/compact/tabu140.py) | 140 B | 92.57% | 91.932% |
| [Integer powers](total_size/standalone/mnist147.py) | **147 B** | 95.08% | 94.294% |
| [Add the input image](total_size/standalone/mnist149.py) | 149 B | 95.21% | 94.454% |
| [Consensus](total_size/mnist-153/consensus.py) | 153 B | 95.04% | 94.542% |
| [MIMO detection](total_size/mnist-153/mimo/candidate_covariance.py) | 153 B | 95.10% | 94.604% |
| [Partial refit](total_size/mnist-153/mimo/trial_refocus.py) | 153 B | **95.35%** | **94.656%** |

The [147 B and 149 B programs](total_size/standalone/README.md#what-changed) each change one byte of published weights. We can reproduce the final search on training data but cannot verify how the original weights were fitted.

<details>
<summary>Watch Consensus classify a digit as it is drawn</summary>

<p align="center">
  <a href="total_size/mnist-153/README.md"><img src="total_size/mnist-153/assets/consensus.gif" width="680" alt="Consensus shows the visible strokes, 54 features, ten scores and complete Python source."></a>
</p>

</details>

## Learned model files

These files require separate inference code. For example, both 18 B classifiers store ten curve IDs and leave drawing, feature extraction and scoring to Python. [Cranmer’s rules](https://x.com/MilesCranmer/status/2137489204334506114) count that code too.

| Classifier | Learned file | File + source | MNIST | Extra QMNIST |
| --- | ---: | ---: | ---: | ---: |
| [Original guides](accuracy_18b/technical.md) | [18 B](accuracy_18b/18B.bin) | 17,535 B | 95.48% | 94.968% |
| [Transformed guides](accuracy_18b/README.md#transformed-guides) | [18 B](accuracy_18b/18B.bin) | 20,167 B | 95.72% | 95.348% |
| [γM · Gamma M](model_size/sketch/) | [20 B](model_size/sketch/model.bin) | 9,766 B | 95.61% | 95.278% |
| [ΔM · Delta M](model_size/paired/) | [29 B](model_size/paired/model.bin) | 7,812 B | **96.79%** | **96.522%** |

<p align="center">
  <a href="assets/numpy18.gif"><img src="assets/numpy18.gif" width="31%" alt="Original 18-byte guides and regional scores"></a>
  <a href="assets/gamma-m.gif"><img src="assets/gamma-m.gif" width="31%" alt="Gamma M and its 25 regional contributions"></a>
  <a href="assets/delta-m.gif"><img src="assets/delta-m.gif" width="31%" alt="Delta M and its 18 projected features"></a>
</p>

From left to right, the 18 B baseline, γM and ΔM classify the same digits. [How the demos work](demo/README.md) · [How we count bytes](model_size/README.md#counting-bytes)

## Setup

Use Python 3.11 with 64-bit NumPy integers. These commands test all six programs on a synthetic **1** and run the 18 B baseline on three locally drawn digits.

```sh
git clone https://github.com/KantoYamamoto/mnist-lab.git
cd mnist-lab
python3.11 -m venv .venv
.venv/bin/python -m pip install -r accuracy_18b/requirements.txt
.venv/bin/python -m total_size.standalone.verify --all --offline
.venv/bin/python -m accuracy_18b.example
```

[Evaluate complete programs](total_size/README.md#check-six-programs) · [Compare 18 B classifiers](accuracy_18b/README.md#verify-the-predictions) · [Run γM and ΔM](model_size/README.md#run-γm-and-δm)

## Credits

[Miles Cranmer’s 154-byte program](https://x.com/MilesCranmer/status/2137236204248764563) inspired the complete classifiers. The [32-byte MNIST demo](https://x.com/PrateekVJoshi/status/2137722802421842348), [λM](https://github.com/Gabfuwak/lambda-m) and [λM in binary](https://github.com/RishTheFish21/lambda-m-binary) inspired the compact models and animations.

[MNIST](https://www.tensorflow.org/datasets/catalog/mnist) by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The GIFs and example images enlarge and invert the digits. The GIFs also animate estimated pen paths. These adaptations are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). [Dataset terms](https://keras.io/api/datasets/mnist/)
