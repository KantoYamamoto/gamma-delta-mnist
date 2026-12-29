# Training a 153-byte MNIST classifier with MIMO detection

[Japanese notes](NOTES.ja.md) · [Complete classifier](candidate_covariance.py) · [Training code](train_pda.py) · [PDA details](PDA.md) · [Recorded results](results/)

The [partial refit](trial_refocus.py) recognized **9,535 of 10,000** official MNIST test images in **153 printable ASCII bytes**. Compared with [PDA](candidate_covariance.py), it changes 11 of the 54 learned characters while keeping the image transform, weight formula and decision rule identical.

| Program | Fitting set, 50,000 | Validation, 10,000 | Official test, 10,000 |
| --- | ---: | ---: | ---: |
| [Consensus](../consensus.py), published reference | 47,291 | 9,518 | 9,504 (95.04%) |
| [PDA with covariance](candidate_covariance.py) | 47,329 | 9,531 | 9,510 (95.10%) |
| [Partial refit](trial_refocus.py) | 47,349 | 9,533 | **9,535 (95.35%)** |

## Refitting part of the string

The [trainer](train_refocus.py) reads 12 earlier strings from this repository. For each round it mixes the current weights with the mean of the 12 decoded weight matrices. It discourages changes at a randomly chosen subset of 5 to 35 positions and lets the remaining positions adjust together. The next round uses a different subset. It ranks proposals on fitting examples, checks up to seven finalists on all 50,000 fitting images and retains the lowest-loss string. Only one 54-character string ships in the classifier.

We tried four weights for the classification error term and four seeds per weight. Fourteen runs kept the original PDA solution. Two runs found the same alternative, with coefficient 0.12 and seed 1194 or 0.065 and seed 2392. We kept the offset at 475 for comparison. Recalibrating it to 469 gave 47,356 fitting hits and 9,532 validation hits. We selected the fixed-offset program during development and [committed it before testing](https://github.com/KantoYamamoto/mnist-lab/commit/b9d27e1fe1f692c7106b2d1723a607d4e664ae53).

| Test set | PDA only correct | Refit only correct | Net gain | Refit accuracy |
| --- | ---: | ---: | ---: | ---: |
| MNIST, 10,000 | 94 | 119 | +25 | 95.35% |
| Additional QMNIST, 50,000 | 570 | 596 | +26 | 94.656% |

The lead on the reused training holdout was just two images. These measurements describe the two saved programs. They do not establish a reliable training advantage. The 153-byte program would need 65 more correct answers on MNIST to reach 96%.

To reproduce this string, use the original checked-in parents and run `python -B -m mimo.train_refocus` under the [training settings](#reproduce). To verify both test sets, run `python -m total_size.standalone.verify --all --extra` from the repository root. The local `mimo.verify.official()` helper below checks the earlier PDA program only.

### A related approach to test

[Trainable Vector Quantization](https://arxiv.org/html/2610.41822v1) cites [QTIP](https://arxiv.org/abs/2406.11235) and reports results with the two methods combined. It keeps continuous weights for gradient updates while using quantized weights in the forward pass. For this classifier, a useful comparison would keep a continuous vector for each of the 54 positions during training, project it to one of the 93 legal characters at each forward pass and evaluate the final string at the same 153-byte budget. The partial refit above uses a discrete search. We have not evaluated this gradient estimator here.

## How PDA chooses characters

The program maps a digit to 54 measurements. Each of 54 learned ASCII characters controls one measurement's contributions to **all ten** digit scores. Editing one character can undo the benefit of an edit elsewhere. We used the idea behind [probabilistic data association in MIMO receivers](https://people.ece.ubc.ca/janm/Publications/jour_jwcn05.pdf) to resolve those interactions during training.

At each position we maintain probabilities over 93 legal characters. We estimate how the other positions distort the desired class scores and how much uncertainty remains. A ten-by-ten covariance matrix can distinguish changes that move two digit scores together from changes that push them apart. We use this estimate to update each character's probabilities, then refine full strings on training examples. The local correlations come from the curvature of the classifier's training objective.

Only 17 of the learned characters differ from Consensus. Both programs use identical image features and decision code. Inference needs just Python and NumPy with 64-bit default integers. It reads no files and needs no detector, preprocessing helper or external weights.

## Use one image

Supply a 28 by 28 NumPy uint8 array named X. The background is black and ink is bright. The program sets p to an integer from 0 to 9. This example reads the first training image. Run it in `total_size/mnist-153/` after the data setup below.

```python
import numpy as np

X = np.fromfile("data/train-images-idx3-ubyte", "B", count=784, offset=16).reshape(28, 28)
scope = {"X": X}
with open("mimo/candidate_covariance.py", "rb") as f:
    exec(f.read(), scope)
print(int(scope["p"]))  # 5
```

Use the file as supplied. A trailing newline would make it 154 bytes.

## Evaluation protocol

The trainers fit on the first 50,000 MNIST training images. The last 10,000 are a development holdout reused for method comparisons. The choice among the three covariance runs used fitting loss. We chose the covariance method after comparing validation results, then froze its source and reproduced it byte for byte from the training data. In the original PDA experiment only the covariance program went to the official test. Its result matched in [two Python and NumPy environments](results/frozen.txt). The reference score comes from the public experiment.

All scores in the following experiments refer to the development holdout. They are useful for comparing ideas, and are subject to selection effects. Training costs differ between experiments.

### How repeatable is the gain?

On the validation images, the PDA file alone got 129 right, Consensus alone got 116 right, both got 9,402 right and both missed 353. The 13-image lead hides a larger change in which digits the two models can read.

For a comparison of **training methods**, we used the original single-parent initializer as the control. The published six-parent Consensus file is a separate reference. We followed the [initial three pairs](results/pda.txt) with [nine new pairs](results/replicate.txt), using the same initializer settings, the same 475 offset and the same refinement schedule. The extra runs used training data only, produced no new submission and left the frozen program untouched.

| Validation mean | Original initializer | Covariance initializer | Covariance wins |
| --- | ---: | ---: | ---: |
| First 3 pairs | 94.96% | 95.03% | 2 of 3 |
| Additional 9 pairs | 95.00% | 95.01% | 4 of 9 |
| All 12 pairs | 94.99% | 95.01% | 6 of 12 |

The average advantage in the additional runs was just 0.56 correct images per 10,000. These results support using the new program as another solution to the byte challenge. They give little evidence of a consistent advantage for its training method.

### Interference cancellation

[Li and de Lamare](https://arxiv.org/abs/1302.5955) discuss keeping alternate decisions and using multiple branches in MIMO receivers. Our [experiment](receiver.py) chooses a character, compensates for its effect on the remaining positions and repeats. The ordered version prioritizes large gaps between the best two candidates. The list version keeps up to 24 strings alive at each step. We used seeds 23, 67 and 109 with the same refinement stage.

| Initialization | Before refinement, mean | After refinement, mean | Chosen by fitting loss |
| --- | ---: | ---: | ---: |
| Nearest character | 77.15% | 94.46% | 94.33% |
| Fixed order | 91.80% | 94.43% | 94.72% |
| Reliability order | 93.20% | 94.47% | 94.72% |
| Reliability order, list of 24 | 93.95% | 94.77% | 94.77% |
| Original single-parent initializer | 94.43% | 95.00% | 95.25% |

The list search spent more computation. It considered 288 final strings per seed versus 12 for fixed order. The original initializer already includes discrete optimization and shortlisting. See [run details](results/receiver.txt).

In a [separate experiment](diversity.py), we fitted six branches with different offsets and recompressed them. The average of their weights at offset 501 achieved 96.07% but is too large for the challenge. A single 153-byte [student](trial_diversity.py) selected by fitting hits reached 95.13%. [Run details](results/diversity.txt)

### Image transformations

- [Tangent regularization](tangent.py) borrows an idea from [Simard and colleagues](https://proceedings.neurips.cc/paper/1991/file/65658fde58ab3c2b6e5132a39fae7cb9-Paper.pdf). We shear each digit horizontally in opposite directions and penalize changes in its ten scores. The penalty is used during training only. The selected programs at strengths 0, 0.5 and 2 scored 95.08%, 95.25% and 95.10%. The corresponding three-run means were 95.02%, 95.06% and 94.96%. [All starts](results/tangent.txt)
- [Deskewing](SLANT.md) helped one selected student, but distillation from a deskewed teacher lost three of four paired comparisons with the raw-image control.
- [Separate exposure for edge detection](OPTICS.md) improved on the 149-byte control. At 153 bytes, using the four extra bytes for a constant shift scored higher on both starts.

### Does changing gradient spacing help?

We compared eight versions of `X*g(g(X),a,b,b)`, where `g` is `numpy.gradient`. Relative to the other four channels, this multiplies the two copies of the first-derivative difference by `b/a`. All used powers 11 through 20, the same seed 11, and one covariance fit per setting. The spacing selected by fitting loss, `5,3,3`, raised validation hits from 9,393 for equal spacing to 9,434. The strongest unrestricted fit (`3,4,4`, 9,692) became the weakest compressed one (9,375). These variants fell short of PDA. See [all eight runs](results/spacing.txt) or run [`python -B -m mimo.train_spacing`](train_spacing.py). The check executes all eight 153-byte programs on each validation image.

## Reproduce

Run the following commands from the `total_size/mnist-153/` directory. All experiments here share its `data/` folder. The two training files suffice for all experiments and the audit. Only the optional official check requires the two t10k files. These commands fetch the [standard MNIST files](https://github.com/cvdfoundation/mnist) and check their uncompressed contents.

```sh
python -m pip install numpy==2.4.6
mkdir -p data
for name in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte
do
    curl -fsSL "https://storage.googleapis.com/cvdf-datasets/mnist/$name.gz" -o "data/$name.gz"
    gzip -dc "data/$name.gz" > "data/$name"
done
shasum -a 256 -c data.sha256
shasum -a 256 -c mimo/classifiers.sha256
python -B -m mimo.verify
python -B -c 'from mimo import verify; verify.official()'
```

The [audit](verify.py) runs all 19 saved programs on one validation image at a time, checks file length and character range, and compares hit counts with the [recorded values](results/checks.txt). Only execute trusted classifier files.

For training, use a working copy because the scripts regenerate their output files. The reference used CPython 3.11.18, NumPy 2.4.6 and single-threaded Accelerate on Apple Silicon. Different floating-point libraries may change the discrete search. No pre-existing model is needed to run the PDA trainer.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m mimo.train_pda
shasum -a 256 -c mimo/classifiers.sha256
```

Run the other modules from `total_size/mnist-153/` with the same settings. Run `python -B -m mimo.replicate` for the nine extra starts, `python -B -m mimo.receiver` for the ordering comparison, `python -B -m mimo.diversity` for the six branches, `python -B -m mimo.tangent` for shear regularization and `python -B -m mimo.slant` for deskewing. The [optics notes](OPTICS.md) list the four scripts for those experiments.
