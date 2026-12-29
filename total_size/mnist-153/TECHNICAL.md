# How MNIST fits in 153 bytes

[Overview and data setup](README.md) · [日本語の技術解説](NOTES.ja.md)

Run the commands in this guide from `total_size/mnist-153/` after the [data setup](README.md#reproduce-the-result).

## How Consensus works

This is the complete inference file. Saving the line with a trailing newline adds a byte.

```python
from numpy import*;g=gradient;p=argmin(47**c_[6:16]%[*b'[&V5}cPnxU*xcSGt}.,"*r&=$v:fWda&=Y_a1]pZ P(X[0jY<@GuT=']@fft.irfftn(X*g(g(X))+475).T[:3,:3].flat)
```

Two gradient calls measure changes in ink intensity and how those changes vary across the image. Multiplying by `X` emphasizes the inside of each stroke. Adding 475 to all six maps shifts just the zero-frequency coefficient. The inverse Fourier transform mixes the maps, and the first 3 × 3 block of each gives 54 numbers.

Each of the 54 characters specifies one weight per digit. For digit `k` and character value `c`, the weight is `(47**(k+6)) % c`, with the power computed in signed 64-bit NumPy arithmetic. The first character `[` has ASCII value 91, so the ten weights for the first feature are `64, 5, 53, 34, 51, 31, 87, 43, 78, 74`. The smallest dot product wins. The remaining 99 bytes include the NumPy import, the feature computation, all constants and the decision.

### How six training runs become one string

The trainer creates six strings from different random seeds and starting offsets. The six strings agree in 16 of the 54 positions. For the comparison below, we averaged the six weight matrices and applied a common offset of 519. That reference needs more than 153 bytes. To fit the limit, we counted the occurrences of each character at each position. Frequent choices received a temporary preference during training. We gradually removed the preference so the final search could also select characters absent from all six parents.

| Fit | First 50,000 | Last 10,000 |
| --- | ---: | ---: |
| Six weight matrices averaged at offset 519 | 47,675 | 9,609 |
| One string at offset 475 | 47,291 | 9,518 |

With the separately fitted offset and a single string, the validation count was 91 lower. The final string differs in at least 12 places from each parent. Its 54 characters, the offset and the operations to reconstruct and apply the weights are all in the file. We reproduced the exact bytes by rerunning the training script and verified the validation and official test scores on NumPy 2.0.2 and 2.4.6.

The [trainer](train_consensus.py) starts from the selected formula, initial offsets and seeds. It regenerates all six parents and the final string from the training files. It does not repeat the exploratory search over formulas. The 153-byte file runs on its own.

## How Trio works

Trio computes `X*g(g(X))`, where `g` is the NumPy gradient. The two gradient calls give six response maps. The first pair represents the difference between the two directional derivatives. The remaining four record the spatial changes in these derivatives. Multiplying by ink level gives more influence to pixels inside a stroke.

The inverse real Fourier transform mixes these maps and their spatial patterns. The first 3 × 3 block along the two spatial axes contains 54 features. For digit `k` and feature `j`, the weight is `((k+8)**7 * 1631) % symbol[j]`. The symbol is a printable ASCII number. For example, the first letter `C` gives a divisor of 67. Each of the 54 symbols selects ten weights. The entire program is 153 bytes, including the constants 8, 18, 7 and 1631.

### Learning three characters at once

Changing one symbol alters all ten scores. If three features are correlated, a useful change in a group of three might look bad when tried one character at a time. The trainer groups the 54 positions into 18 triplets. For each group it estimates the cost of 93³ = 804,357 combinations using the curvature of the training loss. It accounts for how much the other groups could compensate for a change. It then optimizes the shortlisted triplets together and checks the resulting candidates on actual training examples.

| Training stage | First 50,000 | Last 10,000 |
| --- | ---: | ---: |
| Individual characters | 47,113 | 9,478 |
| Joint triplets | 47,204 | 9,501 |
| Final single-character search | 47,223 | 9,501 |

The search for a decoding formula screened combinations of class ranges, powers, multipliers and signs. It used a Gaussian approximation to estimate whether the character vectors could preserve the differences between the correct digit and its competitors. The supplied trainer takes the selected formula as fixed and regenerates the full character string from the training images.

## How Tandem works

Tandem adds 683 to every value in the six maps, which shifts only the first feature. For a digit `k` and character value `c` it computes `(40000 / (k + 8)) % c`. For example, the first character is `1` with ASCII value 49, so the first weight for digit zero is `5000 % 49 = 2`. This formula uses ordinary floating-point arithmetic without integer overflow.

The trainer splits the 54 positions into 18 groups of three. It prepares a shortlist for each group and scores combinations across all 153 pairs of groups. A proposal can therefore change six characters at once. The trainer estimates the shift needed by each proposal, then counts overlapping intervals of correct predictions to refine the shift for the finalists. The training counts rose from 47,273 before this stage to 47,293 after it. The final program contains the 54 symbols and 99 bytes of Python, including the constants that define the weights and shift.

### How much does compression cost?

Run `python compression.py` with the two training files. It rebuilds two runs with the same reciprocal formula and different offsets. Their strings differ at 28 of the 54 positions. The experiment averages their scores after normalizing each feature vector to the same length. It then fits a single unconstrained matrix at the midpoint offset of 495 and tries to replace its 54 rows of digit weights with printable characters. All counts in this experiment come from the training set.

| Representation | First 50,000 | Last 10,000 |
| --- | ---: | ---: |
| Run with offset 365 | 47,260 | 9,496 |
| Run with offset 625 | 47,273 | 9,507 |
| Average of both sets of scores | 47,566 | 9,551 |
| One unconstrained matrix | 47,566 | 9,552 |
| Nearest character at each position | 37,646 | 7,548 |
| Joint search, final offset 533 | 47,142 | 9,485 |

The two-run average and unconstrained matrix both exceed the byte budget. The large drop from independent rounding shows how strongly the positions interact. Joint search recovers most of the loss, but the result is still weaker than the two starting models. These exploratory runs were excluded from official testing. The submitted Tandem model uses the separate procedure in `train_tandem.py`.

## How Ground works

Ground adds the background intensity `~X` to all six maps. For a uint8 image this is `255-X`. The constant part adjusts the zero-frequency feature. The negative ink term affects the other eight spatial frequencies in the same channel. The character for each feature selects ten weights by taking the remainder of 473 raised to powers 7 through 16, after signed 64-bit wraparound.

We estimated the cost of each decoding formula by repeatedly updating the probabilities of the 93 characters. At each position we accounted for the response of the other 53 positions to a change there. We shortlisted 42 of the 51,948 formula and sign combinations for this field and refined a subset using the training images. The inference script needs just the chosen formula and 54 characters.

We selected the checkpoint with the largest total number of correct predictions on both training partitions among the recorded improvements. At this point it had 56,830 correct out of 60,000. The first 50,000 supplied the weight updates. Because the remaining 10,000 influenced the stopping point, 95.37% is a selection score. The official test result is **94.86%**.

## How Offset works

Offset adds 561 to every element of Trio's response maps before the inverse transform. This changes just the zero-frequency coefficient, the first of the 54 features. It lets the classifier compensate for a common shift in the scores. Offset uses the same decoding formula as Phase, with its own 54 trained characters. The remaining 98 bytes include the offset.

For a fixed set of symbols, each digit score is a linear function of the offset. The offsets for which the correct digit beats all others form an interval for each image. The trainer counts how many of these intervals overlap at each integer by taking a cumulative sum of their endpoints. It alternates this calculation with the joint three-character search.

## How Phase works

The expression `X*g(g(X)-X/4j)` stores the horizontal and vertical derivatives in the real part of an intermediate field. The imaginary part holds the original ink intensity divided by four. A second gradient measures changes in the derivatives in one component and stroke edges in the other. Multiplying by X emphasizes ink pixels. The inverse transform combines these components with a quarter-cycle phase difference. It keeps the real output, so the two measurements share a single set of 54 coefficients.

One trained character corresponds to ten weights. For example, the first character `4` has ASCII value 52. The weight for digit `k` in this column is `(k+3)**4 % 52`. Each of the 54 characters can select one of 93 such vectors, omitting the quote and backslash. The remaining 99 bytes implement the entire inference procedure, including this decoding rule. To prevent a text editor or a Git checkout from adding a newline, preserve each submission as raw bytes.

The trainer uses an update inspired by [Vector Approximate Message Passing](https://arxiv.org/abs/1610.03082). It alternates a continuous estimate of the weights with a probability distribution over allowed characters. It then varies the amount of imaginary signal temporarily, allowing groups of characters to change together. A final search uses the exact factor 1/4. The trainer replays the selected search path from deterministic random number generator checkpoints and needs no stored weights.

### What the phase shift changes

Run `python ablation.py` with the two training IDX files. The program compares the same 10,000 validation images in two conditions. The first holds the 54 characters fixed and changes only the field. The second learns a separate, uncompressed linear model for each field. Only the first column uses the 153-byte model's weights.

| Field | Fixed characters | Retrained real weights |
| --- | ---: | ---: |
| No imaginary signal | 9,478 | 9,684 |
| Selected phase | **9,501** | 9,687 |
| Opposite phase | 9,361 | 9,684 |

The selected phase adds 23 correct predictions with these fixed characters. Refitting the real weights reduces the difference to three. This experiment measures how the stored weights interact with the features. It does not establish that this phase is optimal for other weight encodings.

## How Power and Residue work

The first gradient estimates changes in brightness. Multiplying by the background intensity gives more weight to the outer side of a stroke. A second gradient measures changes across those two directional channels as well as across the two spatial axes. Multiplication by ink intensity emphasizes the response inside the stroke.

The resulting array has shape (3, 2, 28, 28). The real inverse Fourier transform treats its final dimension as a half spectrum and gives a (3, 2, 28, 54) array. We keep a 3 × 3 spatial block across the six channels. Each of those 54 numbers gets one learned printable character.

- **Power** raises each character value to exponents 9 through 18 and multiplies by 564. It picks the largest dot product.
- **Residue** raises the ten integers 66 through 75 to power 19 and uses each character value as a divisor. The remainders form the digit weights. It picks the smallest dot product.

Both calculations intentionally use NumPy's signed 64-bit integer wraparound. Each character specifies an entire ten-dimensional vector. The trainer searches over characters jointly, using estimates of how a change in one symbol can offset a change in another. For example, features at zero-based positions 3, 4 and 5 are proportional to −2, 1 and 1. A coordinated three-character change can move the combined contribution by much less than any one of its edits.

## Research notes

We tried a second decision surface per digit, three-direction edge maps, complex-valued weights and a sign-invariant classifier. The complex-weight features reached 97.36% with unconstrained real weights on their real and imaginary components, but the strongest compressed version in this experiment reached 93.17%. These are validation scores only. A one-character alternative to Residue also reached 95.24% on validation after further exploration. We kept the original program frozen and did not score that variation on the official test.

We also tested coupled training runs inspired by [Baldassi et al., Robust Ensembles](https://arxiv.org/abs/1605.06444). While learning, groups of nine candidate strings were encouraged to choose similar digit-weight vectors. The coupling weakened near the end of the search. In a pilot with four decoding formulas, the best retained result after local refinement was 9,496 of 10,000 on validation. We did not submit this variant.

## Image preprocessing

[Validation results and experiments](PREPROCESSING.md) compare slant correction, centering and gamma correction. These transformations are separate from the submitted classifiers.

## Verify or retrain

Run from this directory. Place the uncompressed standard MNIST files in `data/`.

- `train-images-idx3-ubyte`
- `train-labels-idx1-ubyte`
- `t10k-images-idx3-ubyte`
- `t10k-labels-idx1-ubyte`

```sh
python verify.py
```

To score Consensus alone, run the following command from the same directory.

```sh
python -c 'import verify as v; v.verify("consensus.py", v.DATA, test=True)'
```

The verifier measures raw file size, rejects non-printable bytes and executes each program with a fresh namespace per image. Both validation and official test counts matched on NumPy 2.0.2 and 2.4.6.

All eight trainers use only the two training files. They can be run independently of the inference files. The reference fit used CPython 3.11.18, NumPy 2.4.6 and single-threaded Accelerate on Apple Silicon.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python train_consensus.py
python train_trio.py
python train_phase.py
python train_ground.py
python train_tandem.py
python train_offset.py
python train_power.py
python train_residue.py
cmp retrained_consensus.py consensus.py
cmp retrained_trio.py trio.py
cmp retrained_phase.py phase.py
cmp retrained_ground.py ground.py
cmp retrained_tandem.py tandem.py
cmp retrained_offset.py offset.py
cmp retrained_power.py power.py
cmp retrained_residue.py residue.py
```

All eight byte comparisons passed in the reference environment. Other BLAS implementations or floating-point reduction orders can change the path through the discrete search. The saved inference programs need no random state or training files.

## Integrity

| File | SHA-256 |
| --- | --- |
| `consensus.py` | `ea380c7ddc47e6c3f03278942f3689ca8358efd73c25f44197b60b9a803ac1a0` |
| `trio.py` | `b26f00b347eac785a58ee474e3326498aa3bb2df40ae56d95fafd1b7b1279eb9` |
| `offset.py` | `dc4608780b08c877c8707760415bf539f9ead64019d2ddb731d35b06c843e868` |
| `tandem.py` | `565b9ce181925ee023714cb2c375ada68e75f3ebf586bdfcbb62e77adb8330db` |
| `ground.py` | `f90e09ee9bc5e96f04c908e6afd4a69b071a2d0a08ac4d262cda106b21d83456` |
| `phase.py` | `d7afb35f5eeca2d083fd8691227c441df70b5704de4a8c62d119a0a64240d898` |
| `power.py` | `eee0572860e6864c8d37032dec7adbb488d0ba66d200648aa7c14b2a5583a3eb` |
| `residue.py` | `a250b6be8aeb5a6ed0116e1cd0ca58045686d1a501dd24d4db71552c90ef5b39` |

To check the uncompressed inputs, run `shasum -a 256 -c data.sha256` from this directory. The dataset itself is excluded from the archive.
