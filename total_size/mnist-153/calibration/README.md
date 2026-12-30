# Calibrating the 153-byte partial refit

[Complete programs](../../README.md) · [日本語](NOTES.ja.md) · [Trainer](train.py) · [Results and hashes](results.json)

**The original partial refit scored highest on both tests.** We [froze the six programs and the primary comparison](https://github.com/KantoYamamoto/mnist-lab/commit/2acf74345e653cc0502247718d5be5f47cf05eae) before evaluating the five new variants. Every program fits in 153 printable ASCII bytes.

| Weights | Offset rule | Offset | Fit / 50,000 | Dev / 10,000 | MNIST | Extra QMNIST |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Partial refit](../mimo/trial_refocus.py) | Fixed | 475 | 47,349 | 9,533 | **95.35%** | **94.656%** |
| [Partial refit](refit_hits.py) | Most correct | 469 | 47,356 | 9,532 | 95.31% | 94.648% |
| [Partial refit](refit_margin.py) | Margin loss | 478 | 47,350 | 9,535 | 95.31% | 94.640% |
| [Crossover](crossover.py) | Fixed | 475 | 47,303 | 9,554 | 95.13% | 94.516% |
| [Crossover](crossover_hits.py) | Most correct | 462 | 47,320 | 9,551 | 95.11% | 94.466% |
| [Crossover](crossover_margin.py) | Margin loss | 469 | 47,318 | 9,552 | 95.08% | 94.492% |

Changing only the offset from 475 to 478 was the primary comparison. It fixed two MNIST mistakes and introduced six. On the 50,000 additional QMNIST images it fixed 18 and introduced 26.

The crossover at 475 gained 21 hits on the development split. On official MNIST it fixed 87 errors and introduced 109. The development split had already influenced the choice of characters, so the apparent gain there was an unreliable guide to performance on new images.

## What changes

The offset adds a constant to all six input maps before the inverse Fourier transform. Only the first feature shifts. Its ten weights differ, so this adjusts the ten digit scores by different amounts. The trainer checks every integer from 450 through 500 on the first 50,000 training images. One rule maximizes correct predictions. The second also rewards a clear lead over the nearest competing digit, using the [existing margin loss](../train_consensus.py) with parameters in [train.py](train.py).

The crossover changes five characters at positions 5, 18, 40, 41 and 54. The partial refit and PDA differ in 11 positions. Features 5 and 6 have equal coefficients in the mathematical transform, so we swap those two PDA characters to align a shared letter. That leaves nine binary choices plus three choices for the final character, where we also allow Consensus. Of the 1,536 combinations at offset 475, we select the one with the most hits on the last 10,000 training images.

The crossover search reconstructs a candidate discovered during broader experiments with augmented images and joint character edits. The development split influenced that search and has been used many times. Its scores measure selection performance. All five new files include the NumPy import, transform, 54 characters and decision rule in 153 printable ASCII bytes.

## Reproduce the selection

From [total_size/mnist-153](../README.md#reproduce-the-result), with the two uncompressed training files in `data/`, run the following command. The trainer checks each complete program on the development split one image at a time and compares the rebuilt bytes to the saved files.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m calibration.train
```

## Verify the tests

From the repository root, run the [verifier](../../standalone/verify.py) with Python 3.11 and 64-bit NumPy integers. It checks source hashes, individual predictions against the saved prediction digests, and the numbers of errors fixed and introduced relative to the original partial refit. The QMNIST comparison excludes the reconstructed MNIST test set.

```sh
python -B -m total_size.standalone.verify --calibration --extra
```
