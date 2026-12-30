# Calibrating the 153-byte partial refit

[Complete programs](../../README.md) · [Partial refit](../mimo/README.md) · [Rebuild the candidates](train.py)

**Primary comparison.** Keep all 54 characters of the partial refit and change the additive offset from 475 to 478 using a margin loss. We will compare these two frozen programs on the official MNIST test and the 50,000 additional QMNIST images. We will also report the four other conditions below, including any regressions.

| Weights | Offset rule | Offset | Fit / 50,000 | Development / 10,000 |
| --- | --- | ---: | ---: | ---: |
| [Partial refit](../mimo/trial_refocus.py) | Fixed | 475 | 47,349 | 9,533 |
| [Partial refit](refit_hits.py) | Most correct | 469 | 47,356 | 9,532 |
| [Partial refit](refit_margin.py) | Margin loss | 478 | 47,350 | 9,535 |
| [Crossover](crossover.py) | Fixed | 475 | 47,303 | 9,554 |
| [Crossover](crossover_hits.py) | Most correct | 462 | 47,320 | 9,551 |
| [Crossover](crossover_margin.py) | Margin loss | 469 | 47,318 | 9,552 |

## What changes

The offset adds a constant to all six input maps before the inverse Fourier transform. Only the first feature shifts. Its ten weights differ, so this adjusts the ten digit scores by different amounts. The trainer checks every integer from 450 through 500 on the first 50,000 training images. One rule maximizes correct predictions. The second also rewards a clear lead over the nearest competing digit, using the [existing margin loss](../train_consensus.py) with parameters in [train.py](train.py).

The crossover changes five characters at positions 5, 18, 40, 41 and 54. The partial refit and PDA differ in 11 positions. Features 5 and 6 have equal coefficients in the mathematical transform, so we swap those two PDA characters to align a shared letter. That leaves nine binary choices plus three choices for the final character, where we also allow Consensus. Of the 1,536 combinations at offset 475, we select the one with the most hits on the last 10,000 training images.

The crossover search reconstructs a candidate discovered during broader experiments with augmented images and joint character edits. The development split influenced that search and has been used many times. Its scores measure selection performance. All five new files include the NumPy import, transform, 54 characters and decision rule in 153 printable ASCII bytes.

## Reproduce the selection

From [total_size/mnist-153](../README.md#reproduce-the-result), with the two uncompressed training files in `data/`, run the following command. The trainer checks each complete program on the development split one image at a time and compares the rebuilt bytes to the saved files.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m calibration.train
```
