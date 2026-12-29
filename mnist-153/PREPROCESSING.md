# Does correcting the image help?

All scores below use the last 10,000 MNIST **training** images. No official test images or labels were loaded. This is an exploratory comparison on the same validation split used to select Consensus.

| Input | Frozen Consensus | Refit, unrestricted weights |
| --- | ---: | ---: |
| Original | 9,518 | 9,710 |
| Gamma 0.8 | 9,533 | 9,713 |
| Gamma 1.25 | 9,503 | — |
| Remove 25% of the slant | 9,465 | 9,733 |
| Remove 100% of the slant | 9,457 | 9,763 |
| Increase the slant by 25% | 9,384 | — |
| Move the center of mass to (13.5, 13.5) | 9,079 | — |

Correcting the slant cost the frozen model 61 correct answers. Relearning the classifier on corrected inputs gained 53 against the corresponding unrestricted baseline. This suggests that deskewing is worth evaluating during training. The refit scores do not establish that a 153-byte implementation can achieve these gains.

The highest score with frozen weights came from gamma 0.8, which lightens intermediate gray values. It repaired 30 errors and introduced 15. Inserting `X=rint(255*(X/255)**.8);` after the NumPy import reproduced the same 9,533 correct answers in 177 bytes. Only the original Consensus model meets the 153-byte budget in this comparison.

## Method

Deskewing estimates how far the handwritten stroke drifts horizontally per row. For pixel coordinates x and y weighted by ink intensity, the slope is Cov(x,y) / Var(y). Each row shifts horizontally by the negative slope times its displacement from the image's ink centroid. We scale this correction by the indicated fraction. Resampling uses linear interpolation with black padding, then rounds to 8-bit pixels. Centering uses the same interpolation along both axes.

Each unrestricted fit learns a fresh matrix of 54 by 10 real weights from the first 50,000 training images, using the same transformation during training and validation. All fits use offset 475, the normalized features from `train_consensus.py`, 180 optimization steps and regularization 0.00038.

## Reproduce

Run alongside `consensus.py` and `train_consensus.py`, with the uncompressed training IDX files in `data/`. The reference run used NumPy 2.4.6 and single-threaded Accelerate.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python preprocess.py
python preprocess_refit.py
```
