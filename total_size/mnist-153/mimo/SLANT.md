# Can a compact model learn from straightened handwriting?

The input to the final classifier remains the original 28 × 28 image. This experiment changes how the continuous weights are learned before compressing them into 54 symbols.

- **Raw.** Fit ten scores to the unmodified images.
- **Paired.** Fit on the original images and a second copy with 25% of each digit's estimated horizontal slant removed.
- **Distilled.** Fit a teacher on fully corrected digits. Train the student on unmodified images using 60% of the original one-hot target and 40% of the teacher's class probabilities at temperature 1.5.

The compact models all use the same symbol decoder, search budget and final offset calibration. The symbol search always evaluates the raw training images. No slope estimation is needed at inference. Each condition has four individual fits using the same paired seed IDs and initial offsets (50, 395), (44, 418), (59, 492) and (56, 432). This is a matched comparison of individual runs. The published Consensus classifier additionally combines six fits.

Only the first 50,000 training images enter fitting. We select one program per condition by the most training hits, storing all three programs before checking performance on the final 10,000 training images. The validation split has been used in earlier research. No official test files are required.

## Results

The validation counts below come from direct execution of the three selected classifiers. Each contains 153 printable ASCII bytes, with all learned symbols and no trailing newline.

| Training | Seed ID | Final offset | Training hits / 50,000 | Validation hits / 10,000 | Mean validation accuracy across four runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 50 | 403 | 47,285 | 9,505 | 95.12% |
| Paired | 59 | 487 | 47,285 | 9,496 | 94.77% |
| Distilled | 56 | 422 | 47,226 | 9,520 | 94.83% |

The selected distilled classifier gained 15 correct answers over the selected raw classifier. However, it only won one of four matched comparisons. Its average dropped by 0.29 percentage points. These runs provide no evidence of a consistent improvement.

| Seed ID | Raw | Paired | Distilled |
| --- | ---: | ---: | ---: |
| 50 | 9,505 | 9,450 | 9,476 |
| 44 | 9,512 | 9,477 | 9,446 |
| 59 | 9,528 | 9,496 | 9,490 |
| 56 | 9,502 | 9,486 | 9,520 |

## Reproduce

Run from `total_size/mnist-153/` with the uncompressed training files in `data/`.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m mimo.slant
```

The script writes `slant_raw.py`, `slant_paired.py` and `slant_distilled.py`. It executes each selected program on every raw validation image, in a fresh namespace with only X supplied. The search path can vary with floating-point rounding.
