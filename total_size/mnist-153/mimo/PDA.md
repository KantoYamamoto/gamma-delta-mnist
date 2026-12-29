# Can soft interference cancellation help fit the symbols?

The [MIMO PDA detector study by Fricke et al. (2005)](https://people.ece.ubc.ca/janm/Publications/jour_jwcn05.pdf) motivated this experiment. We treat the 54 learned character positions as mutually interfering streams. For each position the alphabet consists of 93 printable characters, each selecting ten centered class weights. The goal is to retain the digit decisions of a real-valued classifier fitted to the first 50,000 MNIST training examples.

The detector lives entirely in training. Every candidate uses the same 153-byte inference template, including offset 475 and the signed 64-bit powers of 47. We compared four initializations, keeping the subsequent training procedure fixed.

- **Control** uses the single-parent initializer from `train_consensus.py`. The published Consensus result separately distills six parents.
- **Constant** estimates and subtracts the average contribution of the other characters in the local curvature of the training loss. It updates a distribution over all 93 symbols at each position in 47 rounds with a common noise schedule.
- **Scalar** uses the same settings as Constant but increases the noise estimate at positions affected by uncertain neighbors. Each neighbor contributes its scalar symbol variance weighted by the strength of the interaction between the two positions.
- **Covariance** uses a ten-by-ten covariance for each uncertain character. Every fourth round it averages the within-trial covariances, estimates the correlations in the combined observation and removes the focal letter’s own covariance before scoring its 93 candidates. It uses separate regularization settings selected on fitting data. This comparison measures the full initialization recipe. Only Scalar versus Constant isolates one change.

All initializers generate 87 candidates and apply 22 sweeps of the same discrete optimizer. The column called initial below follows these sweeps. We then use the same 17 rounds of `homeostasis` and 34 rounds of `make`. The seeds are 11, 27 and 43. The lowest fitting loss over these three runs selects a single candidate per method. The last 10,000 training images are used only for validation in this experiment. The training script does not open the official test split. A separate [evaluation](results/frozen.txt) covers only the frozen covariance program.

## Validation

Counts are correct answers among the last 10,000 training images. We reran the selected program for each method in a fresh Python namespace per image, supplying only the image as `X`.

| Method | Initial mean | Seed 11 | Seed 27 | Seed 43 | Final mean | Selected seed | Selected result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 94.72% | 9,514 | 9,482 | 9,492 | 94.96% | 27 | 9,482 |
| Constant | 94.25% | 9,487 | 9,487 | 9,491 | 94.88% | 27 | 9,487 |
| Scalar | 94.21% | 9,479 | 9,428 | 9,499 | 94.69% | 43 | 9,499 |
| Covariance | 94.64% | 9,491 | 9,486 | 9,531 | 95.03% | 43 | 9,531 |

The [covariance candidate](candidate_covariance.py) correctly classified 47,329 of the first 50,000 and 9,531 of the remaining 10,000. It led the selected control by 49 images. Averaged across the three seeds, the lead was about seven images. With three runs and separate regularization schedules, these results are exploratory. The 95.31% score is for the training holdout.

## Follow-up

We kept these settings in nine more paired fits. The covariance procedure won four and lost five. The [replication log](results/replicate.txt) gives the training and validation counts, and the [summary](README.md#how-repeatable-is-the-gain) includes all twelve pairs. Only the first three seeds participated in selecting a program.

## Reproduce

Run in `total_size/mnist-153/` with the [shared NumPy trainer](../train_consensus.py) and the original uncompressed `data/train-images-idx3-ubyte` and `data/train-labels-idx1-ubyte`. Reference environment was Python 3.11.18 and NumPy 2.4.6 on Apple Silicon. A different BLAS can change the discrete search path.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m mimo.train_pda
```

The script regenerates four `candidate_*.py` files and checks each selected count. It requires no existing weight files.
