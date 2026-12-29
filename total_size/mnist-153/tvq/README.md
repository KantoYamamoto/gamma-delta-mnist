# Can trainable vector quantization improve a 140- or 153-byte classifier?

[Complete programs](../../README.md) · [日本語](NOTES.ja.md) · [Trainer](train.py) · [Verifier](verify.py)

**TVQ helped with the first conversion to characters. The existing programs still led after search.** We trained on the first 50,000 MNIST training examples and measured accuracy on the remaining 10,000. This development set has been reused. We did not run the new programs on the official MNIST test or QMNIST.

| Method | 140 B, correct / 10,000 | 153 B, correct / 10,000 |
| --- | ---: | ---: |
| Round each teacher vector to its nearest character | 5,569 | 7,482 |
| Optimize the character choices with TVQ | 8,338 | 8,899 |
| Round, then search over complete strings | 9,257 | 9,482 |
| TVQ, then run the same search | [9,288](tvq140.py) | [9,494](tvq153.py) |
| Existing program | [**9,329**](../compact/tabu140.py) | [**9,533**](../mimo/trial_refocus.py) |

The two linked TVQ programs are self-contained. Supply one `uint8` image in `X` and read the digit from `p`. They use the existing feature extractors, arithmetic decoders and decision rules. Only the 48 or 54 characters in the bytes literal change. Each program includes its own NumPy import and ends without a newline.

## What changed during training

[Trainable Vector Quantization for Large Language Models, `3.3](https://arxiv.org/html/2610.41822v1#S3.SS3) uses real-valued weights to learn discrete indices. We applied equations (3) and (5) to one classifier with a fixed codebook. There are no additional continuous parameters to fine-tune at inference. This experiment uses the TVQ update with independent indices. It does not use QTIP's trellis.

1. Train a full-precision linear teacher on the same image features. Rescale its weights to standard deviation 0.5, matching the scale of the codebook.
2. Keep a real vector of ten class weights for each position. Of 95 printable ASCII characters, the quote delimiter and backslash require escaping. For each position, find the closest of the 93 legal vectors by squared Euclidean distance. At 153 B two pairs of characters decode to duplicate vectors.
3. Calculate the ten scores with the **hard** character choices. Minimize their mean absolute difference from the teacher's scores. The straight-through estimator passes the gradient on these discrete weights directly to the persistent real matrix. Individual updates can accumulate until a character changes.
4. Take 1,600 Adam steps using batches of 1,024 images and a cosine learning rate starting at 0.004. Reproject after every step. Compare the initial string and every 25th step on all 50,000 fitting images. Keep the string with the smallest reconstruction error for each seed.
5. For the two search arms, run [the same discrete refinement](../mimo/train_pda.py) with the same seed and iteration counts. This controls the search budget. TVQ adds the gradient steps. Choose the final string per arm by the existing fitting loss for that byte budget.

## How consistent was the difference?

Every number below is a count on the same training holdout. The selected seed for the rows with search was 11 at 140 B and 43 at 153 B. For TVQ alone it was 27 at both sizes. Each selection used fitting data only.

| Budget and start | Seed 11 | Seed 27 | Seed 43 | Mean accuracy |
| --- | ---: | ---: | ---: | ---: |
| 140 B · rounding + search | 9,257 | 9,231 | 9,234 | 92.41% |
| 140 B · TVQ + search | 9,288 | 9,228 | 9,189 | 92.35% |
| 153 B · rounding + search | 9,410 | 9,452 | 9,482 | 94.48% |
| 153 B · TVQ + search | 9,436 | 9,449 | 9,494 | 94.60% |

At 140 B the selected run gained 31 images over rounding with search, but the mean fell by 5.7 images. At 153 B the selected run gained 12 and the mean gained 11.7. Three runs are too few to conclude that either difference is stable. The existing programs had different training histories and serve as performance references.

### Starting from the existing programs

Fitting the teacher from these starting strings improved score reconstruction but reduced accuracy to 9,223 and 9,216 respectively. Under a robust classification objective the optimizer visited 60–62 distinct strings at the recorded checkpoints in each run. The lowest fitting loss was always the starting string. Reproducing the teacher's scores and preserving the winning digit are different objectives.

### A joint projection at 140 bytes

The [additional experiment](joint.py) ranks combinations using local loss curvature, including pair changes and short-term exclusions. We screened 12 PDA initializations by fitting loss and ran 55 rounds on the best four. Seed 187 won on the fitting set. As a follow-up control we replayed that seed with no continuous state carried between updates.

| Seed 187 | Fit / 50,000 | Holdout / 10,000 |
| --- | ---: | ---: |
| Starting string | 45,954 | 9,284 |
| Retain 28% of the latent matrix at each proposal | 46,030 | 9,282 |
| Reset to the current discrete weights before each update | 46,054 | 9,306 |

The continuous state did not help in this comparison. All three results were below the previous 9,329 on the holdout.

## Reproduce

Use [the two uncompressed training files](../README.md#reproduce-the-result) and run from `total_size/mnist-153/`. We used CPython 3.11.18, NumPy 2.4.6 and single-threaded Accelerate on Apple Silicon. Floating-point differences can alter the search path.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest tvq.test_train
python -B -m tvq.verify
python -B -m tvq.train 140
python -B -m tvq.train 153
python -B -m tvq.joint
```

The verifier rebuilds every saved program and checks each distinct program one image at a time, comparing the full prediction hashes in [results140.json](results140.json) and [results153.json](results153.json). A star marks the run selected by the fitting criterion. Each training command also checks agreement with the fast feature calculation and compares the new results with the records. Use `--save` only in a working copy if you want to replace those files and the selected program.
