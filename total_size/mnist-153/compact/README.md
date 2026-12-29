# What happens below 153 bytes?

[MNIST Lab](../../../README.md) · [Complete programs](../../README.md) · [日本語](NOTES.ja.md) · [153-byte MIMO reference](../mimo/README.md) · [Validation code](verify.py)

Our [140-byte program](fourier140.py) classifies **9,318 of 10,000** digits on the training holdout. It fits the 140-byte budget and needs 182 more correct digits on this split to reach 95%. The [published 147- and 149-byte programs](../../standalone/README.md) start with public weights. Here, every run starts with the first 50,000 MNIST **training** images and labels. No earlier program supplies its characters.

## Results

Each program takes a single raw image in `X` and leaves its decision in `p`. All sizes include the import, image transform, learned characters and final decision. Every score in this table uses the **last 10,000 training images**. These examples have been used for comparing methods. We kept the official MNIST test set out of this study.

| Program | Bytes | Change | Correct out of 10,000 |
| --- | ---: | --- | ---: |
| [Fourier, 2 × 4](fourier140.py) | 140 | 48 characters and fourth-power remainders | 9,318 |
| [Fourier](fourier145.py) | 145 | Shorter complex transform | 9,281 |
| [One-digit exponent](short146.py) | 146 | Start at the ninth power | 9,449 |
| [PDA](pda147.py) | 147 | Start at the eleventh power | 9,440 |
| [Combined PDA](combined147.py) | 147 | Recompress six PDA runs | 9,448 |
| [Input, powers 11–20](powers149.py) | 149 | Add the image before the transform | 9,433 |
| [Input, powers 10–19](ink149.py) | 149 | Add the image and maximize scores | 9,466 |
| [Inverted input](complement149.py) | 149 | Add the complement of the image | 9,451 |
| [One-digit base](student_base.py) | 152 | Search for a shorter power decoder | 9,460 |
| [Fourth powers](student_fourth.py) | 152 | Shorten the decoder and fit a constant | 9,479 |
| [Inverted input with remainders](student_contrast.py) | 152 | Keep the decoder and replace the constant | 9,491 |
| [Reference PDA](../mimo/candidate_covariance.py) | 153 | Original 47-based decoder and constant 475 | 9,531 |

The 152-byte model with inverted input missed the validation target by nine images. Results on this split cannot establish how many images a program would classify correctly on the official test.

## Saving five bytes with 48 characters

The [trainer](train_fourier140.py) keeps two horizontal frequencies and four vertical frequencies in each of six channels. The 145-byte program used a 3 × 3 block, so this saves six characters. We spend one byte on a different weight formula. For each ASCII value `c`, digit `k` gets weight `(k + 3)**4 % c`. The program takes the largest complex score, with NumPy comparing the real part first.

We tried several layouts and formulas on the training split. With the final formula, random seeds 11, 27 and 43 gave 9,286, 9,318 and 9,264 correct predictions. Seed 27 had the lowest loss on the first 50,000 images. The trainer checks that the submitted code and the faster real-valued projection agree on every holdout image. Unrestricted weights on the same 48 features reach 9,638, a gap of 320 images. The 37-image gain over the 145-byte program compares two complete runs with different features, weights and searches.

## Where does accuracy go?

**Feature extraction.** The [145-byte trainer](train_fourier145.py) switches from `irfftn` to `fftn`. This saves two characters and changes the frequency grid. Its fast training pass uses real score components. NumPy compares complex scores by real part first. We verified the complete program on every validation image, including any ties.

On Apple Silicon, NumPy 2.0.2 issued warnings during complex matrix multiplication in the 145-byte program. Every score was finite on the 10,000 images. Summing elementwise products gave identical predictions. NumPy 2.4.6 gave the same predictions without warnings. The verifier reports repeated warnings as counts.

**Weight recovery.** The [146-byte trainer](train_short146.py) saves one character in `c_[9:19]` compared with `c_[11:21]`. All printable characters raised to the ninth power still fit in a signed 64-bit integer. Some later powers wrap. The resulting weight table has less variation for digit zero, the class that uses the ninth power. We alternate the original initializer with the [covariance initializer](../mimo/train_pda.py) and choose among six runs by training hits.

**Recompression.** The [147-byte trainer](train_pda147.py) fits six PDA strings and selects one by training loss. The [combination experiment](combine_pda147.py) makes five attempts to fit a string to mixtures of existing runs, adding each new string to the pool. The [149-byte trainer](train_ink149.py) uses four starts per image transform and two further compression attempts. The average of several weight matrices costs more than the byte budget. It helps measure the loss of accuracy when converting back to one legal program.

| Model | Average of several fits | Selected single program | Difference in correct answers |
| --- | ---: | ---: | ---: |
| 146 B | 95.56% | 94.49% | 107 |
| 147 B, combined | 95.49% | 94.48% | 101 |
| 149 B, inverted input | 95.72% | 94.51% | 121 |
| 152 B, inverted input | 95.69% | 94.91% | 78 |

**Shorter decoder.** We [screened](train_base.py) 110 combinations of one-digit bases, exponent ranges and signs. We tried two starts each for the four lowest screening losses. The selected program uses powers of 5 starting at 7.

**One byte below the reference.** The [152-byte trainer](train_152.py) compares two ways to save a character. In one, the weights are remainders of the fourth powers of integers 3 through 12. In the other, `+~X` replaces `+475`. For unsigned bytes that adds 255 minus the ink intensity at each pixel. The program keeps the original remainder decoder. Each version fits six initial strings. We also try four recompressions for the inverted input and use training loss to select a program. The budgets differ, so the table compares complete recipes.

## Reproduce

From the repository root, follow the [data instructions](../README.md#reproduce-the-result) to obtain the two uncompressed training files. Only the two files beginning with `train-` are required. Run these commands from `total_size/mnist-153/`.

```sh
shasum -a 256 -c compact/classifiers.sha256
python -B -m compact.verify
```

Use a working copy to repeat training because each command regenerates its own outputs. The commands are independent. The combination experiment rebuilds its parents. We used CPython 3.11.18, NumPy 2.4.6 and single-threaded Accelerate on Apple Silicon. Numerical differences in other environments can change the search path.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m compact.train_fourier140
python -B -m compact.train_fourier145
python -B -m compact.train_short146
python -B -m compact.train_pda147
python -B -m compact.combine_pda147
python -B -m compact.train_ink149
python -B -m compact.train_base
python -B -m compact.train_152
shasum -a 256 -c compact/classifiers.sha256
```
