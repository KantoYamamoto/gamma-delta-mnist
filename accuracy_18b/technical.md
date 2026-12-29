# How 18 bytes describe ten digits

[Accuracy at 18 bytes](README.md) · [日本語](technical.ja.md) · [Model](18B.bin) · [NumPy source](model.py) · [Animation](../assets/numpy18.gif)

The model saves ten drawing instructions as numbers. At startup it turns each number into a curve and draws six variations of it. During inference it compares the input with each digit's reference in two feature spaces.

The [transformed version](#varying-the-guides) keeps the file and both feature spaces fixed. The animation and the original algorithm below describe the baseline.

![Ten unperturbed curves. Above each curve is its class, below it the 20-bit generator ID.](../assets/numpy18-guides.png)

Notice the unusual **4**. A reference earns its place by helping separate classes. It can look different from a typical handwritten example.

## Decoding the 144 bits

Here is the complete learned file in hexadecimal, read from left to right, most significant bit first.

```text
f10a8093e459fd1c3f8f8ed8ef040df2e531
```

| Field | Bits | Decoded value |
| --- | ---: | --- |
| Shared prefix | 7 | 120 |
| Half multiplier | 13 | 4,264, giving the odd multiplier 8,529 |
| Short pair | 3 | 0, selecting digits 0 and 1 |
| Scoring profile | 1 | 0, selecting 192 axes and a 25% mixture weight |
| Two short IDs | 2 × 8 | 147 and 228 |
| Eight offsets | 8 × 13 | 2,879 · 5,232 · 8,135 · 6,381 · 4,574 · 259 · 3,991 · 1,329 |

The [20-byte γM model](../model_size/technical.md) spends 14 bits on each of ten offsets and 20 bits on a shared header. Here the header is still 20 bits. Two eight-bit IDs and eight 13-bit offsets cost 120 bits, freeing 20 bits. Four specify the pair and scoring profile. That leaves a saving of **16 bits**, or two bytes.

The pair field chooses one of five adjacent pairs, starting at 0, 2, 4, 6 or 8. The two short IDs are stored directly. The other eight must share the same leading seven bits after multiplication modulo 2²⁰. The constraint limits the curves the search can select together.

For **2**, the first offset is 2,879. The decoder reconstructs the transformed ID as `120 × 8,192 + 2,879 = 985,919`. Multiplication by 8,529 permutes the 20-bit IDs because the multiplier is odd. Reversing that permutation recovers the curve labeled **114,575** above.

## From a curve to a prediction

1. **Draw.** Each ID seeds a sequence of pen turns and step lengths. A natural cubic spline connects the resulting points. Three pairs of opposite perturbations give six versions, drawn with a round nib on 28 × 28 pixels. Each reference uses the average feature vector across the six versions.
2. **Compare shapes.** The first descriptor corrects slant and scale, then measures orientations, ink, enclosed regions and open gaps in 25 cells. A transform computed from 2,048 synthetic curves reduces the influence of features that change with pen jitter. This gives a 250-dimensional vector.
3. **Compare handwriting variations.** The second descriptor uses six orientation and nine background measurements per cell. The model draws 4,096 pairs of synthetic strokes to identify axes that separate shapes while staying stable within a pair. It projects the 375 measurements onto the leading 192 axes.
4. **Combine.** Both comparisons use cosine similarity. For each digit, the score is `0.75 × shape + 0.25 × paired`. The highest score wins. The bars in the [GIF](../assets/numpy18.gif) show the scores rescaled within each frame. The central grid groups contributions to the winning score by region.

## When the two comparisons disagree

The examples use zero-based MNIST test indices. Each row shows the two leading candidates after combining the scores. The numbers are raw similarities rounded to five decimal places.

| | Test image 95 · actual 4 | Test image 92 · actual 9 |
| --- | --- | --- |
| Input | ![A handwritten 4](../assets/test-95.png) | ![A handwritten 9](../assets/test-92.png) |
| Candidates | 4 vs. 6 | 4 vs. 9 |
| Shape | 0.08286 vs. 0.10675 | 0.45565 vs. 0.40612 |
| Paired | 0.26193 vs. 0.17892 | 0.47807 vs. 0.57057 |
| Combined | **0.12763** vs. 0.12479 | **0.46126** vs. 0.44723 |

On image 95 the second comparison changes the prediction from 6 to **4**. On image 92 it favors the correct digit, 9, but the shape score still gives **4** the lead.

## What the NumPy port preserves

The [inference source](model.py) takes 17,517 bytes and imports only NumPy. All fixed generators, startup computations, libraries and memory are outside the 18-byte count. Initialization took about five seconds on the test Mac. Reuse a single classifier for multiple images.

The port solves the natural spline equations directly, replaces the C rasterizer and feature extractors with array operations, and applies a separable Gaussian blur. It uses a Cholesky factor to convert the generalized eigenvalue problem into a symmetric one for `numpy.linalg.eigh`. Accumulating votes in pixel order preserves the original single-precision rounding.

| Dataset | Correct | Predictions changed from the C/SciPy version |
| --- | ---: | ---: |
| MNIST test | 9,548 / 10,000 (95.48%) | 0 |
| Additional QMNIST test | 47,484 / 50,000 (94.968%) | 0 |
| MNIST training split, compatibility check | 57,019 / 60,000 | 0 |

The original search used the first 50,000 training images for fitting and the remaining 10,000 for validation. Earlier experiments had already reported scores on the public benchmarks. The port uses the original 18 bytes unchanged. This repository includes the decoder and verifier for that file. The exploratory curve search for this variant is not included.

[Run the checks](../README.md#verify-the-predictions) on CPython 3.11 and NumPy 2.4.6. We checked all 120,000 predictions on Apple Silicon. Floating-point intermediates can differ across platforms. The [recorded hashes](../results.json) cover one byte per prediction in dataset order. The additional QMNIST evaluation skips the first 10,000 reconstructed MNIST images.

[Rebuild the figures](../demo/README.md) · [MNIST image credits](../README.md#credits)

## Varying the guides

The [new scorer](transformed.py) draws the same six examples per digit. Before calculating their reference features it generates 12 additional sets. Each combines a slope parameter of ±0.12 or ±0.22 with a width adjustment of −0.6, 0 or +0.6. To thin or thicken a stroke, move each pixel 60% toward the minimum or maximum of the pixel and its four axial neighbors. For centered output coordinates `(x,y)`, sample `(x + s*y, y - s*x)` by bilinear interpolation with a black border. This rotates the reference and shrinks it slightly.

For each digit separately, keep the original 75/25 blend of the two similarities in every view. Add that digit's original score to its maximum score over all 13 views, then take the highest-scoring digit. A variant that fits one digit well does not have to fit all ten. Only the reference drawings change, so one input feature extraction still suffices.

| MNIST training subset | Original | Transformed | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: |
| First 4,000, for design | 3,814 | 3,835 | 37 | 16 |
| Last 10,000, for comparison | 9,540 | 9,570 | 70 | 40 |

On the first 4,000 we compared changing orientation, width, horizontal stretch, and combinations, along with different score blends. In a separate experiment we changed only the exponent in the sketch projection from `-.55/2` to `-.75/2`. That raised the count from 4,297 to 4,304 on the first 4,500 but lowered it from 9,540 to 9,530 on the last 10,000. We retained the original exponent. These are development comparisons for an existing payload. The original curve search also used the last 10,000 for validation.

The [training-only check](verify_transformed.py) verifies both sets of predictions. For the frozen test scores, source sizes and commands see the [comparison](README.md). The transformation settings are part of the Python source. No new learned file is shipped.
