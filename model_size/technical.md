# How γM and ΔM fit in 20 and 29 bytes

[Model size](README.md) · [日本語](technical.ja.md) · [18-byte NumPy model](../accuracy_18b/technical.md)

What can a classifier reconstruct from a few bytes? **γM** redraws ten curves, one for each digit. **ΔM** regenerates a table of possible weights and selects eighteen rows. Both approaches spend computation at startup to keep the learned file small.

| | γM (Gamma M) | ΔM (Delta M) |
| --- | --- | --- |
| Learned file | [20 bytes](sketch/model.bin) | [29 bytes](paired/model.bin) |
| What training selects | Ten curve IDs and a shared encoding | A seed and eighteen weight indices |
| What the runtime builds | Ten digit prototypes and a similarity metric | Eighteen feature axes and a weight matrix |
| What one image needs | 250 measurements and ten dot products | 375 measurements, a projection and ten dot products |

The byte count covers every byte of each `model.bin`. Each file depends on its own inference program. The programs contain the feature definitions, fixed random generators, deformation settings and numerical routines. Their source, dependencies, generated tables and working memory are outside the count. For scale, the inference source alone (`model.py` and the corresponding C feature extractor) takes 9,746 bytes for γM and 7,783 bytes for ΔM in this version.

## γM · A curve for each digit

The γ in γM refers to a parametric curve γ(t). A 20-bit ID seeds a generator that chooses step lengths and turns. The resulting points define a natural cubic spline. This gives the trainer 1,048,576 possible paths to search.

![Digit labels, unperturbed curves and the corresponding decoded IDs](../assets/guides.png)

Look at the curve for **4**. Training rewards a curve that helps distinguish its class from the others, even when the curve looks unusual. These are the original paths before the six variations described below.

### Saving five bytes

Ten unrestricted IDs would take 200 bits. The [trainer](sketch/train.py) chooses the paths **together with their encoding**. It looks for an odd multiplier `m` such that all ten transformed IDs share the same six leading bits.

```text
transformed = (m × ID) mod 2²⁰
            = group × 2¹⁴ + offset
```

The [decoder](sketch/model.py) reads the 160-bit file in big-endian order, starting with the most significant bit.

| Field | Bits | Meaning |
| --- | ---: | --- |
| Group | 6 | Common prefix of the ten transformed IDs |
| Half multiplier | 14 | Reconstruct m as 2 × this value + 1 |
| Offsets | 10 × 14 | Low bits for digits 0 through 9, in order |

```text
4b296c2cefe7bf84e06a57a4c0888b7c8cf87dd7
```

For digit **0**, the first 20 bits (`0x4b296`) give group 18 and half multiplier 12,950. The next 14 bits give offset 12,467. The transformed ID is 18 × 16,384 + 12,467 = 307,379. Since 25,901 is odd, multiplication by it permutes the 20-bit IDs. Reversing that permutation recovers ID **842,079**.

The shared prefix saves 54 bits across the ten IDs. Storing the multiplier costs 14 bits, leaving a net saving of 40 bits. The cost is a constraint on which ten paths the trainer can choose.

### Turning paths into scores

1. **Render six variants.** Apply three pairs of opposite perturbations to the control points. Sample each spline at 33 points and draw it with an antialiased round pen.
2. **Measure shape.** The [rasterizer and feature extractor](sketch/raster.c) center the ink, correct its slant and normalize its scale. Each of 25 cells records four gradient directions, ink density, an enclosure measure and four directions in which a gap opens. Average the six 250-dimensional descriptors.
3. **Weight stable evidence.** At startup, use IDs 0 through 2,047 to estimate variation between paths and within each path's six variants. Add four times the within-path scatter to the between-path scatter. For each eigenvalue λ of that sum, scale the corresponding axis by `(λ + 0.03 × λ_max)^−0.275`. This reduces the influence of directions sensitive to pen movement.
4. **Compare prototypes.** Center and transform each prototype, then normalize it to unit length. Apply the same centering and transform to the input. Its highest dot product wins. Dividing by the input norm would scale every score equally, so the implementation skips that step and folds the transform into the ten weight columns.

Training first shortlists paths close to each class mean. It then ranks candidate encodings by how much replacing individual prototypes would hurt classification margins. It refines the best 32 encodings one digit at a time and keeps the one with the most correct training predictions.

## ΔM · Which differences survive a change of handwriting?

The [feature extractor](paired/shapes.c) pools six gradient orientations and nine background measurements in each of 25 cells. Eight rays measure where a gap opens, and a ninth value describes enclosure. This gives 375 measurements per image.

### Deriving eighteen axes

At startup, the [projection code](paired/model.py) uses fixed seed 147 to generate 4,096 synthetic paths from cosine waves. It draws each path twice with changes in shape, slant, width and intensity. For paired descriptors a and b, the midpoint is `(a + b) / 2` and the difference is `Δ = (a − b) / 2`, which gives ΔM its name.

![The first ten synthetic pairs. Each column shows two renderings of one underlying path.](../assets/pairs.png)

Each column shows one pair. These synthetic paths need no digit labels.

Stack the centered midpoints as rows of M and the differences as rows of D. The projection favors directions with large variation between paths and small variation within a pair. It solves the generalized eigenvalue problem

```text
B = MᵀM
W = DᵀD
Bv = λ (W + 0.1 × trace(W) / 375 × I) v
```

The diagonal term stabilizes directions with little measured variation. The runtime takes the eighteen largest eigenvalues, fixes each eigenvector's sign so its largest absolute component is positive, and normalizes its length. Each input is centered and projected onto those axes.

### Packing 180 weights

```text
20bdbc251a1abb277dedaad1d1a25d64a30612a7a8be4bf8c9aac128c3
```

The first byte `0x20` gives seed **32** for a separate generator. It produces 16,384 rows of ten Gaussian samples. Each row is centered, divided by its root mean square raised to the power 0.6, multiplied by 20, rounded and clipped to [−64, 64]. Each axis selects one row of ten integer weights in digit order. The remaining 28 bytes form a little-endian integer. Read indices from its least significant end.

| Axes, counting from 1 | Bits per index | Total bits |
| --- | ---: | ---: |
| 1–3 | 14 | 42 |
| 4–9 | 13 | 78 |
| 10–14 | 12 | 60 |
| 15–18 | 11 | 44 |
| **All indices** | | **224** |

The first two bytes after the seed are `bd bc`. The low 14 bits of `0xbcbd` give index **15,549**. Its row is `[-5, 11, -30, -13, 3, 21, 29, -29, 16, -4]`. Multiply this row by the first projected feature and sum the corresponding contributions from all eighteen axes. The largest of the ten scores selects the digit.

The [trainer](paired/train.py) fits a regularized multiclass logistic regression, then tries 64 seeds. It starts with the closest available row for each axis and refines one index at a time. The [loss calculation](paired/loss.c) exploits the 257 possible pairwise weight differences from −128 through 128. The five best runs get another refinement on the full training subset.

## Evaluation and limits

Both trainers fit the first 50,000 MNIST training images. The remaining 10,000 served as validation data for design and size choices. The [evaluator](evaluate.py) checks the saved files on the official test set and on the last 50,000 [QMNIST](https://github.com/facebookresearch/qmnist) test images, skipping the first 10,000 that reconstruct the MNIST test set.

| Correct predictions | γM | ΔM |
| --- | ---: | ---: |
| Validation | 9,572 / 10,000 | 9,690 / 10,000 |
| MNIST test | 9,561 / 10,000 | 9,679 / 10,000 |
| Additional QMNIST | 47,639 / 50,000 | 48,261 / 50,000 |

The extra nine bytes accompany a different feature extractor and training method. On MNIST, ΔM gets 268 images right that γM misses, while γM gets 150 right that ΔM misses. Both miss 171. Try these zero-based test indices after [setup](README.md). Run the example from the repository root.

| Test index | 43 | 92 | 114 |
| --- | :---: | :---: | :---: |
| Input | ![A handwritten 2](../assets/test-43.png) | ![A handwritten 9](../assets/test-92.png) | ![A handwritten 7](../assets/test-114.png) |
| Label | 2 | 9 | 7 |
| γM | **2** | 4 | 2 |
| ΔM | 4 | **9** | 2 |

```python
from model_size.evaluate import MODEL_DIR, dataset, sketch, paired

images, labels = dataset("t10k")
idx = [43, 92, 114]
print(labels[idx])  # [2 9 7]
print(sketch.predict(images[idx], (MODEL_DIR / "sketch" / "model.bin").read_bytes()))  # [2 4 2]
print(paired.predict(images[idx], (MODEL_DIR / "paired" / "model.bin").read_bytes()))  # [4 9 2]
```

`make check` compares batched predictions with single-image predictions in reverse order. `make external` adds QMNIST. Both check [the saved counts and SHA-256 digests of the prediction vectors](../results.json). `make train` compares the retrained files byte for byte. Numerical libraries and hardware can affect the search. Both models always return one digit, even for a blank image, and their scores are uncalibrated.

The [independent implementation](verification/reference.py) rebuilds both classifiers with NumPy and SciPy. It reads the model files and image data without importing either model's code or loading labels. Run `make reference` to compare all 120,000 predicted labels. Matching labels do not imply identical intermediate floating-point values.

[Rebuild the figures](../demo/README.md) · [MNIST image credits](../README.md#credits)
