# Splitting the ink and edge responses

All results here use the MNIST training split only. Each learner starts from scratch on the first 50,000 images. All validation counts are out of the remaining 10,000. These are exploratory comparisons. The official test set was never loaded.

## Motivation

In the original measurement `X*g(g(X))`, the same image serves as both the ink map and the guide for estimating curvature. The two roles need not have the same exposure. Taking a fractional power before the gradients makes weak strokes in the guide relatively brighter, while multiplying by the original image preserves the spatial mask. The expression `X*g(g(X**.8))` costs exactly as many bytes as the original field plus its DC correction `X*g(g(X))+475`.

An alternative is to divide each component of the first gradient by the local brightness plus a constant. A real constant changes the gain. An imaginary constant changes both the gain and the phase. The subsequent real inverse transform mixes these phases.

## Comparing uses for four bytes

The table compares two from-scratch searches per expression. Each uses the same two random seed indices (50 and 59), the same temperature schedule and the same training budget. The real-weight column uses independent fitting with regularization 0.00038. Each compressed fit uses one initialization routine followed by 17 refinement steps and a 26-step population search. The real-weight fits exceed the byte budget.

| Field | Real weights | Seed 50 | Seed 59 | Compressed size |
| --- | ---: | ---: | ---: | ---: |
| `X*g(g(X))` | 9,684 | 9,429 | 9,401 | 149 |
| `X*g(g(X))+475` | 9,710 | 9,475 | 9,471 | 153 |
| `X*g(g(X**.8))` | 9,684 | 9,432 | 9,456 | 153 |
| `X*g(g(X**.8))+~X` | 9,711 | 9,370 | 9,410 | 153 |
| `X*g(g(X**.5))+X` | 9,690 | 9,419 | 9,400 | 153 |

The first three use the same signed 64-bit power and remainder rule as Consensus. To keep the last two within budget, the weight decoder raises each character to powers 9 through 18 or 14 through 23, respectively. They change both field and decoder. These controls have a lower training budget than the six-parent Consensus classifier.

The fractional guide gained 3 and 55 validation hits against the 149-byte control. Spending the same four bytes on the DC correction was more effective for both seeds. Two seeds are insufficient to estimate the general gain reliably.

Among the six alternative 153-byte runs, the largest number of correct training examples was 46,846 for `X*g(g(X**.8))` with seed 59. Its complete program in `optical.py` reproduced 9,456 validation hits in a fresh namespace per image. All 153 bytes are printable ASCII. The other table entries use the rapid training-time forward pass, except for the zero-offset control, which was also checked by direct execution.

## Experiments outside the byte budget

With a DC correction derived from the training mean, `X*g(g(X**.8))+204` reached 9,712 validation hits for the unrestricted fit. Keeping the full Consensus decoder with that field takes 157 bytes. Holding offset 204 and the same two seeds fixed, the 153-byte original field gave 9,443 and 9,415 validation hits. Adding the fractional guide at 157 bytes gave 9,499 and 9,496. This larger program improved on both 204-offset controls but exceeded the budget by four bytes. The 204 offset was determined for the fractional guide, not optimized separately for both fields. In the real-valued divisive experiments, the highest validation count was 9,702 for `X*g(g(X)/(X+255.))+1.7`. The strongest imaginary denominator reached 9,681 with `X*g(g(X)/(X+100j))+2.1`. Each of those fields would take 162 bytes with the same decoder. Real weights are separate experimental references and are much larger.

## Reproduce

Run from `total_size/mnist-153/` with the uncompressed training images and labels in `data/`. Run under Python 3.11 and NumPy 2.4.6. The reference used single-threaded Accelerate. A different BLAS can change the discrete search.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m mimo.compound
python -B -m mimo.optics_probe
python -B -m mimo.compact
python -B -m mimo.control
```

The optimized forward pass checks a sample against the direct inverse transform. The first two scripts print both the unrestricted and a more strongly regularized reference. The third selects a 153-byte variant by training hits and then executes that exact source on all 10,000 validation images. The fourth gives matched-offset comparisons.
