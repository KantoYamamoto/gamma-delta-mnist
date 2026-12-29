# Complete Python programs

[MNIST Lab](../README.md) · [日本語の実験一覧](../docs/index.ja.md)

Every byte counts, from the NumPy import to the final prediction. Each file takes a 28 × 28 `uint8` image in `X` with bright ink on black and leaves the digit in `p`. The weights are part of the source.

## Where to start

| If you want to… | Try |
| --- | --- |
| Read a short classifier and replay the final search over published weights | [147 and 149 bytes](standalone/README.md) |
| Train a 153-byte classifier from scratch and see its features as a digit is drawn | [Consensus](mnist-153/README.md) |
| Compare three ways to fit the same 153-byte formula | [MIMO detection and partial refitting](mnist-153/mimo/README.md) |
| Compare rounding and trainable vector quantization at 140 and 153 bytes | [TVQ and paired controls](mnist-153/tvq/README.md) |
| See what happens when the budget drops to 140–152 bytes | [Shorter programs trained from scratch](mnist-153/compact/README.md) |

The [140-byte program](mnist-153/compact/tabu140.py) scored **92.57%** on the official MNIST test. The [partial refit](mnist-153/mimo/trial_refocus.py) scored **95.35%** at 153 bytes. We froze both sources [before testing](https://github.com/KantoYamamoto/mnist-lab/commit/b9d27e1fe1f692c7106b2d1723a607d4e664ae53). See the [comparison table](../README.md#complete-python-programs) and [prediction hashes](../results.json). The other programs in `compact/` have training holdout results only.

## Check six programs

Run from the repository root with Python and NumPy using 64-bit integers. The first command checks the source files and classifies a synthetic **1** offline.

```sh
python -m total_size.standalone.verify --all --offline
python -m total_size.standalone.verify --all
python -m total_size.standalone.verify --all --extra
```

The second command scores all six programs on MNIST. The third also checks 50,000 additional QMNIST images. The [data loader](../mnist_data.py) verifies and caches the compressed files in `.work/mnist/`.

Training and validation scripts for [Consensus and its variants](mnist-153/README.md#reproduce-the-result) run inside `total_size/mnist-153/` and use uncompressed files in its `data/` directory.
