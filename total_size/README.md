# Complete Python programs

[MNIST Lab](../README.md) · [日本語の実験一覧](../docs/index.ja.md)

Every byte counts, from the NumPy import to the final prediction. Each file takes a 28 × 28 `uint8` image in `X` with bright ink on black and leaves the digit in `p`. The weights are part of the source.

## Where to start

| If you want to… | Try |
| --- | --- |
| Read a short classifier and replay the final search over published weights | [147 and 149 bytes](standalone/README.md) |
| Train a 153-byte classifier from scratch and see its features as a digit is drawn | [Consensus](mnist-153/README.md) |
| Compare two ways to fit the same 153-byte formula | [MIMO detection](mnist-153/mimo/README.md) |
| See what happens when the budget drops to 145–152 bytes | [Shorter programs trained from scratch](mnist-153/compact/README.md) |

The shorter programs in the last row were scored on a training holdout only. For official results, see the [comparison table](../README.md#complete-python-programs) and [prediction hashes](../results.json).

## Check four programs

Run from the repository root with Python and NumPy using 64-bit integers. The first command checks the source files and classifies a synthetic **1** offline.

```sh
python -m total_size.standalone.verify --all --offline
python -m total_size.standalone.verify --all
python -m total_size.standalone.verify --all --extra
```

The second command scores the 147- and 149-byte programs, Consensus and the MIMO classifier on MNIST. The third also checks 50,000 additional QMNIST images. The [data loader](../mnist_data.py) verifies and caches the compressed files in `.work/mnist/`.

Training and validation scripts for [Consensus and its variants](mnist-153/README.md#reproduce-the-result) run inside `total_size/mnist-153/` and use uncompressed files in its `data/` directory.
