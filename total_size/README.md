# Complete Python programs

[MNIST Lab](../README.md) · [日本語](../docs/index.ja.md) · [Compare six programs](../README.md#complete-python-programs) · [Prediction hashes](../results.json)

Each file contains a complete classifier in printable ASCII. Supply one 28 × 28 `uint8` image in `X` with bright ink on black. The program assigns its prediction to `p`.

The [140 B Fourier program](mnist-153/compact/tabu140.py) and the [153 B partial refit](mnist-153/mimo/trial_refocus.py) classify the same ten digits. Open a GIF to see the code at full size. [How to read the display](mnist-153/demo/README.md)

<p align="center">
  <a href="mnist-153/assets/tabu140.gif"><img src="mnist-153/assets/tabu140.gif" width="48%" alt="140 B Fourier with tabu search. Each prediction uses 48 features."></a>
  <a href="mnist-153/assets/refocus.gif"><img src="mnist-153/assets/refocus.gif" width="48%" alt="153 B partial refit. The program uses 54 features and shows the ten scores."></a>
</p>

<details>
<summary>147 B and 149 B · Two variants using published weights</summary>

<p align="center">
  <a href="mnist-153/assets/mnist147.gif"><img src="mnist-153/assets/mnist147.gif" width="48%" alt="147 B integer powers classifier."></a>
  <a href="mnist-153/assets/mnist149.gif"><img src="mnist-153/assets/mnist149.gif" width="48%" alt="149 B classifier that adds the input image before the Fourier transform."></a>
</p>

</details>

<details>
<summary>153 B · Consensus and MIMO detection</summary>

<p align="center">
  <a href="mnist-153/assets/consensus.gif"><img src="mnist-153/assets/consensus.gif" width="48%" alt="153 B Consensus. The orange label marks a misclassified digit."></a>
  <a href="mnist-153/assets/pda.gif"><img src="mnist-153/assets/pda.gif" width="48%" alt="153 B MIMO detection with covariance."></a>
</p>

</details>

<details>
<summary>140 B and 153 B · TVQ on the training holdout</summary>

<p align="center">
  <a href="mnist-153/assets/tvq140.gif"><img src="mnist-153/assets/tvq140.gif" width="48%" alt="140 B TVQ with discrete search, evaluated on the training holdout."></a>
  <a href="mnist-153/assets/tvq153.gif"><img src="mnist-153/assets/tvq153.gif" width="48%" alt="153 B TVQ with discrete search, evaluated on the training holdout."></a>
</p>

</details>

## Where to start

| If you want to… | Try |
| --- | --- |
| Read a short classifier and replay the final search over published weights | [147 and 149 bytes](standalone/README.md) |
| Train a 153-byte classifier from scratch and see its features as a digit is drawn | [Consensus](mnist-153/README.md) |
| Compare three ways to fit the same 153-byte formula | [MIMO detection and partial refitting](mnist-153/mimo/README.md) |
| Check how changing five characters or the offset affects accuracy | [Six 153-byte programs](mnist-153/calibration/README.md) |
| Compare rounding and trainable vector quantization at 140 and 153 bytes | [TVQ and paired controls](mnist-153/tvq/README.md) |
| See what happens when the budget drops to 140–152 bytes | [Shorter programs trained from scratch](mnist-153/compact/README.md) |

We [froze the 140 B Fourier program and the 153 B partial refit](https://github.com/KantoYamamoto/mnist-lab/commit/b9d27e1fe1f692c7106b2d1723a607d4e664ae53) before testing. The other `compact/` programs and all TVQ results use a training holdout only.

## Check six programs

Run from the repository root with Python and NumPy using 64-bit integers. [Setup and offline check](../README.md#setup)

```sh
.venv/bin/python -m total_size.standalone.verify --all
.venv/bin/python -m total_size.standalone.verify --all --extra
```

The first command checks the source files and all 10,000 MNIST predictions. The second adds 50,000 QMNIST images. The [data loader](../mnist_data.py) verifies and caches the compressed files in `.work/mnist/`.

Training and validation scripts for [Consensus and its variants](mnist-153/README.md#reproduce-the-result) run inside `total_size/mnist-153/` and use uncompressed files in its `data/` directory.
