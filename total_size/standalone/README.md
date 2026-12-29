# Complete MNIST programs in 147 and 149 bytes

[MNIST Lab](../../README.md) · [Complete programs](../README.md) · [日本語](README.ja.md)

Both Python files include the NumPy import, feature extraction, 54 weight bytes and the final decision. Each file takes one 28 × 28 image in `X` and leaves its predicted digit in `p`.

| File | Selection on 10,000 training images | MNIST test | Additional QMNIST |
| --- | ---: | ---: | ---: |
| [mnist147.py](mnist147.py) | 9,520 | 9,508 / 10,000 (95.08%) | 47,147 / 50,000 (94.294%) |
| [mnist149.py](mnist149.py) | 9,528 | 9,521 / 10,000 (95.21%) | 47,227 / 50,000 (94.454%) |

## Check against Miles Cranmer's rules

These are [Cranmer's self-imposed rules](https://x.com/MilesCranmer/status/2137489204334506114) for the [154-byte example](https://x.com/MilesCranmer/status/2137236204248764563). The first three can be verified directly from the submitted files. The fourth depends on how the weights were selected.

| Rule | Evidence for both programs |
| --- | --- |
| Python only | Python compiles the exact file bytes. Each image runs in a fresh namespace with only `X` supplied. |
| Printable ASCII only | All bytes are in the range 32–126. Both files end at the closing parenthesis with no newline. |
| NumPy as the sole import | The only import is `from numpy import*`. All learned values are in the file. |
| Keep test data out of fitting | Our search used only the MNIST training split. We can replay the final search. We cannot independently verify how the original published weights were fitted. |

## What changed

[Solstice Emporium](https://x.com/SolsticeEm73365/status/2137307196853739661) reduced the inverse Fourier transform output to a 3 × 3 block with six values per position. We started from [the published 54-byte weight string](https://github.com/ajanraj/mnist/blob/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/src/mnist/programs/solstice.py). Each byte expands into ten class weights through integer powers 11 to 20. The calculation relies on signed 64-bit wraparound.

The two formulas also appear in [ajanraj's work](https://github.com/ajanraj/mnist/tree/4ff0f25e05d4c2d169a9d69134235d017bfe0a93). A byte comparison against each corresponding file shows a **single change at weight 42**, counting from one.

| File | Published counterpart | Change |
| --- | --- | --- |
| 147 B | [printable.py](https://github.com/ajanraj/mnist/blob/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/src/mnist/programs/printable.py) | `z` → `s` |
| 149 B | [add_x.py](https://github.com/ajanraj/mnist/blob/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/src/mnist/programs/add_x.py) | `z` → `9` |

The 147-byte formula uses `@` at weight 3. Its powers wrap to zero, removing that feature's contribution. The 149-byte formula keeps the original space there and adds the input image with `+X` before the transform. Preserve the leading space inside both byte strings. See the [upstream license notice](LICENSE-ajanraj.txt) for ajanraj's contributions.

## Reproduce the results

We explored weight pairs on the first 50,000 MNIST training images. We then compared 279 combinations of bytes 3 and 42 per formula on the last 10,000 training images. [reproduce.py](reproduce.py) repeats this final selection and compares both files byte for byte. It starts with the published weights. Other public models had already been evaluated on MNIST. We fixed both files before evaluating these versions and report both scores.

Run the following from the repository root with 64-bit Python and NumPy. The setup below uses Python 3.12.16 and NumPy 2.0.2. The MNIST predictions also matched under Python 3.11.18 and NumPy 2.4.6.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.0.2
.venv/bin/python -m total_size.standalone.reproduce
.venv/bin/python -m total_size.standalone.verify --extra
```

[verify.py](verify.py) checks the source length, character range, import and source hash, then checks all predictions against [results.json](../../results.json). Omit `--extra` to skip QMNIST. The additional check skips the first 10,000 QMNIST images that reconstruct the MNIST test set. The [dataset loader](../../mnist_data.py) verifies and caches the downloads. The verification tools run outside the measured programs. All scores are local.

For an offline example, run this in Python from the repository root.

```python
import numpy as np
image = np.zeros((28, 28), dtype=np.uint8)
image[4:24, 12:15] = 255
for size in (147, 149):
    env = {"X": image}
    with open(f"total_size/standalone/mnist{size}.py", "rb") as file:
        exec(file.read(), env)
    print(int(env["p"]))  # 1
```
