# How to read the animation

[All eight GIFs](../../README.md) · [Consensus](../README.md) · [Renderer](render.py)

The animation takes the first example of each digit in the last 10,000 MNIST training images. In playback order their zero-based indices in the training set are 50021, 50011, 50016, 50002, 50018, 50001, 50000, 50006, 50003 and 50005. The header reports accuracy on the full 10,000-image official test set for the six tested programs. Both TVQ animations show the training holdout score instead. The ten animated examples are the same across all programs.

- **Input.** The purple dot follows a hand-estimated pen path. MNIST provides completed images only. The dot never enters the model. Every finished frame matches the source array exactly.
- **Features.** Each column shows six coefficients at one spatial frequency. The 140-byte programs show the real parts of eight frequency bins. The others show nine bins. Positive values appear purple, negative values slate. A symmetric nonlinear display scale keeps small values visible.
- **Scores.** The 140-byte programs take the largest complex score, comparing real parts first. Their bars show the real parts. The other programs take the smallest dot product, so the chart reverses their scores. All charts rescale each frame so a taller bar means a better match. These are relative scores. Orange marks an incorrect prediction on a completed image.
- **Source.** For readability the animation wraps the one-line program around its 48 or 54 learned characters. The submitted source has no line breaks.

The renderer runs the selected program in a fresh namespace on each of 180 frames. It independently computes the intermediate values and checks that their winning digit agrees with the program. Each completed digit stays on screen for 940 ms. A loop lasts 19.6 seconds.

## Rebuild

Follow the [data setup](../README.md#reproduce-the-result). Only the two training files are needed. Run from the `total_size/mnist-153/` directory.

```sh
python -m pip install numpy pillow
python demo/render.py --model refocus --output demo-preview.gif
```

Select an official test program with `tabu140`, `mnist147`, `mnist149`, `consensus` (default), `pda` or `refocus`. The experimental programs use `tvq140` and `tvq153`. Omitting `--output` replaces the corresponding GIF in `assets/`.

The example uses Python 3.11, NumPy 2.4.6 and Pillow 13.0.0. The renderer uses Helvetica Neue and Menlo on macOS, with a DejaVu fallback. Fonts can affect the appearance. Pillow is only used to draw the animation.

The [dataset attribution and GIF license](../README.md#credits) apply to the animation.
