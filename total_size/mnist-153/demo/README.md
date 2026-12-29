# How to read the animation

[Project](../README.md) · [GIF](../assets/consensus.gif) · [Renderer](render.py)

The animation takes the first example of each digit in the last 10,000 MNIST training images. In playback order their zero-based indices in the training set are 50021, 50011, 50016, 50002, 50018, 50001, 50000, 50006, 50003 and 50005. The accuracy in the header is the result on all 10,000 official test images. The ten examples are a demonstration.

- **Input.** The purple dot follows a hand-estimated pen path. MNIST provides completed images only. The dot never enters the model. Every finished frame matches the source array exactly.
- **Features.** Each of the nine columns shows six coefficients at one spatial frequency. Positive values appear purple, negative values slate. A symmetric nonlinear display scale keeps small values visible.
- **Scores.** Consensus chooses the lowest dot product. The chart reverses and rescales the values within each frame so a taller bar means a better match. These are relative scores. Orange marks an incorrect prediction on a completed image.
- **Source.** For readability the animation wraps the one-line program around its 54 learned characters. The submitted source has no line breaks.

The renderer runs the original 153 bytes in a fresh namespace on each of 180 frames. It independently computes the intermediate values and checks that their winning digit agrees with the program. Each completed digit stays on screen for 940 ms. A loop lasts 19.6 seconds.

## Rebuild

Follow the [data setup](../README.md#reproduce-the-result). Only the two training files are needed. Run from the `total_size/mnist-153/` directory.

```sh
python -m pip install numpy pillow
python demo/render.py --output demo-preview.gif
```

The example uses Python 3.11, NumPy 2.4.6 and Pillow 13.0.0. The renderer uses Helvetica Neue and Menlo on macOS, with a DejaVu fallback. Fonts can affect the appearance. Pillow is only used to draw the animation.

The [dataset attribution and GIF license](../README.md#credits) apply to the animation.
