# Rebuild the demos

[Project overview](../README.md) · [18-byte technical guide](../accuracy_18b/technical.md) · [18バイト版の技術解説](../accuracy_18b/technical.ja.md)

Run these commands in the repository root after [creating a virtual environment](../README.md#setup). Rendering the animations also needs Google Chrome and Node.js 20 or newer.

```sh
.venv/bin/python -m pip install -r requirements-demo.txt
npm ci --prefix demo --ignore-scripts
make demo
make figures
```

`make demo` writes `numpy18`, `transformed18`, `gamma-m` and `delta-m` in three formats under `.work/demo/`. The HTML files play offline. Click or press Space to pause, then use the left and right arrow keys to step through the frames. The MP4 files are silent 1080 × 1080 loops. The GIFs run at the same 20 frames per second for 17.5 seconds. Fonts and compression can vary across platforms.

After the data preparation step (`.venv/bin/python -m demo.prepare`), run `node demo/render.mjs transformed18` to render just the transformed guides. The other model keys are `numpy18`, `sketch` and `paired`.

`make figures` recreates the PNG figures in the same directory. Both commands leave the checked-in [assets](../assets) untouched.

## Reading a frame

The input shows the ink available so far. The purple dot marks the estimated pen position and stays outside the model input. The purple bar marks the winning digit. The bars rescale each frame's scores from minimum to maximum. They do not represent probabilities.

- **Both 18-byte models** show the regional contributions to the combined score. Purple supports the winning digit and slate counts against it. The 25 values sum to the winning score before display scaling. The [transformed version](../assets/transformed18.gif) combines contributions from the original reference and the best match among all 13 views.
- **γM** shows how each of 25 regions contributes to the winning score. Purple supports the prediction and slate counts against it.
- **ΔM** shows 18 projected features. Purple indicates positive values and slate indicates negative values.

The percentages cover all 10,000 MNIST test images. The demo follows [Prateek Joshi's sequence](https://x.com/PrateekVJoshi/status/2137722802421842348) using zero-based test indices 0, 1, 2, 11, 3, 61, 30, 8, 7, 4 and 0. Starting and ending on the same 7 closes the loop.

## From ink to GIF

1. [prepare.py](prepare.py) reveals pixels from each MNIST image along approximate pen paths. It runs the actual classifiers at every stage and verifies that each finished input matches its original image exactly. The path controls timing only.
2. [demo.html](demo.html) renders those recorded inputs, features, scores and predictions on an HTML canvas. It uses the same data for offline playback and video export.
3. [render.mjs](render.mjs) captures the frames in headless Chrome and uses FFmpeg to encode the MP4 and convert it to a 756 × 756 GIF. The [λM binary demo](https://github.com/RishTheFish21/lambda-m-binary/tree/main/demo) also uses Canvas and headless Chrome.

See the [MNIST attribution and terms](../README.md#credits).
