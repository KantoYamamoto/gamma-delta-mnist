"""Download verified IDX files and evaluate the saved binary models on all images."""
import argparse
import hashlib
import json

import numpy as np

from mnist_data import ROOT, dataset
from .paired import model as paired
from .sketch import model as sketch

MODEL_DIR = ROOT / 'model_size'
MODELS = {'sketch': (sketch, 20), 'paired': (paired, 29)}


def evaluate(name, x, y, single=False):
    model, size = MODELS[name]
    payload = (MODEL_DIR / name / 'model.bin').read_bytes()
    if len(payload) != size:
        raise ValueError(f'{name} must be {size} bytes')
    pred = model.predict(x, payload)
    if pred.shape != (len(x),) or not np.all((0 <= pred) & (pred <= 9)):
        raise ValueError('invalid predictions')
    # Check that changing batch size and order does not alter individual predictions.
    sample = np.arange(len(x)-1, -1, -1 if single else -101)
    separate = np.array([model.predict(x[i:i+1], payload)[0] for i in sample])
    np.testing.assert_array_equal(pred[sample], separate)
    correct = int((pred == y).sum())
    print(f'{name:7} {size} B   {correct}/{len(y)}   {correct/len(y):.3%}   {payload.hex()}')
    return dict(bytes=size, hex=payload.hex(), correct=correct, total=len(y),
                predictions_sha256=hashlib.sha256(pred.astype('u1').tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--extra', action='store_true', help='also run QMNIST 50k')
    parser.add_argument('--check', action='store_true', help='compare with results.json')
    parser.add_argument('--training-data', action='store_true', help='prepare training files only')
    parser.add_argument('--single', action='store_true', help='also rerun every MNIST image alone')
    args = parser.parse_args()
    if args.training_data:
        dataset('train')
        return
    results = {}
    for part in (['t10k', 'qmnist-test'] if args.extra else ['t10k']):
        print(part)
        x, y = dataset(part)
        results[part] = {key: evaluate(key, x, y, args.single and part == 't10k')
                         for key in MODELS}
    out = ROOT / '.work' / 'evaluation.json'
    out.write_text(json.dumps(results, indent=2) + '\n')
    if args.check:
        expected = json.loads((ROOT / 'results.json').read_text())
        if any(expected[part][name] != result for part, scores in results.items()
               for name, result in scores.items()):
            raise SystemExit(f'Results differ. Inspect {out}')


if __name__ == '__main__':
    main()
