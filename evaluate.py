"""Download verified IDX files and evaluate the saved binary models on all images."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

import numpy as np

from paired import model as paired
from sketch import model as sketch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / '.work' / 'mnist'
HASHES = {name: digest for digest, name in
          (line.split() for line in (ROOT / 'data.sha256').read_text().splitlines())}
MODELS = {'sketch': (sketch, 20), 'paired': (paired, 29)}


def idx(name, shape):
    file = DATA / name
    if not file.exists():
        DATA.mkdir(exist_ok=True, parents=True)
        base = ('https://raw.githubusercontent.com/facebookresearch/qmnist/master/'
                if name.startswith('qmnist') else 'https://storage.googleapis.com/cvdf-datasets/mnist/')
        with urllib.request.urlopen(base + name, timeout=60) as stream:
            data = stream.read()
    else:
        data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f'SHA-256 mismatch for {file}')
    if not file.exists():
        file.write_bytes(data)
    decoded = gzip.decompress(data)
    extended = name.endswith('-int.gz')
    header = struct.pack('>HBB' + 'I'*len(shape), 0, 12 if extended else 8, len(shape), *shape)
    if not decoded.startswith(header):
        raise ValueError(f'Unexpected IDX header in {name}')
    return np.frombuffer(decoded, '>i4' if extended else 'u1', offset=len(header)).reshape(shape)


def dataset(part):
    n = 10000 if part == 't10k' else 60000
    x = idx(part + '-images-idx3-ubyte.gz', (n, 28, 28))
    if part == 'qmnist-test':
        y = idx('qmnist-test-labels-idx2-int.gz', (n, 8))[:, 0]
        return x[10000:], y[10000:]
    return x, idx(part + '-labels-idx1-ubyte.gz', (n,))


def evaluate(name, x, y, single=False):
    model, size = MODELS[name]
    payload = (ROOT / name / 'model.bin').read_bytes()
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
        if any(expected[k] != v for k, v in results.items()):
            raise SystemExit(f'Results differ. Inspect {out}')


if __name__ == '__main__':
    main()
