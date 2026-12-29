"""Rebuild each program from its letters and check single-image predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import train_consensus as t
from compact.train_fourier140 import program
from mimo.receiver import encode as encode153

REFERENCES = {140: 'compact/tabu140.py', 153: 'mimo/trial_refocus.py'}


def indices(text, size):
    if len(text) != {140: 48, 153: 54}[size] or not np.isin(list(text), t.chars).all():
        raise ValueError('Invalid weight string')
    return np.searchsorted(t.chars, list(text))


def encode(ids, size):
    source = program(ids) if size == 140 else encode153(ids)
    if len(source) != size or not all(32 <= c <= 126 for c in source):
        raise ValueError('Unexpected length or character')
    return source


def reference(size):
    source = Path(REFERENCES[size]).read_bytes()
    ids = indices(source.split(b"[*b'")[1].split(b"']")[0], size)
    if encode(ids, size) != source:
        raise ValueError('Unexpected reference formula')
    return ids


def selected_program(size, rows):
    """Rebuild the search result selected by its fitting loss."""
    candidates = [r for r in rows if r['method'] == 'tvq+search']
    winner = min(candidates, key=lambda r: r['fit_loss'])
    if [r for r in candidates if r.get('selected')] != [winner]:
        raise ValueError('Inconsistent selection')
    return encode(indices(winner['letters'].encode('ascii'), size), size)


def predict(source):
    code = compile(source, 'tvq.py', 'exec')
    predictions = []
    for image in t.images[t.n:]:
        scope = {'X': image.copy()}
        exec(code, scope)
        digit = scope['p']
        if not isinstance(digit, (int, np.integer)) or not 0 <= digit <= 9:
            raise ValueError('Expected a digit')
        predictions.append(digit)
    return np.array(predictions, dtype='u1')


def audit(size, rows, x=None, table=None):
    cache = {}
    base = reference(size)
    for row in rows:
        ids = indices(row['letters'].encode('ascii'), size)
        if row['method'] == 'incumbent':
            np.testing.assert_array_equal(base, ids)
        source = encode(ids, size)
        if source not in cache:
            cache[source] = predict(source)
        pred = cache[source]
        if x is not None:
            np.testing.assert_array_equal(pred, (x @ table[ids]).argmax(1))
        hits = int((pred == t.Y[t.n:]).sum())
        digest = hashlib.sha256(pred.tobytes()).hexdigest()
        if x is None and (hits != row['holdout'] or digest != row['predictions_sha256']):
            raise ValueError(f"Prediction mismatch for {row['method']} seed {row['seed']}")
        row.update(holdout=hits, predictions_sha256=digest)
        print(size, row['method'], row['seed'], hits, '*' if row.get('selected') else '-', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sizes', nargs='*', type=int, default=[140, 153])
    args = parser.parse_args()
    for size in args.sizes:
        rows = json.loads((Path('tvq') / f'results{size}.json').read_text())
        if (Path('tvq') / f'tvq{size}.py').read_bytes() != selected_program(size, rows):
            raise ValueError('Published program does not match the selected string')
        audit(size, rows)


if __name__ == '__main__':
    main()
