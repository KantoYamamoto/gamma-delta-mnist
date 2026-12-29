"""Verify the 18-byte model using only NumPy and the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mnist_data import ROOT, dataset
from .model import Classifier
from .transformed import TransformedClassifier


def check(model, split, expected):
    images, labels = dataset(split)
    guesses = model.predict(images)
    if guesses.shape != labels.shape or not np.all((0 <= guesses) & (guesses <= 9)):
        raise ValueError(f'Invalid predictions for {split}')
    hits = int((guesses == labels).sum())
    digest = hashlib.sha256(guesses.astype('u1').tobytes()).hexdigest()
    print(f'{split:12} {hits}/{len(labels)}   {hits/len(labels):.3%}   {digest}', flush=True)
    if (len(labels) != expected['total'] or hits != expected['correct'] or
            digest != expected['predictions_sha256']):
        raise SystemExit(f'Predictions for {split} differ from results.json')
    if split == 't10k':
        singles = np.array([model(image) for image in images[::-1]])
        np.testing.assert_array_equal(singles, guesses[::-1])
        print('All 10,000 single-image predictions match batch inference.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transformed', action='store_true',
                        help='use the same 18 bytes with rotated and width-adjusted guides')
    parser.add_argument('--extra', action='store_true', help='also check 50,000 QMNIST test images')
    parser.add_argument('--all', action='store_true', help='also check QMNIST and 60,000 MNIST training images')
    args = parser.parse_args()
    splits = ['t10k']
    if args.extra or args.all:
        splits.append('qmnist-test')
    if args.all:
        splits.append('train')

    key = 'transformed18' if args.transformed else 'numpy18'
    expected = json.loads((ROOT / 'results.json').read_text())
    payload = Path(__file__).with_name('18B.bin').read_bytes()
    for split in splits:
        record = expected[split][key]
        if len(payload) != record['bytes'] or payload.hex() != record['hex']:
            raise SystemExit(f'Model bytes differ from the {split} record in results.json')

    model = TransformedClassifier(payload) if args.transformed else Classifier(payload)
    print(type(model).__name__, flush=True)
    for split in splits:
        check(model, split, expected[split][key])
    print('All prediction digests match results.json.')


if __name__ == '__main__':
    main()
