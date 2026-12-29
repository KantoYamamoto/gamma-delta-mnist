"""Check the effect of transforming the digit references, on training images only."""
import hashlib

import numpy as np

from mnist_data import ROOT, dataset
from .model import Classifier
from .transformed import TransformedClassifier


def check(model, images, labels, start, count, expected):
    part = slice(start, start + count)
    x, y = images[part], labels[part]
    # Both methods use the same original reference vectors and projections.
    original = Classifier.predict(model, x)
    transformed = model.predict(x)
    wrong, right = original != y, transformed == y
    result = tuple(hashlib.sha256(p.astype('B')).hexdigest() for p in (original, transformed))
    if result != expected:
        raise SystemExit(f'Prediction mismatch on training images {start} to {start + count - 1}')
    print(f'train[{start}:{start+count}]  {sum(~wrong)} -> {sum(right)} out of {count}'
          f'  corrected {sum(wrong & right)}  lost {sum(~wrong & ~right)}'
          f'  changed {sum(original != transformed)}')
    np.testing.assert_array_equal([model(image) for image in x[:5]], transformed[:5])


def main():
    payload = (ROOT / 'accuracy_18b' / '18B.bin').read_bytes()
    if payload.hex() != 'f10a8093e459fd1c3f8f8ed8ef040df2e531':
        raise SystemExit('The published 18-byte file has changed.')
    images, labels = dataset('train')
    model = TransformedClassifier(payload)
    check(model, images, labels, 0, 4000, (
        'e2e1f7450858871808e91e1f85ff2c50de6ce7cfaa9e4e66b4833d871a069807',
        '3bdb897cd37170fe9b54c5bdfa9b6b908532d1a600a961686fcf8f64979ff97a'))
    check(model, images, labels, 50000, 10000, (
        'd5f526054e14646a496ed7275b916c02b20136ebef5ba25557c0a28af1edd3c2',
        '683d472b9e14687fe4bfb6296cbdf5e13cc411352014de7d39779a66e25c7f94'))


if __name__ == '__main__':
    main()
