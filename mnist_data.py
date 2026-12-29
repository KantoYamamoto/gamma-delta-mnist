"""Read verified MNIST and QMNIST IDX files, caching compressed downloads."""
import gzip
import hashlib
from pathlib import Path
import struct
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / '.work' / 'mnist'
HASHES = {name: digest for digest, name in
          (line.split() for line in (ROOT / 'data.sha256').read_text().splitlines())}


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
