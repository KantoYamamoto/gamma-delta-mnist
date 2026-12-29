"""Check the independent implementation's complete prediction vectors."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    expected = json.loads((root / 'results.json').read_text())
    for split, prefix in [('t10k', 'mnist'), ('qmnist-test', 'qmnist50k')]:
        for model in ['sketch', 'paired']:
            path = root / '.work' / 'reference' / f'{prefix}-{model}.u8'
            data = path.read_bytes()
            result = expected[split][model]
            if (len(data) != result['total'] or
                    hashlib.sha256(data).hexdigest() != result['predictions_sha256']):
                raise SystemExit(f'Prediction mismatch in {path}')
            print(f'{path.name}: all {len(data):,} predictions match')


if __name__ == '__main__':
    main()
