"""Check frozen Python programs and run each on one digit at a time."""
import argparse
import ast
import hashlib
import json

import numpy as np

from mnist_data import ROOT, dataset


PROGRAMS = {
    "tabu140": "total_size/mnist-153/compact/tabu140.py",
    "refocus": "total_size/mnist-153/mimo/trial_refocus.py",
    "mnist147": "total_size/standalone/mnist147.py",
    "mnist149": "total_size/standalone/mnist149.py",
    "consensus": "total_size/mnist-153/consensus.py",
    "pda": "total_size/mnist-153/mimo/candidate_covariance.py",
}


def checked_program(name, record):
    path = ROOT / PROGRAMS[name]
    source = path.read_bytes()
    if len(source) != record["bytes"] or len(source) >= 154:
        raise ValueError(f"Unexpected size for {path.name}")
    if not all(32 <= byte <= 126 for byte in source):
        raise ValueError(f"Non-printable byte in {path.name}")
    if hashlib.sha256(source).hexdigest() != record["source_sha256"]:
        raise ValueError(f"Source digest mismatch for {path.name}")
    tree = ast.parse(source, filename=str(path))
    imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    if (len(imports) != 1 or not isinstance(imports[0], ast.ImportFrom)
            or imports[0].module != "numpy" or imports[0].level != 0):
        raise ValueError(f"Expected one NumPy import in {path.name}")
    print(f"{path.name}  {len(source)} bytes  printable ASCII  NumPy only  source hash OK")
    return compile(source, str(path), "exec")


def classify(program, image):
    env = {"X": image}
    exec(program, env)
    digit = env["p"]
    if not isinstance(digit, (int, np.integer)) or not 0 <= digit <= 9:
        raise ValueError(f"Invalid prediction {digit!r}")
    return int(digit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="check every program in the comparison table")
    parser.add_argument("--extra", action="store_true", help="include 50,000 additional QMNIST images")
    parser.add_argument("--offline", action="store_true", help="check the sources and a synthetic 1 without downloads")
    args = parser.parse_args()
    if args.extra and args.offline:
        parser.error("--extra requires the datasets. Omit --offline to score both sets.")
    if np.dtype(int).itemsize != 8:
        parser.error("These programs require 64-bit default NumPy integers.")
    results = json.loads((ROOT / "results.json").read_text())
    names = PROGRAMS if args.all else ("mnist147", "mnist149")
    programs = {name: checked_program(name, results["t10k"][name])
                for name in names}
    if args.offline:
        image = np.zeros((28, 28), dtype=np.uint8)
        image[4:24, 12:15] = 255
        for name, code in programs.items():
            if classify(code, image.copy()) != 1:
                raise SystemExit(f"{name} did not recognize the synthetic 1")
            print(f"{name}  synthetic 1 OK")
        return
    for split in (["t10k", "qmnist-test"] if args.extra else ["t10k"]):
        images, labels = dataset(split)
        for name, code in programs.items():
            expected = results[split][name]
            guesses = np.fromiter((classify(code, image) for image in images), dtype=np.uint8)
            hits = int(np.count_nonzero(guesses == labels))
            digest = hashlib.sha256(guesses.tobytes()).hexdigest()
            if (len(guesses) != expected["total"] or hits != expected["correct"]
                    or digest != expected["predictions_sha256"]):
                raise SystemExit(f"{name} predictions for {split} differ from results.json")
            print(f"{name}  {split}  {hits}/{len(labels)}  {hits/len(labels):.3%}  predictions OK",
                  flush=True)


if __name__ == "__main__":
    main()
