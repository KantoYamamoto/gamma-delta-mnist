"""Check the exact saved programs from the total_size/mnist-153 directory."""
import numpy as np
from verify import DATA, data


FROZEN = "candidate_covariance.py"
# Entries are published or pre-recorded training-holdout hit counts.
EXPECTED = {
    "consensus.py": 9518,
    FROZEN: 9531,
    "trial_refocus.py": 9533,
    "candidate_control.py": 9482,
    "candidate_constant.py": 9487,
    "candidate_scalar.py": 9499,
    "trial_feedback.py": 9477,
    "trial_ordered.py": 9472,
    "trial_fixed.py": 9472,
    "trial_reference.py": 9525,
    "trial_nearest.py": 9433,
    "trial_tangent0.py": 9508,
    "trial_tangent0_5.py": 9525,
    "trial_tangent2.py": 9510,
    "trial_diversity.py": 9513,
    "slant_raw.py": 9505,
    "slant_paired.py": 9496,
    "slant_distilled.py": 9520,
    "optical.py": 9456,
}


def evaluate(name, images, labels):
    """Execute a trusted, 153-byte classifier with X as its only input."""
    path = name if name == "consensus.py" else "mimo/" + name
    with open(path, "rb") as stream:
        code = stream.read()
    if len(code) != 153 or not all(32 <= c <= 126 for c in code):
        raise ValueError("Expected 153 printable ASCII bytes in " + name)
    program = compile(code, name, "exec")
    predictions = []
    for image in images:
        scope = {"X": image.copy()}
        exec(program, scope)
        digit = scope["p"]
        if not isinstance(digit, (int, np.integer)) or not 0 <= digit <= 9:
            raise ValueError("Expected a single digit")
        predictions.append(int(digit))
    correct = np.array(predictions) == labels
    print(name, len(code), "bytes", int(correct.sum()), "/", len(correct),
          "%.2f%%" % (100 * correct.mean()), flush=True)
    return correct


def audit(folder=DATA):
    """Check all the bundled programs on the training holdout only."""
    images, labels = data(folder)
    print("Training holdout")
    results = {}
    for name, expected in EXPECTED.items():
        results[name] = evaluate(name, images[-10000:], labels[-10000:])
        if results[name].sum() != expected:
            raise ValueError("Different hit count for " + name)
    old, new = results["consensus.py"], results[FROZEN]
    print("Both correct", (old & new).sum())
    print("Only covariance correct", (~old & new).sum())
    print("Only Consensus correct", (old & ~new).sum())
    print("Both wrong", (~old & ~new).sum())


def official(folder=DATA):
    """Score only the frozen PDA file. Check its checksum before running."""
    print("Official test")
    return int(evaluate(FROZEN, *data(folder, test=True)).sum())


if __name__ == "__main__":
    audit()
