"""Rebuild two weight strings at three offsets using only MNIST training data.

Run python -B -m calibration.train from total_size/mnist-153. Pass --save
to regenerate the five new programs in a working copy.
"""
import argparse
from pathlib import Path

import numpy as np

import train_consensus as t
from mimo.receiver import check, encode
from mimo.train_refocus import load_parent

HERE = Path(__file__).parent
REFERENCE = "mimo/trial_refocus"
BASE_OFFSET = 475


def features(raw, offset):
    # In t.basis units a constant adds (28 * 27) times its value to DC.
    shifted = raw.copy()
    shifted[:, 0] += 756 * offset
    return t.std(shifted)


def crossovers(refit):
    """Recombine differing PDA symbols, allowing Consensus at the last position."""
    pda = load_parent("mimo/candidate_covariance")
    consensus = load_parent("consensus")
    # Features 5 and 6 (one-based) represent the same measurement. Align
    # the shared 'U' before comparing the two strings.
    pda[4:6] = pda[4:6][::-1]
    differing = np.flatnonzero(refit != pda)
    assert len(differing) == 10 and differing[-1] == 53
    positions = differing[:-1]
    mask = np.arange(2 ** len(positions))[:, None] >> np.arange(len(positions)) & 1
    children = np.tile(refit, (len(mask), 1))
    children[:, positions] = np.where(mask, pda[positions], refit[positions])
    pool = children.repeat(3, axis=0)
    pool[:, -1] = np.tile([refit[-1], pda[-1], consensus[-1]], len(children))
    return pool


def select_child(raw, table, refit):
    """The development split was reused. This is a selection score."""
    pool = crossovers(refit)
    x = features(raw[t.n:], BASE_OFFSET)
    labels = t.Y[t.n:]
    counts = []
    for group in np.array_split(pool, 48):
        predictions = (x @ table[group]).argmax(2)
        counts.extend((predictions == labels).sum(1))
    child = pool[np.argmax(counts)]
    print(len(pool), "crossovers, changed positions", np.flatnonzero(child != refit) + 1)
    return child


def offsets(fit, labels, table, ids):
    """Compare fitting accuracy with a smooth margin objective on the same grid."""
    hits, losses = [], []
    for k in range(450, 501):
        x = features(fit, k)
        correct = ((x @ table[ids]).argmax(1) == labels).sum()
        loss = t.game(x, labels, table, ids[None], margin=.067, T=.104,
                      part=.04, discrete=.34)[0]
        hits.append((int(correct), -k))
        losses.append((float(loss), k))
    return {"": BASE_OFFSET, "_hits": -max(hits)[1], "_margin": min(losses)[1]}


def run(save=False):
    raw = t.basis(t.images)
    table = t.table()
    refit = load_parent(REFERENCE)
    child = select_child(raw, table, refit)
    for name, ids in [("refit", refit), ("crossover", child)]:
        choices = offsets(raw[:t.n], t.Y[:t.n], table, ids)
        for suffix, k in choices.items():
            path = HERE / (name + suffix + ".py")
            baseline = name == "refit" and not suffix
            if baseline:
                path = Path(REFERENCE + ".py")
            source = encode(ids, k)
            assert len(source) == 153 and all(32 <= c <= 126 for c in source)
            predictions = (features(raw, k) @ table[ids]).argmax(1)
            correct = int((predictions[:t.n] == t.Y[:t.n]).sum())
            holdout = check(source, predictions[t.n:])
            if save and not baseline:
                path.write_bytes(source)
            if path.read_bytes() != source:
                raise ValueError(f"Different program for {path}")
            print(path.name, k, correct, holdout, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="write the five new programs")
    run(parser.parse_args().save)
