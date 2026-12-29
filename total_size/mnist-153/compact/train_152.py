"""Try two ways of saving one byte in the 153-byte MIMO program.

Run from total_size/mnist-153/ with python -m compact.train_152. Only the MNIST
training files are used. Six initializations are compared per model.
"""
import numpy as np
import train_consensus as t
from mimo.train_pda import full_start, refinement
from mimo.compact import maps, generate, check
from .train_ink149 import loss, recompress


STARTS = ((11, 475), (27, 422), (43, 527), (59, 395), (75, 450), (91, 572))


def fourth_powers():
    """Use one fewer character in the decoder, retaining a three-digit offset."""
    table = (np.arange(3, 13)**4 % t.chars[:, None]).astype('d')
    table -= table.mean(1, keepdims=True)
    table = (.5 * table / table.std()).astype('f')
    raw = t.basis(t.images)
    shift = np.zeros_like(raw)
    shift[:, 0] = 756
    choices = []
    for seed, offset in STARTS:
        x = t.std(raw + offset * shift)
        _, best = full_start(x, table, *t.learner(x), seed)
        ids = refinement(x, table, best, seed)
        _, k = t.calibrate(raw[:t.n] @ table[ids] / 756, t.Y[:t.n], table[ids[0]], 100, 999)
        x = t.std(raw + k * shift)
        expression = 'X*g(g(X))+' + str(int(k))
        source = generate(expression, 0, 1, ids).replace(b'47**c_[6:16]', b'c_[3:13]**4')
        cost = loss(x, table, ids)
        print('fourth', seed, k, cost, t.counts(x, table[ids]), flush=True)
        choices.append((cost, seed, source))
    save('student_fourth', choices)


def contrast():
    """Retain the decoder and replace +475 by the image-dependent +~X."""
    table = t.table()
    expression, x = maps(1, '~X')
    teacher = t.learner(x)
    group = []
    for seed, _ in STARTS:
        _, best = full_start(x, table, *teacher, seed)
        group.append(refinement(x, table, best, seed))
    group = np.stack(group)
    print('uncompressed', t.counts(x, table[group].mean(0)), flush=True)
    choices = []

    def record(seed, ids):
        cost = loss(x, table, ids)
        print('contrast', seed, cost, t.counts(x, table[ids]), flush=True)
        choices.append((cost, seed, generate(expression, 0, -1, ids)))

    for (seed, _), ids in zip(STARTS, group):
        record(seed, ids)
    for seed in (545, 629, 713, 797):
        record(seed, recompress(x, table, group, seed))
    save('student_contrast', choices)


def save(name, choices):
    cost, seed, source = min(choices)
    assert len(source) == 152
    hits = check(source)
    with open('compact/' + name + '.py', 'wb') as stream:
        stream.write(source)
    print('selected', name, seed, cost, hits, flush=True)


if __name__ == '__main__':
    fourth_powers()
    contrast()
