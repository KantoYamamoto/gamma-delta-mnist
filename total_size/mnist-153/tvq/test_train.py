"""Numerical checks for the hard projection and the gradient used by the STE."""
import unittest

import numpy as np

import train_consensus as t
from compact.train_fourier140 import alphabet
from .train import gradient, project, trajectory
from .verify import encode, indices, reference


class TestTVQ(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(983)
        w = rng.normal(size=(100, 10))
        for table in (alphabet(), t.table()):
            distances = np.linalg.norm(w[:, None] - table, axis=2)
            np.testing.assert_array_equal(project(w, table), distances.argmin(1))
            # Two pairs of ASCII values decode to duplicate rows at 153 B.
            np.testing.assert_array_equal(table[project(table, table)], table)

    def test_payload(self):
        for size in (140, 153):
            ids = reference(size)
            self.assertEqual(len(encode(ids, size)), size)
            for bad in (39, 92, 10, 0, 127):
                with self.assertRaises(ValueError):
                    indices(bytes([bad]) * len(ids), size)

    def test_hard_weight_gradient(self):
        # Check the differentiable loss at Q. A finite difference through
        # the argmin itself would miss the straight-through approximation.
        rng = np.random.default_rng(1)
        x = rng.normal(size=(48, 48))
        y = rng.integers(10, size=len(x))
        q = alphabet()[reference(140)].astype(float)
        direction = rng.normal(size=q.shape)
        teacher = rng.normal(size=q.shape)

        def robust(weight):
            z = x @ weight
            rows = np.arange(len(y))
            z[rows, y] -= .09
            z /= .27
            ce = np.logaddexp.reduce(z, axis=1) - z[rows, y]
            capped = np.minimum(ce, -np.log(1e-20))
            scale = 1 + .16 * capped
            return .27 * (capped / scale + (ce - capped) / scale**2).mean()

        def reconstruct(weight):
            return np.abs(x @ weight - x @ teacher).mean()

        for objective, target in [(robust, None), (reconstruct, teacher)]:
            delta = direction * 1e-6
            numeric = (objective(q + delta) - objective(q - delta)) / 2e-6
            exact = (gradient(x, y, q, target) * direction).sum()
            self.assertAlmostEqual(exact, numeric, places=7)

    def test_latent_crosses_boundary(self):
        # No single Adam step of length .004 crosses the boundary at .5.
        # Replacing the latent state with its projection would stay at zero.
        table = np.array([[0.], [1.]])
        x = np.ones((10, 1))
        path = list(trajectory(x, np.zeros(10), table, table[:1], table[1:],
                               seed=11, steps=400, period=25))
        self.assertEqual(path[0][0], 0)
        self.assertEqual(path[-1][0], 1)


if __name__ == '__main__':
    unittest.main()
