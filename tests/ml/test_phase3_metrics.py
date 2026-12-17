import unittest

import numpy as np

from ml.gan.evaluation.phase3 import kernel_distance


class KernelDistanceTest(unittest.TestCase):
    def test_matches_direct_unbiased_estimator(self):
        real = np.array([[0.1, 0.2], [0.3, 0.5], [0.2, 0.8]], dtype=np.float64)
        fake = np.array([[0.6, 0.7], [0.8, 0.4], [0.9, 0.3]], dtype=np.float64)

        def kernel(a, b):
            return (np.dot(a, b) / 2 + 1) ** 3

        within_real = sum(kernel(a, b) for i, a in enumerate(real) for j, b in enumerate(real) if i != j) / 6
        within_fake = sum(kernel(a, b) for i, a in enumerate(fake) for j, b in enumerate(fake) if i != j) / 6
        cross = sum(kernel(a, b) for a in real for b in fake) / 9
        self.assertAlmostEqual(kernel_distance(real, fake), within_real + within_fake - 2 * cross)


if __name__ == "__main__":
    unittest.main()
