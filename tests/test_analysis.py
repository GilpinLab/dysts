"""
Test the analysis functions
"""

import unittest

import numpy as np

from dysts.analysis import mutual_information


class TestMutualInformation(unittest.TestCase):
    def test_mutual_information_gaussian(self):
        # Two normal variables with correlation rho have -log(1 - rho^2) / 2,
        # whatever the units of the variables
        rng = np.random.default_rng(0)
        x, noise = rng.normal(size=(2, 200_000))
        for rho in [0, 0.6, 0.9]:
            y = rho * x + np.sqrt(1 - rho**2) * noise
            expected = -np.log(1 - rho**2) / 2
            for scale in [0.01, 1, 100]:
                mi = mutual_information(scale * x, y)
                self.assertAlmostEqual(mi, expected, delta=0.02)


if __name__ == "__main__":
    unittest.main()
