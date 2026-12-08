"""
Test the models and regularizer
> python test_generation.py
"""

#!/usr/bin/env python
import os
import random
import sys
import unittest

import numpy as np

import dysts.flows as dfl
import dysts.maps as dmp
from dysts.base import DynMap, DynSys
from dysts.flows import Lorenz
from dysts.systems import get_attractor_list

WORKING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(WORKING_DIR, "tests", "test_data")

sys.path.insert(1, os.path.join(WORKING_DIR, "dysts"))

NUM_TEST_SYSTEMS = 10


class TestModels(unittest.TestCase):
    """
    Tests integration
    """

    def test_trajectory(self):
        """
        Test generating a trajectory
        """
        model = Lorenz()
        sol = model.make_trajectory(100)
        assert sol is not None, "Generated trajectory is None"
        assert sol.shape == (100, 3), "Generated time series has the wrong shape"  # type: ignore

        # Check custom initial condition passes
        sol = model.make_trajectory(10, init_cond=np.array([2, 2, 2]))

    def test_trajectory_noise(self):
        """
        Test generating a trajectory with stochasticity
        """
        # check if sdeint is installed
        try:
            import sdeint  # type: ignore
        except ImportError:
            self.skipTest("sdeint is not installed")

        model = Lorenz()
        sol = model.make_trajectory(100, noise=0.01)
        assert sol is not None, "Generated trajectory is None"
        assert sol.shape == (100, 3), "Generated time series has the wrong shape"  # type: ignore

    def test_random_continuous_systems(self):
        continuous_systems = get_attractor_list(sys_class="continuous")
        random_systems = random.sample(
            continuous_systems, min(NUM_TEST_SYSTEMS, len(continuous_systems))
        )

        for system_name in random_systems:
            with self.subTest(system=system_name):
                print(f"Testing {system_name}")
                system = getattr(dfl, system_name)()
                self.assertIsInstance(system, DynSys)

                sol = system.make_trajectory(256, return_times=True)
                self.assertIsInstance(sol, tuple)
                self.assertEqual(len(sol), 2)
                self.assertIsInstance(sol[0], np.ndarray)
                self.assertIsInstance(sol[1], np.ndarray)
                self.assertEqual(sol[0].shape[0], 256)
                self.assertEqual(sol[1].shape[0], 256)

    def test_random_discrete_maps(self):
        discrete_maps = get_attractor_list(sys_class="discrete")
        random_systems = random.sample(
            discrete_maps, min(NUM_TEST_SYSTEMS, len(discrete_maps))
        )

        for system_name in random_systems:
            with self.subTest(system=system_name):
                print(f"Testing {system_name}")
                system = getattr(dmp, system_name)()
                self.assertIsInstance(system, DynMap)

                sol = system.make_trajectory(256)
                self.assertIsInstance(sol, np.ndarray)
                self.assertEqual(sol.shape[0], 256)


class TestRemovedDelaySystems(unittest.TestCase):
    """Delay systems were removed; asking for one raises an error that says how to downgrade"""

    def test_removed_names_raise(self):
        import dysts.base
        import dysts.utils

        for module, name in [
            (dfl, "MackeyGlass"),
            (dfl, "PiecewiseCircuit"),
            (dysts.base, "DynSysDelay"),
            (dysts.utils, "ddeint"),
        ]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ImportError, r'dysts<=0\.99'):
                    getattr(module, name)

        with self.assertRaisesRegex(ImportError, r"MackeyGlass was removed"):
            from dysts.flows import MackeyGlass  # noqa: F401

        with self.assertRaisesRegex(ImportError, r'dysts<=0\.99'):
            get_attractor_list(sys_class="delay")

    def test_removed_names_not_listed(self):
        names = get_attractor_list()
        self.assertNotIn("MackeyGlass", names)
        self.assertNotIn("MackeyGlass", dir(dfl))
        self.assertEqual(names, get_attractor_list(sys_class="continuous_no_delay"))


class TestJacobian(unittest.TestCase):
    """Perform a grad check to ensure that the Jacobian is implemented correctly"""

    def test_all_jacobians(self):
        eps = 1e-8

        equation_names = get_attractor_list()
        for name in equation_names:
            eq = getattr(dfl, name)()

            # skip if no analytic Jacobian implemented
            if not eq.has_jacobian():
                continue

            jac_analytic = eq.jac(eq.ic, 0)

            d = len(eq.ic)
            jac_fd = np.zeros((d, d))
            for i in range(d):
                # central difference with a step scaled to the size of the coordinate
                h = eps * (1 + abs(eq.ic[i]))
                ei = np.zeros(d)
                ei[i] = h
                jac_fd[:, i] = (
                    np.array(eq.rhs(eq.ic + ei, 0)) - np.array(eq.rhs(eq.ic - ei, 0))
                ) / (2 * h)

            self.assertTrue(
                np.allclose(jac_analytic, jac_fd, atol=1e-5),
                f"Jacobian for {name} is incorrect",
            )


if __name__ == "__main__":
    unittest.main()
