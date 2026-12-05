import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_wall_units import sigma_to_wall_q, wall_q_to_sigma


class WallUnitsTests(unittest.TestCase):
    def setUp(self):
        self.radius_m = 5e-9
        self.epsilon_F_m = 8.8541878128e-12 * 78.5
        self.thermal_V = 8.314462618 * 298.15 / 96485.33212

    def test_physical_sign_and_round_trip(self):
        wall_q = np.array([-0.01, 0.0, 0.012])
        charge = wall_q_to_sigma(wall_q, self.radius_m, self.epsilon_F_m, self.thermal_V)
        self.assertAlmostEqual(charge[0] * 1e3, -0.0357154466, places=9)
        np.testing.assert_array_equal(np.sign(charge), np.sign(wall_q))
        np.testing.assert_allclose(
            sigma_to_wall_q(charge, self.radius_m, self.epsilon_F_m, self.thermal_V), wall_q,
            atol=1e-16, rtol=1e-15,
        )

    def test_fixed_surface_charge_scales_with_radius(self):
        sigma = -1e-4
        at_reference = sigma_to_wall_q(sigma, self.radius_m, self.epsilon_F_m, self.thermal_V)
        at_double_radius = sigma_to_wall_q(sigma, 2 * self.radius_m, self.epsilon_F_m, self.thermal_V)
        self.assertAlmostEqual(at_double_radius, 2 * at_reference)

    def test_invalid_scaling_and_nonfinite_input(self):
        with self.assertRaises(ValueError):
            sigma_to_wall_q(-1e-4, 0, self.epsilon_F_m, self.thermal_V)
        with self.assertRaises(ValueError):
            wall_q_to_sigma(np.inf, self.radius_m, self.epsilon_F_m, self.thermal_V)


if __name__ == "__main__":
    unittest.main()
