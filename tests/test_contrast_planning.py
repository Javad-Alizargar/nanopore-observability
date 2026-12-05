import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from contrast_planning import (  # noqa: E402
    conditional_norm,
    distance_for_power,
    two_sided_power,
    within_salt_covariance,
)


class ContrastPlanningTests(unittest.TestCase):
    def test_per_salt_offsets_absorb_constant_contrast(self):
        signal = [3.0, 3.0, -2.0, -2.0]
        salts = [10, 10, 100, 100]
        nuisance = np.equal.outer(salts, [10, 100])
        covariance = within_salt_covariance(salts, 0.3)
        self.assertEqual(conditional_norm(signal, covariance, nuisance), 0)
        self.assertGreater(conditional_norm(signal, covariance), 0)

    def test_independent_calibration_matches_marginal_contrast_norm(self):
        signal = np.array([1.0, 2.0, -1.5, -2.0])
        salts = [10, 10, 100, 100]
        nuisance = np.equal.outer(salts, [10, 100]).astype(float)
        covariance = within_salt_covariance(salts, 0.3)
        calibration_sd_ratio = 2.0
        calibrated = conditional_norm(signal, covariance, nuisance, calibration_sd_ratio)
        marginal = covariance + calibration_sd_ratio**2 * nuisance @ nuisance.T
        self.assertAlmostEqual(calibrated, conditional_norm(signal, marginal), places=12)
        self.assertLess(conditional_norm(signal, covariance, nuisance), calibrated)
        self.assertLess(calibrated, conditional_norm(signal, covariance))

    def test_signed_pair_parity_change_preserves_information(self):
        signal = np.array([1.0, 3.0, -1.0, -2.0])
        salts = [10, 10, 100, 100]
        nuisance = np.equal.outer(salts, [10, 100]).astype(float)
        covariance = within_salt_covariance(salts, 0.3)
        pair_to_parity = np.array([[1, 1, 0, 0], [1, -1, 0, 0],
                                   [0, 0, 1, 1], [0, 0, 1, -1]]) / 2.0
        expressed_in_parity = conditional_norm(
            pair_to_parity @ signal,
            pair_to_parity @ covariance @ pair_to_parity.T,
            pair_to_parity @ nuisance,
        )
        self.assertAlmostEqual(expressed_in_parity, conditional_norm(signal, covariance, nuisance), places=12)

    def test_two_sided_score_power(self):
        self.assertAlmostEqual(two_sided_power(0.0), 0.05, places=12)
        threshold = distance_for_power()
        self.assertAlmostEqual(threshold, 2.801581787013579, places=11)
        self.assertAlmostEqual(two_sided_power(threshold), 0.80, places=11)
        self.assertAlmostEqual(two_sided_power(-threshold), 0.80, places=11)


if __name__ == "__main__":
    unittest.main()
