"""Numerical regression tests for the Step 3 observation and decision rules."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_stage3_benchmark import (
    ROOT, bounds, cutoff_order, even_coordinates, innovation, make_experiment, smallest_passing,
)

import numpy as np
from scipy.stats import binom


class Stage3BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((ROOT / "protocol/step03_benchmark.json").read_text(encoding="utf-8"))
        schedules = json.loads((ROOT / "results/step03/schedules.json").read_text(encoding="utf-8"))
        self.arms = schedules["families"][schedules["primary_family"]]["arms"]

    def test_pairing_is_ordered_and_requires_both_signs(self):
        readings = [{"salt_mM": 100, "command_mV": v} for v in (50, 0, -50, -50, 50)]
        operator, design = even_coordinates(readings, 1)
        np.testing.assert_array_equal(operator @ np.arange(6), [1, 1, 3.5, 5])
        np.testing.assert_array_equal(design.sum(axis=0), [1, 2, 1])
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            even_coordinates(readings[:-1], 0)

    def test_single_magnitude_has_identically_zero_detection_score(self):
        arm = self.arms["single_magnitude_pair"]
        with np.load(ROOT / "results/step03/profile_bank.npz", allow_pickle=False) as bank:
            experiment = make_experiment(bank, arm, self.protocol, 5, .3)
        self.assertEqual(experiment.noise_map.shape, (0, 20))
        sample = innovation(self.protocol, "null", 1, (0,), 32, 21)
        scores, profiles = experiment.score(experiment.truth_bank[2, 3, 6], sample)
        np.testing.assert_array_equal(scores, np.zeros(32))
        np.testing.assert_array_equal(profiles, np.zeros((32, 7)))

    def test_rank_rule_keeps_reference_and_changes_weak_terminal_direction(self):
        for name, dimensions in [("single_magnitude_zero", (1, 0)),
                                 ("conventional_full_signed", (3, 2)),
                                 ("full_signed_independent_calibration", (4, 4))]:
            with self.subTest(schedule=name), np.load(ROOT / "results/step03/profile_bank.npz") as bank:
                primary = make_experiment(bank, self.arms[name], self.protocol, 5, 0)
                sensitivity = make_experiment(bank, self.arms[name],
                                              {**self.protocol, "projection_relative_cutoff": 1e-11}, 5, 0)
                self.assertEqual((primary.noise_map.shape[0], sensitivity.noise_map.shape[0]), dimensions)
                for model in (primary, sensitivity):
                    covariance = model.noise_map @ model.noise_map.T
                    np.testing.assert_allclose(covariance, np.eye(len(covariance)), atol=1e-9)

    def test_cutoff_order_and_binomial_endpoints(self):
        n = 4096
        k = cutoff_order(n, .05, 27)
        self.assertLessEqual(binom.sf(k - 1, n, .95), .05 / 27)
        self.assertGreater(binom.sf(k - 2, n, .95), .05 / 27)
        self.assertEqual(bounds(0, n)[0], 0)
        self.assertEqual(bounds(n, n)[1], 1)
        self.assertAlmostEqual(bounds(0, n)[1], 1 - .05 ** (1 / n))

    def test_amplitude_decision_checks_each_sign_and_larger_levels(self):
        cells = [{"amplitude_uC_m2": a, "lower95": b}
                 for a, b in [(-1, .9), (1, .9), (-2, .7), (2, .9), (-3, .9), (3, .9)]]
        self.assertEqual(smallest_passing(cells, .8), 3)
        self.assertIsNone(smallest_passing(cells, .95))

    def test_roles_are_reproducible_and_disjoint(self):
        samples = [innovation(self.protocol, role, 0, (0, 0, 0), 8, 20)
                   for role in ("calibrate", "null", "alternative")]
        self.assertFalse(np.any(samples[0] == samples[1]))
        self.assertFalse(np.any(samples[1] == samples[2]))
        np.testing.assert_array_equal(samples[1], innovation(self.protocol, "null", 0, (0, 0, 0), 8, 20))


if __name__ == "__main__":
    unittest.main()
