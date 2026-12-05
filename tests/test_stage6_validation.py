"""Regression checks for cross-model inference and Gaussian alias bounds."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_stage6_validation import (
    ROOT, align, choose_partition, distance_and_detrended, paired_power, parity_contrast,
    species_check, terminal_covariance, verify_frozen_inference,
)


class Stage6IndependentValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        results = ROOT / "results"
        cls.frozen = json.loads((results / "step05/inference_summary.json").read_text(encoding="utf8"))
        cls.result = json.loads((results / "step06/validation_summary.json").read_text(encoding="utf8"))
        cls.protocol = json.loads((ROOT / "protocol/step06_independent_validation.json").read_text(encoding="utf8"))
        cls.schedules = json.loads((results / "step04/candidate_schedules.json").read_text(encoding="utf8"))
        arrays = []
        for file in ("step03/profile_bank.npz", "step05/forward_truth.npz", "step06/reduced_transport.npz"):
            with np.load(results / file, allow_pickle=False) as content:
                arrays.append(dict(content))
        cls.bank, cls.cpc, cls.reduced = arrays

    def test_independent_axes_and_species_balance(self):
        align(self.cpc, self.reduced, self.bank)
        even, odd = parity_contrast(self.reduced["truth_mean_fA"], 3)
        np.testing.assert_array_equal(even, even[..., ::-1])
        np.testing.assert_array_equal(odd, -odd[..., ::-1])
        expected = self.reduced["truth_mean_fA"] - self.reduced["truth_mean_fA"][:, 3:4]
        np.testing.assert_allclose(even + odd, expected, atol=1e-10, rtol=0)
        np.testing.assert_allclose(self.reduced["truth_shifted_species_current_fA"].sum(axis=-1),
                                   self.reduced["truth_shifted_mean_fA"], atol=1e-8, rtol=0)

    def test_step5_inputs_and_all_twenty_cutoffs_are_unchanged(self):
        cutoffs = verify_frozen_inference(self.frozen)
        self.assertEqual(len(cutoffs), 20)
        self.assertTrue(self.result["frozen_cutoffs_unchanged"])

    def test_gaussian_distance_preserves_covariance_and_even_overlap(self):
        terminal = [{"salt_mM": 100, "command_mV": v} for v in (-50, 50, 0, -50, 50)]
        pure_slope = np.array([r["command_mV"] for r in terminal]) * 1e-4
        covariance = terminal_covariance(terminal, 5, .3)
        expected = np.sqrt(pure_slope @ np.linalg.solve(covariance, pure_slope))
        raw, detrended, even = distance_and_detrended(terminal, pure_slope, 5, .3)
        self.assertAlmostEqual(raw, expected, places=14)
        self.assertAlmostEqual(detrended, 0, places=14)
        self.assertAlmostEqual(even, 0, places=14)
        self.assertAlmostEqual(paired_power(0, .05), .05)
        self.assertAlmostEqual(paired_power(norm.ppf(.80) - norm.ppf(.05), .05), .80)

    def test_species_interval_solution_and_equal_clock_data(self):
        for cation, even, eta in ((1, 2, .5), (-1, -2, .5), (3, 2, 1), (1, -2, 0), (1, 0, 0)):
            self.assertEqual(choose_partition(cation, even), eta)
        rows = species_check(self.reduced, self.schedules, self.result["signed_oracle_rows"], self.protocol)
        self.assertEqual(rows, self.result["species_rows"])
        for r in rows:
            self.assertEqual((r["charged_seconds"], r["readout_seconds"]), (153.5, 6.0))
            if r["partition"] == "least_separation":
                self.assertAlmostEqual(r["species_gap_fA"], 0, places=12)
                self.assertAlmostEqual(r["combined_distance"], r["raw_distance"], places=12)


if __name__ == "__main__":
    unittest.main()
