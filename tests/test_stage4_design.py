"""Regression checks for the Step 4 acquisition and discriminability benchmark."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_stage4_design import (
    ROOT, bounded_profile_drop, even_coordinates, geometry_distance, make_assay,
)


class Stage4DiscriminationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        output = ROOT / "results/step04"
        cls.protocol = json.loads((ROOT / "protocol/step04_design.json").read_text(encoding="utf-8"))
        cls.schedules = json.loads((output / "candidate_schedules.json").read_text(encoding="utf-8"))
        with np.load(ROOT / "results/step03/profile_bank.npz", allow_pickle=False) as bank:
            cls.bank = dict(bank)
        with np.load(output / "mechanisms.npz", allow_pickle=False) as mechanisms:
            cls.mechanisms = dict(mechanisms)
        idx = list(cls.mechanisms["name"]).index(cls.protocol["nominal_rectification_name"])
        cls.design_case = cls.mechanisms["mean_fA_per_scale"][idx]

    def assay(self, name, rho=0):
        return make_assay(self.bank, self.design_case, self.schedules["arms"][name], self.protocol, 5, rho)

    def test_scalar_bound_interior_boundary_and_zero_direction(self):
        inner = np.array([-2., -.1, 0., .1, 2.])
        result = bounded_profile_drop(inner, 2, .1)
        np.testing.assert_allclose(result, [.38, .005, 0, .005, .38])
        np.testing.assert_array_equal(bounded_profile_drop(inner, 0, .1), np.zeros(5))

    def test_bounded_score_matches_direct_minimization(self):
        model = self.assay("baseline_100mM_full_signed_both_references", rho=.3)
        y = np.random.default_rng(87).normal(size=len(model.projection)) + .13 * model.nominal_shift
        losses = np.zeros(model.templates.shape[:2])
        for index in np.ndindex(*losses.shape):
            residual = y - model.templates[index]

            def objective(delta):
                return np.square(residual - delta * model.nominal_shift).sum()

            fitted = minimize_scalar(objective, bounds=(-model.limit, model.limit), method="bounded",
                                     options={"xatol": 1e-13})
            losses[index] = min(fitted.fun, objective(-model.limit), objective(model.limit))
        expected = losses[:, model.zero].min() - losses.min()
        self.assertAlmostEqual(model.score(y[None, :])[0], expected, places=9)

    def test_exact_alias_holds_before_nuisance_projection(self):
        settings = [name for name in self.schedules["baseline_names"] if "reference" in name or "three_salt" in name]
        for name in settings:
            with self.subTest(name=name):
                assay = self.assay(name)
                arm = self.schedules["arms"][name]
                even, _ = even_coordinates(arm["terminal_sequence"], len(arm["calibration_observations"]))
                uniform = assay.extract_raw(self.bank["mean_fA"][1, 1, assay.zero])
                charged = assay.extract_raw(self.bank["mean_fA"][1, 1, -1])
                counterfeit = assay.extract_raw(self.mechanisms["wall_signature_fA"][1, 1, -1])
                np.testing.assert_allclose(even @ uniform + even @ counterfeit, even @ charged, atol=1e-8, rtol=0)

    def test_paid_proxy_changes_charge_distance_within_cost(self):
        without = self.assay("baseline_100mM_full_signed_repeats")
        with_ref = self.assay("baseline_100mM_full_signed_rectification_control")
        self.assertLess(geometry_distance(without, self.bank), .01)
        self.assertGreater(geometry_distance(with_ref, self.bank), 2)
        for model in (without, with_ref):
            self.assertLess(np.linalg.norm(model.rectification), 1e-8)
            np.testing.assert_allclose(model.mapped_noise @ model.mapped_noise.T, np.eye(len(model.projection)),
                                       atol=1e-9)


if __name__ == "__main__":
    unittest.main()
