"""Regression checks for the calibrated signed-amplitude confidence sets."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_stage4_design import ROOT, make_assay
from run_stage5_inference import (
    build_sets, cutoff_order, decisions, exact_alias_center, innovations, profile_loss, validate_bank_axes,
)


class Stage5ConfidenceSetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = (
            ROOT / "results/step03/profile_bank.npz",
            ROOT / "results/step04/mechanisms.npz",
            ROOT / "results/step05/forward_truth.npz",
        )
        arrays = []
        for path in files:
            with np.load(path, allow_pickle=False) as data:
                arrays.append(dict(data))
        cls.bank, mechanisms, cls.fresh = arrays
        cls.mechanism = mechanisms["mean_fA_per_scale"][list(mechanisms["name"]).index("stage3_rectification")]
        cls.stage4 = json.loads((ROOT / "protocol/step04_design.json").read_text(encoding="utf-8"))
        cls.schedules = json.loads((ROOT / "results/step04/candidate_schedules.json").read_text(encoding="utf-8"))

    def assay(self, arm):
        return make_assay(self.bank, self.mechanism, self.schedules["arms"][arm], self.stage4, 5, .3)

    def test_symmetric_root_calibration_order_is_valid_and_minimal(self):
        n, cells = 4096, 3780
        k = cutoff_order(n, .05, cells)
        self.assertEqual(k, 3948)
        self.assertLessEqual(binom.sf(k - 1, n, .95), .05 / cells)
        self.assertGreater(binom.sf(k - 2, n, .95), .05 / cells)

    def test_alias_expands_sets_and_never_attributes_retained_endpoint(self):
        losses = np.array([[0.1, 8, 7, 9, 7, 8, 4], [5, 2, 2, 1, 0, 2, 3]])
        cutoff = np.ones(losses.shape[1])
        masks, flags = build_sets(losses, cutoff, 3.84, 10, 3, [0, 6])
        self.assertFalse(flags.any())
        self.assertFalse(masks["calibrated"][0, 3])
        self.assertTrue(masks["alias_admitting"][0, 3])
        self.assertTrue(np.all(masks["calibrated"] <= masks["alias_admitting"]))
        self.assertTrue(np.all(~masks["alias_admitting"][:, [0, 6]].any(axis=1) | masks["alias_admitting"][:, 3]))

    def test_misfit_fallback_and_direction_states(self):
        levels = np.array([1., 0., -1.])
        example = np.array([[1, 0, 0], [1, 0, 1], [1, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], dtype=bool)
        flag = np.array([False, False, False, False, False, True])
        masks, state = decisions(example, flag, levels, 1)
        self.assertTrue(masks[-1].all())
        for row, status in enumerate(("sign_plus", "both_signs_no_zero", "zero_or_nonzero",
                                      "zero_only", "sign_minus", "model_inadequate")):
            self.assertEqual(np.flatnonzero(state[status]).tolist(), [row])

    def test_absolute_loss_recovers_stage4_detections_and_rank_zero(self):
        for arm in ("candidate_0033", "baseline_100mM_full_signed_both_references", "baseline_100mM_pm50_pair"):
            with self.subTest(arm=arm):
                model = self.assay(arm)
                noise = innovations(1235, "validation", (4,), 32, model.mapped_noise.shape[1])
                data = noise @ model.mapped_noise.T + .075 * model.nominal_shift
                losses = profile_loss(model, data)
                np.testing.assert_allclose(losses[:, model.zero] - losses.min(axis=1),
                                           model.score(data), atol=1e-10, rtol=0)
                if model.projection.shape[0] == 0:
                    np.testing.assert_array_equal(losses, 0)
                    masks, flagged = build_sets(losses, np.zeros(7), 3.84, 0, model.zero, [0, 6])
                    self.assertTrue(all(mask.all() for mask in masks.values()))
                    self.assertFalse(flagged.any())

    def test_fresh_raw_alias_uses_same_measurement_law(self):
        validate_bank_axes(self.bank, self.fresh)
        for arm in ("candidate_0033", "candidate_0484", "baseline_three_salt_full_signed"):
            model = self.assay(arm)
            for geometry in range(len(self.fresh["truth_name"])):
                for level in (0, 6):
                    _, error = exact_alias_center(model, self.fresh, geometry, level)
                    self.assertLess(error, 1e-8)

    def test_innovation_roles_and_draw_reuse_are_explicit(self):
        calibration = innovations(123, "cutoff", (1, 2, 3), 8, 2)
        validation = innovations(123, "validation", (1, 2, 3), 8, 2)
        alias = innovations(123, "alias", (1, 2, 3), 8, 2)
        self.assertFalse(np.array_equal(calibration, validation))
        self.assertFalse(np.array_equal(validation, alias))
        np.testing.assert_array_equal(alias, innovations(123, "alias", (1, 2, 3), 8, 2))


if __name__ == "__main__":
    unittest.main()
