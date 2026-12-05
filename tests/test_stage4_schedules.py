from collections import Counter
import json
from pathlib import Path
import sys
import unittest


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from stage4_schedules import (  # noqa: E402
    BUDGET,
    ELECTRODE,
    PREFILLED_SALT,
    RECTIFICATION,
    TIMING,
    active_cost,
    build_library,
    identity,
    terminal_sequence,
)


class Stage4ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = build_library()
        cls.arms = cls.library["arms"]

    def test_recorded_library_reproduces_unique_ordered_arms(self):
        recorded = json.loads((PROJECT / "results/step04/candidate_schedules.json").read_text(encoding="utf-8"))
        self.assertEqual(recorded, self.library)
        self.assertEqual(len(self.arms), self.library["arm_count"])
        self.assertEqual(len({identity(arm) for arm in self.arms.values()}), len(self.arms))
        self.assertEqual(list(self.arms)[:len(self.library["baseline_names"])], self.library["baseline_names"])
        self.assertEqual({len(arm["salt_order_mM"]) for arm in self.arms.values()}, {1, 2, 3})

    def test_baselines_use_the_common_budget(self):
        expected = {
            "baseline_100mM_full_signed_repeats": (84, 144.3, 0),
            "baseline_100mM_pm50_zero_replicates": (129, 153.3, 0),
            "baseline_100mM_pm50_pair": (88, 150.7, 0),
            "baseline_100mM_full_signed_rectification_control": (84, 150.3, 0),
            "baseline_100mM_full_signed_both_references": (84, 153.3, 0),
            "baseline_three_salt_full_signed": (21, 153.5, 2),
            "baseline_three_salt_alternating_signed": (21, 153.0, 2),
        }
        self.assertEqual(list(expected), self.library["baseline_names"])
        for name, (terminal_count, active, exchanges) in expected.items():
            with self.subTest(name=name):
                arm = self.arms[name]
                self.assertEqual(arm["terminal_count"], terminal_count)
                self.assertEqual(arm["timing"]["active_seconds"], active)
                self.assertEqual(arm["timing"]["terminal_cost"]["salt_exchange_count"], exchanges)

    def test_feasibility_polarity_balance_and_maximal_complete_repeats(self):
        for name, arm in self.arms.items():
            with self.subTest(name=name):
                timing = arm["timing"]
                salts = arm["salt_order_mM"]
                supports = tuple(tuple(support) for support in arm["voltage_support_mV_by_block"])
                repeats = arm["complete_repetitions_by_block"]
                reference_kinds = tuple(ref["kind"] for ref in arm["calibration_observations"])
                expected_initial_exchange = salts[0] != PREFILLED_SALT
                self.assertEqual(timing["initial_exchange"], expected_initial_exchange)
                self.assertEqual(timing["terminal_cost"]["salt_exchange_count"], len(salts) - 1 + expected_initial_exchange)
                self.assertEqual(timing["charged_seconds"], BUDGET)
                self.assertGreaterEqual(timing["idle_padding_seconds"], 0)
                self.assertAlmostEqual(timing["active_seconds"] + timing["idle_padding_seconds"], BUDGET)
                commands = [(row["salt_mM"], row["command_mV"]) for row in arm["terminal_sequence"]]
                self.assertEqual(arm["terminal_count"], len(commands))
                self.assertEqual(arm["total_observation_count"], len(commands) + len(reference_kinds))
                counts = Counter(commands)
                for (salt, command), count in counts.items():
                    self.assertEqual(count, counts[salt, -command])
                for index in range(len(salts)):
                    incremented = list(repeats)
                    incremented[index] += 1
                    additional = terminal_sequence(salts, supports, incremented, arm["sequence_style"])
                    self.assertGreater(active_cost(additional, reference_kinds), BUDGET)

    def test_paid_reference_cost_and_chronology_are_explicit(self):
        saw_interposed_references = False
        saw_initially_nonprefilled_arm = False
        for arm in self.arms.values():
            timing = arm["timing"]
            commands = arm["terminal_sequence"]
            mids = timing["terminal_dwell_midpoint_s"]
            refs = arm["calibration_observations"]
            if timing["initial_exchange"]:
                saw_initially_nonprefilled_arm = True
                self.assertFalse(refs)
                self.assertGreater(mids[0], TIMING.salt_exchange_s + TIMING.salt_calibration_s)
            self.assertTrue(all(left < right for left, right in zip(mids, mids[1:])))
            self.assertEqual([ref["midpoint_s"] for ref in refs], timing["reference_midpoint_s"])
            self.assertAlmostEqual(timing["terminal_cost"]["total_seconds"] + sum(ref["duration_s"] for ref in refs),
                                   timing["active_seconds"])
            for ref in refs:
                after = ref["after_terminal_index"]
                self.assertEqual(commands[after]["salt_mM"], PREFILLED_SALT)
                self.assertGreater(ref["midpoint_s"], mids[after])
                units, duration = {RECTIFICATION: ("fA", 6.0), ELECTRODE: ("mV", 3.0)}[ref["kind"]]
                self.assertEqual((ref["units"], ref["duration_s"]), (units, duration))
                if after < len(commands) - 1:
                    saw_interposed_references = True
                    self.assertNotEqual(commands[after + 1]["salt_mM"], PREFILLED_SALT)
                    self.assertLess(ref["midpoint_s"], mids[after + 1])
        self.assertTrue(saw_interposed_references)
        self.assertTrue(saw_initially_nonprefilled_arm)


if __name__ == "__main__":
    unittest.main()
