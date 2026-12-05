import json
from pathlib import Path
import sys
import unittest


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from stage3_schedules import FULL_SWEEP, REFERENCE_TIMING, TERMINAL_SWEEP, build_schedules  # noqa: E402


class Stage3ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.result = build_schedules()

    def test_recorded_json_matches_the_prespecified_design(self):
        recorded = json.loads((PROJECT / "results/step03/schedules.json").read_text(encoding="utf-8"))
        self.assertEqual(recorded, self.result)

    def test_equal_budget_for_all_scenarios(self):
        for family_id, middle_budget in (("primary_100mM", 43.5), ("three_salt_sensitivity", 153.5)):
            family = self.result["families"][family_id]
            self.assertEqual(family["timing_scenarios"][REFERENCE_TIMING]["fixed_budget_seconds"], middle_budget)
            for scenario_name, scenario in family["timing_scenarios"].items():
                budget = scenario["fixed_budget_seconds"]
                self.assertEqual(scenario["arms"][TERMINAL_SWEEP]["idle_padding_seconds"], 0)
                for name, arm in scenario["arms"].items():
                    with self.subTest(family=family_id, scenario=scenario_name, arm=name):
                        design = family["arms"][name]
                        self.assertEqual(arm["charged_seconds"], budget)
                        self.assertGreaterEqual(arm["idle_padding_seconds"], 0)
                        self.assertAlmostEqual(arm["active_seconds"] + arm["idle_padding_seconds"], budget)
                        self.assertEqual(arm["terminal_cost"]["salt_exchange_count"], len(family["salt_mM"]) - 1)
                        self.assertEqual(arm["terminal_cost"]["reading_count"], design["terminal_count"])
                        self.assertEqual(len(arm["terminal_dwell_midpoint_s"]), design["terminal_count"])
                        self.assertEqual(len(arm["reference_midpoint_s"]), design["independent_calibration_count"])

    def test_primary_signed_commands_and_reading_counts(self):
        arms = self.result["families"]["primary_100mM"]["arms"]
        expected = {
            "single_magnitude_pair": ((-50, 50), 20),
            "single_magnitude_zero": ((-50, 0, 50), 20),
            "two_magnitudes_zero": ((-50, -25, 0, 25, 50), 20),
            TERMINAL_SWEEP: (FULL_SWEEP, 21),
            "full_signed_independent_calibration": (FULL_SWEEP, 17),
        }
        for name, (commands, count) in expected.items():
            arm = arms[name]
            self.assertEqual(arm["terminal_count"], count)
            self.assertEqual({reading["command_mV"] for reading in arm["terminal_sequence"]}, set(commands))
            self.assertEqual({reading["salt_mM"] for reading in arm["terminal_sequence"]}, {100.0})

    def test_reference_observations_charge_additional_time_once(self):
        family = self.result["families"]["primary_100mM"]
        name = "full_signed_independent_calibration"
        design = family["arms"][name]
        arm = family["timing_scenarios"][REFERENCE_TIMING]["arms"][name]
        self.assertEqual([(reading["kind"], reading["units"]) for reading in design["calibration_observations"]], [
            ("current_readout_offset", "fA"), ("electrode_voltage_offset", "mV")
        ])
        self.assertEqual(design["terminal_count"], 17)
        self.assertEqual(design["total_observation_count"], 19)
        self.assertEqual(arm["terminal_cost"]["calibration_count"], 1)
        self.assertEqual(arm["independent_reference_cost_s"], 6.0)
        self.assertEqual(arm["active_seconds"], 43.1)
        self.assertAlmostEqual(arm["terminal_cost"]["total_seconds"] + arm["independent_reference_cost_s"], 43.1)
        self.assertGreater(arm["reference_midpoint_s"][0], arm["terminal_dwell_midpoint_s"][-1])
        self.assertLess(arm["reference_midpoint_s"][-1], arm["active_seconds"])


if __name__ == "__main__":
    unittest.main()
