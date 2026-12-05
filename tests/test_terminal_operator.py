"""Analytic controls for the terminal circuit, nuisance rank and timing."""

from pathlib import Path
import sys
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np

from acquisition_cost import Timing, acquisition_time
from terminal_forward import PoreCurve, hall_series_resistance
from terminal_sensitivity import scaled_projection


class TerminalOperatorTests(TestCase):
    def test_ohmic_series_solution_and_two_offsets(self):
        voltages = np.linspace(-.070, .070, 9)
        conductance = 2e-9
        access = 1.0e8
        command = -0.033
        electrode_offset = 0.4e-3
        readout_offset = 21e-15
        curve = PoreCurve(voltages, conductance * voltages)
        result = curve.terminal(command, access, electrode_offset, readout_offset)
        pore_voltage = (command + electrode_offset)/(1 + conductance*access)
        self.assertAlmostEqual(result["pore_bias_V"], pore_voltage, delta=1e-15)
        self.assertAlmostEqual(result["ionic_current_A"], conductance*pore_voltage, delta=1e-24)
        self.assertAlmostEqual(result["observed_current_A"], conductance*pore_voltage + readout_offset, delta=1e-24)
        self.assertLess(abs(result["voltage_balance_residual_V"]), 1e-15)

    def test_no_extrapolation_or_negative_series_resistance(self):
        curve = PoreCurve([-1, 0, 1], [-1, 0, 1])
        with self.assertRaises(ValueError):
            curve.terminal(2.0, 0.0)
        with self.assertRaises(ValueError):
            curve.terminal(0.1, -1.0)
        self.assertEqual(curve.terminal(0.1, 0.0)["pore_bias_V"], 0.1)

    def test_two_sided_hall_access_formula(self):
        radius, kappa = 5e-9, 2.0
        self.assertEqual(hall_series_resistance(radius, kappa), 2/(4*radius*kappa))
        self.assertEqual(hall_series_resistance(radius, kappa, 0.0), 0.0)

    def test_parity_projection_and_offset_confounding(self):
        voltages = np.array([-2., -1., 0., 1., 2.])
        even = voltages**2
        checks = scaled_projection(even, np.column_stack([voltages, np.ones(5)]))
        self.assertLess(checks["fraction_information_retained_iid"], 1.0)
        self.assertGreater(checks["fraction_information_retained_iid"], 0.0)
        pair = scaled_projection([3, 3], np.array([[-1, 1], [1, 1]]))
        self.assertLess(pair["profiled_signature_norm"], 1e-12)

    def test_equal_read_count_is_not_equal_time(self):
        timing = Timing("unit-test", 0, 10, 3, 1, 2, 0.5)
        a = acquisition_time([(10, 25), (10, 25), (10, -25)], timing)
        b = acquisition_time([(10, 25), (100, 25), (100, -25)], timing)
        self.assertEqual(a["reading_count"], b["reading_count"])
        self.assertEqual(b["total_seconds"] - a["total_seconds"], 13.0)
