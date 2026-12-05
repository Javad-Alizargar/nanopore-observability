"""Record fixed Step 3 acquisition schedules before detection simulation."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

from acquisition_cost import SCENARIOS, acquisition_time


FULL_SWEEP = (-50, -25, -10, 0, 10, 25, 50)
ALTERNATING_SWEEP = (0, 50, -50, 25, -25, 10, -10)
TERMINAL_SWEEP = "conventional_full_signed"
REFERENCE_TIMING = "middle_timing_scenario"
# These two extra reference operations are hypothetical. The separate salt-block
# calibration phase in acquisition_time supplies no independent offset readings.
REFERENCE_SECONDS_PER_READING = {
    "fast_turnaround_scenario": 0.75,
    REFERENCE_TIMING: 3.0,
    "slow_exchange_scenario": 10.0,
}


def group(salts, commands):
    return tuple((salt, bias) for salt in salts for bias in commands)


def plan(commands, charge_reference=False):
    return {"commands": commands, "charge_reference": charge_reference}


def schedule_designs():
    one = (100.0,)
    three = (10.0, 100.0, 1_000.0)
    return {
        "primary_100mM": {
            "salt_mM": one,
            "arms": {
                "single_magnitude_pair": plan(group(one, (-50, 50) * 10)),
                "single_magnitude_zero": plan(group(one, (-50, 0, 50) * 6 + (-50, 50))),
                "two_magnitudes_zero": plan(group(one, (-50, -25, 0, 25, 50) * 4)),
                TERMINAL_SWEEP: plan(group(one, FULL_SWEEP * 3)),
                "full_signed_independent_calibration": plan(
                    group(one, FULL_SWEEP * 2 + (-50, 0, 50)), charge_reference=True
                ),
            },
        },
        "three_salt_sensitivity": {
            "salt_mM": three,
            "arms": {
                "single_magnitude_pair": plan(group(three, (-50, 50) * 3)),
                "single_magnitude_zero": plan(group(three, (-50, 0, 50) * 2)),
                "two_magnitudes_zero": plan(group(three, (-50, -25, 0, 25, 50))),
                TERMINAL_SWEEP: plan(group(three, FULL_SWEEP)),
                "conventional_alternating_signed": plan(group(three, ALTERNATING_SWEEP)),
            },
        },
    }


def reference_plan(design):
    if not design["charge_reference"]:
        return []
    end_salt = design["commands"][-1][0]
    return [
        {"id": "REF_I", "kind": "current_readout_offset", "salt_mM": end_salt, "units": "fA"},
        {"id": "REF_V", "kind": "electrode_voltage_offset", "salt_mM": end_salt, "units": "mV"},
    ]


def terminal_clock(commands, timing):
    elapsed = timing.shared_setup_s
    current_salt, current_bias = None, 0.0
    starts = []
    for index, (salt, bias) in enumerate(commands):
        if index:
            elapsed += timing.inter_read_overhead_s
        if salt != current_salt:
            if index:
                elapsed += timing.salt_exchange_s
            elapsed += timing.salt_calibration_s
        if bias != current_bias:
            elapsed += timing.changed_bias_settle_s
        starts.append(elapsed)
        elapsed += timing.dwell_s
        current_salt, current_bias = salt, bias
    return starts, elapsed


def arm_timing(commands, refs, timing, budget):
    terminal = acquisition_time(commands, timing)
    starts, terminal_end = terminal_clock(commands, timing)
    if abs(terminal_end - terminal["total_seconds"]) > 1e-9:
        raise RuntimeError("Clock and Step 2 event ledger disagree.")
    per_reference = REFERENCE_SECONDS_PER_READING[timing.label]
    reference_centers = [terminal_end + (index + 0.5) * per_reference for index in range(len(refs))]
    reference_duration = len(refs) * per_reference
    active = terminal["total_seconds"] + reference_duration
    idle = budget - active
    if idle < -1e-9:
        raise ValueError("An arm exceeds the fixed conventional sweep budget.")
    return {
        "terminal_cost": terminal,
        "terminal_dwell_midpoint_s": [round(t + timing.dwell_s / 2, 9) for t in starts],
        "reference_midpoint_s": [round(t, 9) for t in reference_centers],
        "independent_reference_cost_s": round(reference_duration, 9),
        "active_seconds": round(active, 9),
        "idle_padding_seconds": round(max(idle, 0), 9),
        "charged_seconds": round(budget, 9),
    }


def build_schedules():
    families = {}
    for family_name, family in schedule_designs().items():
        arms, scenarios = {}, {}
        for name, design in family["arms"].items():
            terminal = design["commands"]
            refs = reference_plan(design)
            arms[name] = {
                "terminal_sequence": [
                    {"salt_mM": salt, "command_mV": bias} for salt, bias in terminal
                ],
                "terminal_count": len(terminal),
                "calibration_observations": refs,
                "independent_calibration_count": len(refs),
                "total_observation_count": len(terminal) + len(refs),
            }
        baseline = family["arms"][TERMINAL_SWEEP]["commands"]
        for timing in SCENARIOS:
            budget = acquisition_time(baseline, timing)["total_seconds"]
            scenarios[timing.label] = {
                "timing_parameters": asdict(timing),
                "fixed_budget_seconds": round(budget, 9),
                "reference_cost_per_reading_s": REFERENCE_SECONDS_PER_READING[timing.label],
                "arms": {
                    name: arm_timing(design["commands"], arms[name]["calibration_observations"], timing, budget)
                    for name, design in family["arms"].items()
                },
            }
        families[family_name] = {"salt_mM": list(family["salt_mM"]), "arms": arms, "timing_scenarios": scenarios}
    return {
        "version": "step03-fixed-schedules-v1",
        "purpose": "Prespecified benchmark comparators. No schedule was optimized or selected with simulated outcomes.",
        "reference_timing_scenario": REFERENCE_TIMING,
        "primary_family": "primary_100mM",
        "budget_rule": "Each family has its own conventional signed-sweep budget in each Step 2 scenario. Idle padding is charged once at the end without contributing observations. Compare within a family, never between one- and three-salt budgets.",
        "initial_rule": "The chamber starts prefilled at its first salt and at 0 mV, following the Step 2 scenario. If the instrument starts empty, charge the first salt fill explicitly in the later measured-budget comparison.",
        "calibration_rule": "Step 2 salt calibration remains charged as setup overhead and does not contribute an offset reading to any arm. The reference arm separately pays for two post-sweep observations in the same salt. These are a hypothetical blank/current-reference estimate of the additive current offset and an independent electrode-voltage reference estimate. They are distinct measurements in native units. Each reference duration covers preparation and reading time. A commanded 0 mV terminal current remains a pore measurement, not a reference measurement. Reference independence, calibration noise, and time invariance of offsets are assumptions to test or replace with measured inputs.",
        "limitations": "These are scenario clocks, not measured times. Padding produces no data and does not equalize active time, number of readings, or covariance. Terminal midpoint timestamps describe the simulated chronology only. The multi-salt family is a sensitivity comparison that adds salt exchanges and salt-block calibration overhead.",
        "families": families,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/step03/schedules.json"))
    output = parser.parse_args().output
    schedules = build_schedules()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(schedules, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for family_name, family in schedules["families"].items():
        middle = family["timing_scenarios"][REFERENCE_TIMING]
        print(f"{family_name}: {middle['fixed_budget_seconds']:.2f} s charged")
        for name, arm in middle["arms"].items():
            print(f"  {name}: {arm['active_seconds']:.2f} s active, {arm['idle_padding_seconds']:.2f} s idle")


if __name__ == "__main__":
    main()
