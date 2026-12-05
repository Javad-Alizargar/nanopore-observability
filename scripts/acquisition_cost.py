"""Count terminal acquisition time from explicit schedule and timing scenarios."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Timing:
    label: str
    shared_setup_s: float
    salt_exchange_s: float
    salt_calibration_s: float
    changed_bias_settle_s: float
    dwell_s: float
    inter_read_overhead_s: float


SCENARIOS = (
    Timing("fast_turnaround_scenario", 0.0, 5.0, 2.0, 0.1, 0.25, 0.05),
    Timing("middle_timing_scenario", 0.0, 45.0, 10.0, 0.5, 1.0, 0.1),
    Timing("slow_exchange_scenario", 0.0, 180.0, 30.0, 2.0, 3.0, 0.3),
)


def acquisition_time(schedule, timing, *, first_exchange=False, initial_command_mV=0.0):
    if not schedule:
        raise ValueError("Acquisition schedule is empty.")
    if not all(math.isfinite(value) and value >= 0 for key, value in asdict(timing).items() if key != "label"):
        raise ValueError("All timing parameters must be finite and nonnegative.")
    if not math.isfinite(initial_command_mV):
        raise ValueError("Initial command must be finite.")
    prior_salt, prior_bias = None, initial_command_mV
    exchanges = salt_calibrations = changed_biases = 0
    for salt, bias in schedule:
        if not math.isfinite(salt) or salt <= 0 or not math.isfinite(bias):
            raise ValueError("A reading requires a positive salt concentration and finite command.")
        if salt != prior_salt:
            salt_calibrations += 1
            exchanges += int(prior_salt is not None or first_exchange)
        if bias != prior_bias:
            changed_biases += 1
        prior_salt, prior_bias = salt, bias
    breakdown = {
        "shared_setup": timing.shared_setup_s,
        "salt_exchanges": exchanges * timing.salt_exchange_s,
        "independent_salt_calibrations": salt_calibrations * timing.salt_calibration_s,
        "bias_settling": changed_biases * timing.changed_bias_settle_s,
        "collecting_current": len(schedule) * timing.dwell_s,
        "inter_read_overhead": (len(schedule)-1) * timing.inter_read_overhead_s,
    }
    return {"reading_count": len(schedule), "salt_exchange_count": exchanges, "calibration_count": salt_calibrations,
            "changed_bias_count": changed_biases, "phase_seconds": breakdown, "total_seconds": sum(breakdown.values())}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/step02/acquisition_cost.json"))
    output = parser.parse_args().output
    schedules = {
        "single_salt_21_reading_repeats": [(100.0, v) for _ in range(3) for v in (-50,-25,-10,0,10,25,50)],
        "three_salt_21_reading_sweep": [(s, v) for s in (10.0,100.0,1000.0) for v in (-50,-25,-10,0,10,25,50)],
        "three_salt_21_reading_alternating": [(s, v) for s in (10.0,100.0,1000.0) for v in (0,50,-50,25,-25,10,-10)],
    }
    assumed = [{"timing": asdict(s), "schedules": {n: acquisition_time(p, s) for n,p in schedules.items()}} for s in SCENARIOS]
    data = {
        "status": "Illustrative planning scenarios, not measured nanopore cycle times or optimized schedules.",
        "conventions": "Initial chamber is pre-filled and at 0 mV. Independent calibration is charged once per salt block and is separate from commanded 0-mV readings. A bias transition is charged when the command changes. Salt exchange and calibration are separate event durations. Sorting or alternating changes sequence but does not alter the event rule.",
        "trace_format_for_target_calibration": ["device_id", "sweep_id", "observation_id", "phase", "start_s", "stop_s", "electrolyte_and_pH", "commanded_mV", "sample_rate_Hz", "filter_Hz", "current_units", "geometry_source", "blank_or_open_pore", "calibration_independence"],
        "phases_to_timestamp": ["preparation and initial calibration", "exchange start and stop", "bias command and settled plateau start", "plateau end", "independent zero or electrode calibration", "overhead and failed/retried acquisition"],
        "bias_sequences_mV": schedules, "cases": assumed,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for row in assumed:
        print(row["timing"]["label"], {name: round(record["total_seconds"], 2) for name,record in row["schedules"].items()})


if __name__ == "__main__":
    main()
