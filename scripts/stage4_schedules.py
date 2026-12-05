"""Generate a clock-matched acquisition library without using simulated response data."""

from argparse import ArgumentParser
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

from acquisition_cost import SCENARIOS, acquisition_time
from stage3_schedules import REFERENCE_TIMING, terminal_clock


ROOT = Path(__file__).resolve().parents[1]
PREFILLED_SALT = 100
BUDGET = 153.5
TOLERANCE = 1e-9
TIMING = next(timing for timing in SCENARIOS if timing.label == REFERENCE_TIMING)
RECTIFICATION = "rectification_control"
ELECTRODE = "electrode_voltage_offset"
REFERENCES = {RECTIFICATION: ("fA", 6.0), ELECTRODE: ("mV", 3.0)}
REFERENCE_CHOICES = ((), (RECTIFICATION,), (ELECTRODE,), (RECTIFICATION, ELECTRODE))
SALT_ORDERS = ((100,), (100, 10), (100, 1000), (10, 1000), (1000, 10), (100, 10, 1000), (100, 1000, 10))


def signed_support(magnitudes):
    ordered = tuple(sorted(magnitudes))
    return tuple(-value for value in reversed(ordered)) + (0,) + ordered


FULL = signed_support((10, 25, 50))
PAIR_ZERO = signed_support((50,))
PAIR = (-50, 50)
SUPPORTS = tuple(signed_support(magnitudes) for magnitudes in (
    (10,), (25,), (50,), (10, 25), (10, 50), (25, 50), (10, 25, 50),
))


def voltage_sequence(support, repeats, style):
    if style == "adjacent_replicates":
        return tuple(command for command in support for _ in range(repeats))
    if style == "alternating_cycles":
        positives = sorted((v for v in support if v > 0), reverse=True)
        signed = tuple(command for value in positives for command in (value, -value))
        cycle = ((0,) if 0 in support else ()) + signed
        return cycle * repeats
    if style != "ascending_cycles":
        raise ValueError(f"Unknown sequence style: {style}")
    return support * repeats


def terminal_sequence(salts, supports, repeats, style):
    return tuple((salt, command) for salt, support, count in zip(salts, supports, repeats)
                 for command in voltage_sequence(support, count, style))


def active_cost(commands, reference_kinds):
    cost = acquisition_time(commands, TIMING, first_exchange=commands[0][0] != PREFILLED_SALT)
    return cost["total_seconds"] + sum(REFERENCES[kind][1] for kind in reference_kinds)


def pack_repeats(salts, supports, style, reference_kinds, priority):
    """Spend remaining time on complete balanced repeats in a fixed priority order."""
    repeats = [1] * len(salts)
    if active_cost(terminal_sequence(salts, supports, repeats, style), reference_kinds) > BUDGET + TOLERANCE:
        return None
    while True:
        prior_total = sum(repeats)
        for index in priority:
            repeats[index] += 1
            commands = terminal_sequence(salts, supports, repeats, style)
            if active_cost(commands, reference_kinds) > BUDGET + TOLERANCE:
                repeats[index] -= 1
        if sum(repeats) == prior_total:
            return tuple(repeats)


def timing_record(commands, reference_kinds):
    first_exchange = commands[0][0] != PREFILLED_SALT
    if reference_kinds and PREFILLED_SALT not in {salt for salt, _ in commands}:
        raise ValueError("The paid measurements require a 100 mM block.")
    terminal_cost = acquisition_time(commands, TIMING, first_exchange=first_exchange)
    starts, terminal_end = terminal_clock(commands, TIMING)
    initial_delay = TIMING.salt_exchange_s if first_exchange else 0.0
    terminal_end += initial_delay
    if abs(terminal_end - terminal_cost["total_seconds"]) > TOLERANCE:
        raise RuntimeError("Step 2 acquisition ledger and recorded chronology disagree.")

    refs, reference_midpoints = [], []
    reference_duration = 0.0
    reference_after = len(commands) - 1
    if reference_kinds:
        reference_after = max(index for index, (salt, _) in enumerate(commands) if salt == PREFILLED_SALT)
        end_of_block = starts[reference_after] + initial_delay + TIMING.dwell_s
        for kind in reference_kinds:
            units, duration = REFERENCES[kind]
            start = end_of_block + reference_duration
            midpoint = round(start + duration / 2, 9)
            refs.append({"kind": kind, "salt_mM": PREFILLED_SALT, "units": units,
                         "duration_s": duration, "after_terminal_index": reference_after, "midpoint_s": midpoint})
            reference_midpoints.append(midpoint)
            reference_duration += duration

    terminal_midpoints = [round(start + initial_delay + TIMING.dwell_s / 2
                                + (reference_duration if index > reference_after else 0.0), 9)
                          for index, start in enumerate(starts)]
    active_seconds = round(terminal_end + reference_duration, 9)
    idle = round(BUDGET - active_seconds, 9)
    if idle < -TOLERANCE:
        raise ValueError("Schedule exceeds the shared 153.5 s cap.")
    return refs, {"terminal_cost": terminal_cost, "initial_exchange": first_exchange,
                  "terminal_dwell_midpoint_s": terminal_midpoints, "reference_midpoint_s": reference_midpoints,
                  "independent_reference_cost_s": reference_duration, "active_seconds": active_seconds,
                  "idle_padding_seconds": max(0, idle), "charged_seconds": BUDGET}


def arm_record(salts, supports, repeats, style, reference_kinds, priority):
    commands = terminal_sequence(salts, supports, repeats, style)
    refs, timing = timing_record(commands, reference_kinds)
    return {
        "salt_order_mM": list(salts),
        "voltage_support_mV_by_block": [list(support) for support in supports],
        "complete_repetitions_by_block": list(repeats),
        "sequence_style": style,
        "repeat_priority_block_indices": list(priority),
        "terminal_sequence": [{"salt_mM": salt, "command_mV": voltage} for salt, voltage in commands],
        "terminal_count": len(commands),
        "calibration_observations": refs,
        "independent_calibration_count": len(refs),
        "total_observation_count": len(commands) + len(refs),
        "timing": timing,
    }


def baseline_specs():
    one, three = SALT_ORDERS[0], SALT_ORDERS[-2]
    return (
        ("baseline_100mM_full_signed_repeats", one, (FULL,), "ascending_cycles", ()),
        ("baseline_100mM_pm50_zero_replicates", one, (PAIR_ZERO,), "adjacent_replicates", ()),
        ("baseline_100mM_pm50_pair", one, (PAIR,), "ascending_cycles", ()),
        ("baseline_100mM_full_signed_rectification_control", one, (FULL,), "ascending_cycles", (RECTIFICATION,)),
        ("baseline_100mM_full_signed_both_references", one, (FULL,), "ascending_cycles", (RECTIFICATION, ELECTRODE)),
        ("baseline_three_salt_full_signed", three, (FULL,) * 3, "ascending_cycles", ()),
        ("baseline_three_salt_alternating_signed", three, (FULL,) * 3, "alternating_cycles", ()),
    )


def candidate_specs(salts):
    size = len(salts)
    support_sets = [(support,) * size for support in SUPPORTS]
    styles = ("ascending_cycles", "alternating_cycles", "adjacent_replicates")
    priorities = [tuple(range(size))]
    references = ((),)
    if PREFILLED_SALT in salts:
        references = REFERENCE_CHOICES
        if size > 1:
            support_sets.extend(((FULL,) + (PAIR_ZERO,) * (size - 1),
                                 (PAIR_ZERO,) + (FULL,) * (size - 1)))
            priorities.extend(((0, 0, *range(1, size)), (*range(1, size), 0)))
    return product(support_sets, styles, references, priorities)


def identity(arm):
    commands = tuple((row["salt_mM"], row["command_mV"]) for row in arm["terminal_sequence"])
    references = tuple(row["kind"] for row in arm["calibration_observations"])
    return commands, references


def build_library():
    arms, seen = {}, set()
    for name, salts, supports, style, reference_kinds in baseline_specs():
        priority = tuple(range(len(salts)))
        repeats = pack_repeats(salts, supports, style, reference_kinds, priority)
        if repeats is None:
            raise RuntimeError(f"Prespecified baseline is over budget: {name}")
        arm = arm_record(salts, supports, repeats, style, reference_kinds, priority)
        arms[name] = arm
        seen.add(identity(arm))
    baseline_names = list(arms)
    next_index = 1
    for salts in SALT_ORDERS:
        for supports, style, reference_kinds, priority in candidate_specs(salts):
            repeats = pack_repeats(salts, supports, style, reference_kinds, priority)
            if repeats is None:
                continue
            arm = arm_record(salts, supports, repeats, style, reference_kinds, priority)
            key = identity(arm)
            if key not in seen:
                arms[f"candidate_{next_index:04d}"] = arm
                seen.add(key)
                next_index += 1
    return {
        "version": "step04-clock-matched-library-v1",
        "purpose": "Candidate generation used only clock cost, salt coverage, polarity balance and observation support. The library was not scored against a terminal signal or simulation outcome.",
        "timing_scenario": TIMING.label,
        "timing_parameters": asdict(TIMING),
        "fixed_budget_seconds": BUDGET,
        "prefilled_salt_mM": PREFILLED_SALT,
        "initial_command_mV": 0,
        "budget_rule": "The initial chamber contains 100 mM solution. A first terminal block at another salt pays the initial exchange. Every salt block pays setup calibration without adding an offset measurement. Repeat packing adds only complete, balanced command support blocks, and treats unused time as paid idle at the end. Adjacent replicate dwells are separate observations with no additional bias settling at an unchanged command. Their statistical independence is not assumed.",
        "reference_rule": "The paid references are hypothetical same-salt operations inserted directly after the final terminal reading in the 100 mM block. The rectification control is one independent fA-equivalent reading (6 s) and is not established laboratory apparatus. The electrode-voltage reference is one independent mV reading (3 s). Each time covers preparation, measurement and restoring the prior terminal command. There is no additional exchange or extra terminal observation. after_terminal_index is zero-based. Precision and control mismatch belong to the scoring scenarios.",
        "bounds": "The terminal command library is limited to the frozen magnitudes 10, 25 and 50 mV and 0. Scheduled salt options are 10, 100 and 1000 mM. There is no claim of unconstrained schedule optimality or empirical durations.",
        "arm_count": len(arms),
        "baseline_names": baseline_names,
        "arms": arms,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/step04/candidate_schedules.json")
    output = parser.parse_args().output
    library = build_library()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(library, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"{library['arm_count']} arms across the same {BUDGET:.1f} s budget")
    for name in library["baseline_names"]:
        arm = library["arms"][name]
        print(f"  {name}: {arm['terminal_count']} terminal, {arm['timing']['active_seconds']:.1f} s active")


if __name__ == "__main__":
    main()
