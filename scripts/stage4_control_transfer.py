"""Stress the transfer of the paid rectification control with fixed Step 4 cutoffs."""

import csv
import hashlib
from itertools import product
import json
from pathlib import Path

from run_stage4_design import REFERENCE_KIND, ROOT, make_assay, sample
from run_stage3_benchmark import bounds, smallest_passing

import numpy as np


STUDY_PATH = Path("protocol/step04_control_transfer.json")
PRIMARY_PATH = Path("protocol/step04_design.json")
OUTPUT_DIR = Path("results/step04")
SUMMARY_PATH = OUTPUT_DIR / "design_summary.json"
SELECTION_PATH = OUTPUT_DIR / "selected_schedules.json"
SCHEDULE_PATH = OUTPUT_DIR / "candidate_schedules.json"
BANK_PATH = Path("results/step03/profile_bank.npz")
MECHANISMS_PATH = OUTPUT_DIR / "mechanisms.npz"


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def wall_reference_signal(bank, geometry_index, design):
    """Return the signed wall-mode current in the reference channel's units."""
    salt = list(bank["salt_mM"]).index(design["reference_salt_mM"])
    command = design["reference_command_mV"]
    voltage = [list(bank["voltage_mV"]).index(sign * command) for sign in (-1, 1)]
    zero = list(bank["fraction"]).index(0.0)
    curves = bank["truth_mean_fA"][geometry_index, :, salt, :][:, voltage]
    wall = (curves - curves[zero]).mean(axis=1)
    if wall[zero] != 0:
        raise AssertionError("A uniform wall must give exactly zero leakage signal.")
    return wall


def archived_cutoff(summary, arm, noise, rho):
    records = [row for row in summary["cutoff"] if row["arm"] == arm
               and row["noise_fA"] == noise and row["rho"] == rho]
    if len(records) != 1:
        raise ValueError(f"Expected one archived cutoff for {arm}.")
    return records[0]["cutoff"]


def score_arm(assay, arm, primary, study, bank, geometry, mechanism, wall, cutoff, width):
    primary_with_new_seed = {**primary, "seed": study["seed"]}
    controls = np.flatnonzero(np.asarray(assay.reference_kinds) == REFERENCE_KIND)
    if controls.size != 1:
        raise ValueError(f"Expected one paid rectification control in {arm}.")
    reference_column = len(assay.salt_index) + int(controls[0])
    projected_control = assay.projection[:, reference_column]

    offsets = primary["electrode_holdout_grid_mV"]
    scales = primary["rectification_holdout_scales_fA"]
    gains = study["true_control_gain"]
    leakages = study["true_signed_wall_leakage"]
    rows, sampled_draws, evaluated_draws = [], 0, 0
    cases = product(enumerate(offsets), enumerate(scales), enumerate(bank["fraction"]))
    for (offset_index, offset), (scale_index, scale), (fraction_index, fraction) in cases:
        null = fraction_index == assay.zero
        role = "null" if null else "alternative"
        count = primary["null_validation_draws_per_cell" if null else "alternative_draws_per_cell"]
        center = assay.projected_truth(bank, mechanism, geometry, fraction_index, offset, scale)
        draws = sample(assay, center, primary_with_new_seed, role, 0,
                       (offset_index, scale_index, fraction_index), count, width)
        sampled_draws += count
        for gain in gains:
            gain_error = (gain - 1) * scale
            if null:
                null_score = assay.score(draws + gain_error * projected_control)
                evaluated_draws += count
            for leakage in leakages:
                shift = gain_error + leakage * wall[fraction_index]
                if null:
                    score = null_score
                else:
                    score = assay.score(draws + shift * projected_control)
                    evaluated_draws += count
                rejected = int(np.count_nonzero(score > cutoff))
                lower, upper = bounds(rejected, count)
                rows.append({
                    "arm": arm,
                    "gain": gain,
                    "leakage": leakage,
                    "offset_mV": offset,
                    "rectification_scale_fA": scale,
                    "fraction": float(fraction),
                    "amplitude_uC_m2": float(bank["amplitude_uC_m2"][fraction_index]),
                    "wall_reference_signal_fA": float(wall[fraction_index]),
                    "reference_expected_fA": float(scale + shift),
                    "reference_transfer_error_fA": float(shift),
                    "n": count,
                    "rejected": rejected,
                    "rate": rejected / count,
                    "lower95": lower,
                    "upper95": upper,
                })
    return rows, sampled_draws, evaluated_draws


def summarize(rows, primary, study, arm, cutoff):
    settings = product(study["true_control_gain"], study["true_signed_wall_leakage"])
    for gain, leakage in settings:
        cell = [row for row in rows if row["gain"] == gain and row["leakage"] == leakage]
        worst_null = max((row for row in cell if row["fraction"] == 0), key=lambda row: row["upper95"])
        alternatives = [row for row in cell if row["fraction"] != 0]
        levels = sorted({abs(row["amplitude_uC_m2"]) for row in alternatives})
        weakest_by_amplitude = [
            min((row for row in alternatives if abs(row["amplitude_uC_m2"]) == level),
                key=lambda row: row["lower95"])
            for level in levels
        ]
        size_pass = worst_null["upper95"] <= primary["target_size"]
        yield {
            "arm": arm,
            "gain": gain,
            "leakage": leakage,
            "cutoff": cutoff,
            "size_pass": size_pass,
            "max_null_rate": worst_null["rate"],
            "max_null_upper95": worst_null["upper95"],
            "worst_null_cell": worst_null,
            "weakest_power_cell_by_amplitude": weakest_by_amplitude,
            "largest_amplitude_min_power_lower95": weakest_by_amplitude[-1]["lower95"],
            "min_passing_amplitude_uC_m2": (
                smallest_passing(alternatives, primary["target_power"]) if size_pass else None
            ),
        }


def main():
    study, primary, summary = map(read_json, (STUDY_PATH, PRIMARY_PATH, SUMMARY_PATH))
    selection, schedule = map(read_json, (SELECTION_PATH, SCHEDULE_PATH))
    for path, expected in summary["input_sha256"].items():
        if sha256(Path(path)) != expected:
            raise ValueError(f"Primary input changed since the cutoff was saved: {path}")

    design = study["design"]
    arms = [selection["winners"][design["winner_key"]], design["baseline_arm"]]
    if any(arm not in selection["selected"] for arm in arms):
        raise ValueError("Control-transfer arms must come from the frozen primary selection.")
    if study["seed"] == primary["seed"]:
        raise ValueError("The control-transfer seed must differ from the primary seed.")
    width = max(schedule["arms"][arm]["total_observation_count"] for arm in arms)
    noise = design["terminal_noise_fA"]
    rho = design["terminal_rho"]
    control_noise = design["control_noise_fA"]
    if control_noise != primary["fit"]["rectification_control_sd_fA"]:
        raise ValueError("The reference noise must match the archived primary cutoff.")

    cells, entries = [], []
    sampled_draws = evaluated_draws = 0
    with (np.load(ROOT / BANK_PATH, allow_pickle=False) as bank,
          np.load(ROOT / MECHANISMS_PATH, allow_pickle=False) as mechanisms):
        geometry = list(bank["truth_name"]).index(design["truth_geometry"])
        mechanism_name = primary["nominal_rectification_name"]
        mechanism_index = list(mechanisms["name"]).index(mechanism_name)
        mechanism = mechanisms["mean_fA_per_scale"][mechanism_index]
        wall = wall_reference_signal(bank, geometry, design)
        wall_scale = [
            {"fraction": float(fraction), "amplitude_uC_m2": float(amplitude), "wall_reference_signal_fA": float(value)}
            for fraction, amplitude, value in zip(bank["fraction"], bank["amplitude_uC_m2"], wall)
        ]
        for arm in arms:
            cutoff = archived_cutoff(summary, arm, noise, rho)
            assay = make_assay(bank, mechanism, schedule["arms"][arm], primary, noise, rho, control_sd=control_noise)
            rows, generated, evaluated = score_arm(
                assay, arm, primary, study, bank, geometry, mechanism, wall, cutoff, width
            )
            cells.extend(rows)
            entries.extend(summarize(rows, primary, study, arm, cutoff))
            sampled_draws += generated
            evaluated_draws += evaluated

    csv_path = OUTPUT_DIR / "control_transfer_cells.csv"
    with (ROOT / csv_path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)

    dependencies = [
        STUDY_PATH, PRIMARY_PATH, SUMMARY_PATH, SELECTION_PATH, SCHEDULE_PATH, BANK_PATH, MECHANISMS_PATH,
        Path("scripts/run_stage4_design.py"), Path("scripts/run_stage3_benchmark.py"),
        Path(__file__).resolve().relative_to(ROOT),
    ]
    output = {
        "version": study["version"],
        "status": study["status"],
        "limitations": study["limits"],
        "transfer_formula": study["control_truth"],
        "design": design,
        "nominal_mechanism": mechanism_name,
        "seed": study["seed"],
        "target_size": primary["target_size"],
        "target_power": primary["target_power"],
        "scored_rows": len(cells),
        "row_draw_total_including_paired_reuse": sum(row["n"] for row in cells),
        "draws_generated_once_per_arm_and_truth_cell": sampled_draws,
        "score_evaluations_after_reusing_null_scores_across_leakages": evaluated_draws,
        "input_sha256": {path.as_posix(): sha256(path) for path in dependencies},
        "cells_sha256": sha256(csv_path),
        "wall_reference_scale": wall_scale,
        "rows": entries,
    }
    path = ROOT / OUTPUT_DIR / "control_transfer_summary.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(cells)} cells, {evaluated_draws:,} scores with frozen Step 4 cutoffs.")


if __name__ == "__main__":
    main()
