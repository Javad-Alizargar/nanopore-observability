"""Compare an ideal reference fit with a union over a finite transfer menu."""

import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from run_stage3_benchmark import cutoff_order
from run_stage4_design import REFERENCE_KIND, ROOT, make_assay, write_json
from run_stage5_inference import (
    cutoff_model,
    decisions,
    innovations,
    profile_loss,
    summarize,
    truth_center,
    validate_bank_axes,
    validation_row,
)

import numpy as np
from scipy.stats import binom


OUTPUT = Path("results/step05")
STUDY_PATH = Path("protocol/step05_transfer_union.json")
STAGE5_PATH = Path("protocol/step05_inference.json")
STAGE4_PATH = Path("protocol/step04_design.json")
PRIMARY_PATH = OUTPUT / "inference_summary.json"
FRESH_PATH = OUTPUT / "forward_truth.npz"
BANK_PATH = Path("results/step03/profile_bank.npz")
SCHEDULE_PATH = Path("results/step04/candidate_schedules.json")
SELECTION_PATH = Path("results/step04/selected_schedules.json")
MECHANISMS_PATH = Path("results/step04/mechanisms.npz")


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_bank(path):
    with np.load(ROOT / path, allow_pickle=False) as arrays:
        return dict(arrays)


def sha256(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def make_transfer_assay(bank, mechanism, arm, stage4, design, transfer):
    """Apply exactly the nominated control gain and leakage to the fitted model."""
    gain, leakage = transfer["gain"], transfer["leakage"]
    if gain <= 0:
        raise ValueError("Control gain must be positive in the finite transfer menu.")
    model = make_assay(
        bank, mechanism / gain, arm, stage4, design["terminal_noise_fA"], design["terminal_rho"],
        control_sd=design["control_noise_fA"],
    )
    refs = np.flatnonzero(np.asarray(model.reference_kinds) == REFERENCE_KIND)
    if len(refs) != 1:
        raise ValueError("The transfer menu applies to an arm with one rectification reference.")
    column = len(model.salt_index) + int(refs[0])
    reference_projection = model.projection[:, column]

    true_competitor_direction = model.extract_raw(mechanism, interference=True)
    true_competitor_direction[column] = gain
    np.testing.assert_allclose(true_competitor_direction @ model.projection.T, 0, atol=1e-10)

    salt = list(bank["salt_mM"]).index(design["reference_salt_mM"])
    voltage = list(bank["voltage_mV"])
    command = design["reference_command_mV"]
    pair = [voltage.index(-command), voltage.index(command)]
    terminal = bank["mean_fA"][..., salt, :][..., pair]
    wall = (terminal - terminal[:, :, model.zero, None, :]).mean(axis=-1)
    wall = wall.reshape(model.templates.shape[:2])
    model.templates = model.templates + leakage * wall[..., None] * reference_projection
    return model


def model_confidence_set(model, cutoff, observations):
    loss = profile_loss(model, observations)
    return loss - loss.min(axis=1, keepdims=True) <= cutoff


def validate_arm(bank, fresh, mechanism, arm, models, thresholds, stage5, study, arm_index):
    amplitudes = bank["amplitude_uC_m2"]
    fractions = bank["fraction"]
    zero = models[0].zero
    n = stage5["validation_draws_per_cell"]
    offsets = stage5["validation_offsets_mV"]
    scales = stage5["validation_rectification_scales_fA"]
    width = models[0].mapped_noise.shape[1]
    no_flag = np.zeros(n, dtype=bool)
    rows = []
    for truth in study["truth_cases"]:
        geometry = list(fresh["truth_name"]).index(truth["geometry"])
        gain, leakage = truth["gain"], truth["leakage"]
        settings = itertools.product(range(len(fractions)), enumerate(offsets), enumerate(scales))
        for level, (offset_index, offset), (scale_index, scale) in settings:
            raw = innovations(study["seed"], "validation", (arm_index, geometry, level, offset_index, scale_index), n, width)
            branch_sets = []
            for model, cutoff in zip(models, thresholds):
                mean = truth_center(model, mechanism, fresh, geometry, level, offset, scale, gain, leakage)
                observations = mean + raw @ model.mapped_noise.T
                branch_sets.append(model_confidence_set(model, cutoff, observations))
            ideal = branch_sets[0]
            union = np.logical_or.reduce(branch_sets)
            _, ideal_states = decisions(ideal, no_flag, amplitudes, zero)
            _, union_states = decisions(union, no_flag, amplitudes, zero)
            for direction in ("sign_plus", "sign_minus"):
                if np.any(union_states[direction] & ~ideal_states[direction]):
                    raise AssertionError("A larger set cannot add a directional declaration.")
            for method, mask in (("ideal_fixed", ideal), ("transfer_union", union)):
                rows.append({
                    "arm": arm,
                    "noise_fA": study["design"]["terminal_noise_fA"],
                    "rho": study["design"]["terminal_rho"],
                    "truth": truth["name"],
                    "method": method,
                    "true_gain": gain,
                    "true_leakage": leakage,
                    "fraction": float(fractions[level]),
                    "amplitude_uC_m2": float(amplitudes[level]),
                    "offset_mV": offset,
                    "rectification_scale_fA": scale,
                    **validation_row(mask, no_flag, amplitudes, zero, level),
                })
    return rows


def summarize_menu(cells, target):
    by_group = defaultdict(list)
    for row in cells:
        if row["fraction"]:
            by_group[row["arm"], row["truth"], row["method"]].append(row)
    output = summarize(cells, target)
    for row in output:
        alternatives = by_group[row["arm"], row["truth"], row["method"]]
        trials = sum(cell["n"] for cell in alternatives)
        row["mean_sign_declaration_rate_nonzero"] = sum(cell["sign_declared"] for cell in alternatives) / trials
        row["mean_correct_sign_rate_nonzero"] = sum(cell["correct_sign_declared"] for cell in alternatives) / trials
    return output


def main():
    study, stage5, stage4 = map(read_json, (STUDY_PATH, STAGE5_PATH, STAGE4_PATH))
    primary = read_json(PRIMARY_PATH)
    for path, expected in primary["input_sha256"].items():
        if sha256(Path(path)) != expected:
            raise ValueError(f"Primary Step 5 input changed: {path}")
    schedule, selection = map(read_json, (SCHEDULE_PATH, SELECTION_PATH))
    bank, fresh, mechanisms = map(read_bank, (BANK_PATH, FRESH_PATH, MECHANISMS_PATH))
    validate_bank_axes(bank, fresh)

    mechanism_name = stage4["nominal_rectification_name"]
    mechanism = mechanisms["mean_fA_per_scale"][list(mechanisms["name"]).index(mechanism_name)]
    design = study["design"]
    arms = [
        selection["winners"][design["paid_winner_key"]],
        design["baseline_arm"],
    ]
    if any(arm not in stage5["arms"] for arm in arms):
        raise ValueError("A transfer union arm was outside the frozen primary Step 5 benchmark.")
    if study["models"][0] != {"gain": 1.0, "leakage": 0.0}:
        raise ValueError("The first calibrated model must specify ideal control transfer.")
    if study["seed"] == stage5["seed"]:
        raise ValueError("Secondary and primary Step 5 experiments must use different seeds.")

    total_calibration_cells = (
        len(arms) * len(study["models"]) * int(np.prod(bank["mean_fA"].shape[:3]))
        * len(stage5["calibration_offsets_mV"])
    )
    size = 1 - stage5["target_coverage"]
    n_calibrate = stage5["calibration_draws_per_cell"]
    budget = stage5["tolerance_failure_budget"]
    order = cutoff_order(n_calibrate, size, total_calibration_cells, budget)
    calibration_protocol = {**stage5, "seed": study["seed"]}

    cells, cutoff_records = [], []
    counts = Counter()
    for arm_index, arm in enumerate(arms):
        models, thresholds = [], []
        for model_index, transfer in enumerate(study["models"]):
            model = make_transfer_assay(bank, mechanism, schedule["arms"][arm], stage4, design, transfer)
            cutoff, settings = cutoff_model(model, calibration_protocol, (arm_index, model_index), order)
            models.append(model)
            thresholds.append(cutoff)
            cutoff_records.append({
                "arm": arm,
                "model": transfer,
                "amplitude_uC_m2": bank["amplitude_uC_m2"].tolist(),
                "cutoffs": cutoff.tolist(),
                "calibration_order_statistics": settings,
                "residual_dimension": len(model.projection),
            })
            counts["calibration_draws"] += sum(len(item) for item in settings) * n_calibrate
        rows = validate_arm(bank, fresh, mechanism, arm, models, thresholds, stage5, study, arm_index)
        raw_draws = sum(row["n"] for row in rows if row["method"] == "ideal_fixed")
        counts["validation_raw_observations_per_truth_cell"] += raw_draws
        counts["validation_branch_score_evaluations"] += raw_draws * len(models)
        cells.extend(rows)

    csv_path = OUTPUT / "transfer_union_cells.csv"
    with (ROOT / csv_path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)

    inputs = [
        STUDY_PATH, STAGE5_PATH, STAGE4_PATH, PRIMARY_PATH, FRESH_PATH, BANK_PATH, SCHEDULE_PATH,
        SELECTION_PATH, MECHANISMS_PATH, Path("scripts/run_stage5_inference.py"),
        Path("scripts/run_stage4_design.py"), Path("scripts/run_stage3_benchmark.py"),
        Path(__file__).resolve().relative_to(ROOT),
    ]
    write_json(ROOT / OUTPUT / "transfer_union_summary.json", {
        "protocol_version": study["version"],
        "status": study["status"],
        "design": design,
        "decision_rule": study["decision_rule"],
        "limits": study["limits"],
        "seed": study["seed"],
        "models": study["models"],
        "truth_cases": study["truth_cases"],
        "calibration_total_cells": total_calibration_cells,
        "calibration_order": order,
        "calibration_tail_probability_per_cell": float(binom.sf(order - 1, n_calibrate, 1 - size)),
        "calibration_tail_budget_per_cell": budget / total_calibration_cells,
        "calibration_offsets_mV": stage5["calibration_offsets_mV"],
        "cutoffs": cutoff_records,
        "score_counts": dict(counts),
        "input_sha256": {path.as_posix(): sha256(path) for path in inputs},
        "cells_sha256": sha256(csv_path),
        "validation_rows": summarize_menu(cells, stage5["target_coverage"]),
    })
    print(f"{len(cells)} reporting cells over {len(arms)} arms and {len(study['models'])} transfer models.")
    print(dict(counts))


if __name__ == "__main__":
    main()
