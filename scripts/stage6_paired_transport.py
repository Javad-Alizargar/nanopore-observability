"""Compare model transfer with the same noise draws and the original cutoffs."""

import csv
import itertools
import json
from pathlib import Path

from run_stage6_validation import ROOT, align, digest, verify_frozen_inference
from run_stage4_design import make_assay, write_json
from run_stage5_inference import build_sets, decisions, innovations, profile_loss, truth_center, validation_row

import numpy as np


def json_input(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arrays(path):
    with np.load(path, allow_pickle=False) as content:
        return dict(content)


def check_pair(model, fine_center, reduced_center, errors, frozen, amplitudes, level, endpoints):
    thresholds = np.array(frozen["cutoffs"])
    summaries, coverage = {}, {}
    for label, center in (("fine_cpc", fine_center), ("reduced", reduced_center)):
        masks, flag = build_sets(profile_loss(model, center + errors), thresholds, frozen["chi_square_cutoff"],
                                 frozen["misfit_cutoff"], model.zero, endpoints)
        mask = masks["calibrated"]
        result = validation_row(mask, flag, amplitudes, model.zero, level)
        covered, _ = decisions(mask, flag, amplitudes, model.zero)
        coverage[label] = covered[:, level]
        summaries.update({f"{label}_{key}": result[key] for key in (
            "covered", "coverage_rate", "coverage_lower95", "false_nonzero", "wrong_sign",
            "sign_declared", "cardinality_mean", "model_inadequate",
        )})
    left, right = coverage["fine_cpc"], coverage["reduced"]
    return {
        **summaries, "paired_fine_only": int((left & ~right).sum()),
        "paired_reduced_only": int((right & ~left).sum()),
        "paired_both_covered": int((left & right).sum()),
        "paired_neither_covered": int((~left & ~right).sum()),
        "center_separation_whitened": float(np.linalg.norm(fine_center - reduced_center)),
    }


def main():
    output = ROOT / "results/step06"
    files = [
        ROOT / "protocol/step06_independent_validation.json", ROOT / "protocol/step05_inference.json",
        ROOT / "protocol/step04_design.json", ROOT / "results/step04/candidate_schedules.json",
        ROOT / "results/step05/inference_summary.json", ROOT / "results/step03/profile_bank.npz",
        ROOT / "results/step05/forward_truth.npz", output / "reduced_transport.npz", ROOT / "results/step04/mechanisms.npz",
        output / "validation_cells.csv", output / "validation_summary.json",
    ]
    step6, step5, step4, schedules, step5_summary = [json_input(p) for p in files[:5]]
    bank, fine, reduced, mechanisms = [arrays(p) for p in files[5:9]]
    align(fine, reduced, bank)
    frozen = verify_frozen_inference(step5_summary)
    validation = json_input(files[-1])
    if digest(files[-2]) != validation["cells_sha256"]:
        raise ValueError("The primary validation rows changed.")
    mechanism = mechanisms["mean_fA_per_scale"][list(mechanisms["name"]).index(step4["nominal_rectification_name"])]
    subscripts = (("arm", str), ("noise_fA", float), ("rho", float), ("truth", str), ("fraction", float),
                  ("offset_mV", float), ("rectification_scale_fA", float))
    with files[-2].open(encoding="utf-8", newline="") as handle:
        expected = {tuple(convert(row[field]) for field, convert in subscripts): int(row["covered"])
                    for row in csv.DictReader(handle) if row["method"] == "calibrated"}
    n = step6["validation_draws_per_cell"]
    endpoints = np.flatnonzero(np.isclose(abs(bank["fraction"]), .6)).tolist()
    results = []
    for (j, arm), (i, scenario) in itertools.product(enumerate(step5["arms"]), enumerate(step5["noise_scenarios"])):
        noise, rho = scenario["noise_fA"], scenario["rho"]
        model = make_assay(bank, mechanism, schedules["arms"][arm], step4, noise, rho)
        critical = frozen[arm, noise, rho]
        for r, a, (o, offset), (s, scale) in itertools.product(
            range(len(fine["truth_name"])), range(len(bank["fraction"])), enumerate(step6["electrode_offsets_mV"]),
            enumerate(step6["rectification_scale_fA"]),
        ):
            left, right = (truth_center(model, mechanism, truth, r, a, offset, scale, 1, 0)
                           for truth in (fine, reduced))
            errors = innovations(step6["seed"], "validation", (j, i, r, a, o, s), n, len(left))
            paired = check_pair(model, left, right, errors, critical, bank["amplitude_uC_m2"], a, endpoints)
            common = {
                "arm": arm, **scenario, "truth": str(reduced["truth_name"][r]), "fraction": float(bank["fraction"][a]),
                "offset_mV": offset, "rectification_scale_fA": scale,
            }
            if paired["reduced_covered"] != expected[tuple(common[field] for field, _ in subscripts)]:
                raise AssertionError("Reduced side must reproduce the original held-out results exactly.")
            if sum(value for key, value in paired.items() if key.startswith("paired_")) != n:
                raise AssertionError("The paired coverage counts must partition each cell.")
            results.append({**common, "fine_cpc_truth": str(fine["truth_name"][r]), "n": n,
                            "amplitude_uC_m2": float(bank["amplitude_uC_m2"][a]), **paired})
    destination = output / "paired_transport_cells.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    record = {
        "scope": "Secondary paired model comparison of the calibrated set at ideal reference transfer. Both models share exactly the Step 6 projected standard Gaussian innovations per cell. Current means are computed at the exact shifted electrode command. The reduced side reproduces the primary calibrated per-cell coverage counts; the fine comparison here has the same draws as reduced.",
        "input_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in [*files, Path(__file__).resolve()]},
        "cells_sha256": digest(destination), "cell_count": len(results), "draw_pairs": n * len(results),
        "maximum_coverage_rate_difference": max(abs(r["fine_cpc_coverage_rate"] - r["reduced_coverage_rate"])
                                                for r in results),
        "maximum_paired_nonmatching_coverage_count": max(r["paired_fine_only"] + r["paired_reduced_only"]
                                                        for r in results),
        "maximum_whitened_mean_difference": max(r["center_separation_whitened"] for r in results),
    }
    write_json(output / "paired_transport_summary.json", record)
    print(f"{len(results):,} paired cells and {n * len(results):,} pairs, with exact reduced outcome replay.")


if __name__ == "__main__":
    main()
