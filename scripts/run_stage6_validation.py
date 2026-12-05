"""Stress locked nanopore inference with an independent transport model."""

import csv
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys
import time

from run_stage4_design import ROOT, make_assay, write_json
from run_stage3_benchmark import even_coordinates
from run_stage5_inference import (
    build_sets, innovations, profile_loss, summarize, truth_center, validation_row,
)

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import norm


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_inference(summary, root=ROOT):
    for name, expected in summary["input_sha256"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Frozen Step 5 input has changed: {name}")
    degrees = {(c["arm"], c["noise_fA"], c["rho"]): c for c in summary["cutoffs"]}
    if len(degrees) != len(summary["cutoffs"]):
        raise ValueError("Frozen cutoff table has duplicate arm/noise conditions.")
    return degrees


def align(cpc, alternative, bank):
    for axis in ("fraction", "amplitude_uC_m2", "salt_mM", "voltage_mV"):
        np.testing.assert_allclose(cpc[axis], bank[axis], rtol=0, atol=1e-9)
        np.testing.assert_allclose(alternative[axis], cpc[axis], rtol=0, atol=1e-9)
    for axis in ("radius_nm", "access_multiplier", "electrode_offset_mV"):
        np.testing.assert_allclose(alternative[axis], cpc[axis], rtol=0, atol=1e-12)
    for key in ("truth_mean_fA", "truth_shifted_mean_fA", "truth_voltage_offset_fA_per_mV"):
        if alternative[key].shape != cpc[key].shape or not np.all(np.isfinite(alternative[key])):
            raise ValueError(f"Independent truth axis mismatch: {key}.")
    species = alternative["truth_species_current_fA"]
    np.testing.assert_allclose(species.sum(axis=-1), alternative["truth_mean_fA"], rtol=0, atol=1e-7)


def parity_contrast(currents, zero):
    delta = currents - currents[:, zero:zero + 1]
    return (delta + delta[..., ::-1]) / 2, (delta - delta[..., ::-1]) / 2


def compare_models(cpc, reduced, zero):
    fine_even, fine_odd = parity_contrast(cpc["truth_mean_fA"], zero)
    reduced_even, reduced_odd = parity_contrast(reduced["truth_mean_fA"], zero)
    results = []
    for index in np.ndindex(*fine_even.shape):
        geometry, ai, si, vi = index
        results.append({
            "geometry_index": geometry, "radius_nm": float(cpc["radius_nm"][geometry]),
            "access_multiplier": float(cpc["access_multiplier"][geometry]),
            "salt_mM": float(cpc["salt_mM"][si]), "command_mV": float(cpc["voltage_mV"][vi]),
            "fraction": float(cpc["fraction"][ai]), "amplitude_uC_m2": float(cpc["amplitude_uC_m2"][ai]),
            "cpc_current_fA": float(cpc["truth_mean_fA"][index]),
            "reduced_current_fA": float(reduced["truth_mean_fA"][index]),
            "cpc_even_contrast_fA": float(fine_even[index]), "reduced_even_contrast_fA": float(reduced_even[index]),
            "cpc_odd_contrast_fA": float(fine_odd[index]), "reduced_odd_contrast_fA": float(reduced_odd[index]),
        })
    return results


def evaluate_locked(bank, reduced, mechanism, schedules, step4, step5, step6, degrees):
    cells = []
    endpoints = np.flatnonzero(np.isclose(abs(bank["fraction"]), .6)).tolist()
    draws_per_cell = step6["validation_draws_per_cell"]
    for (arm_index, arm), (scenario, condition) in itertools.product(
        enumerate(step5["arms"]), enumerate(step5["noise_scenarios"])
    ):
        fitted = make_assay(bank, mechanism, schedules["arms"][arm], step4, condition["noise_fA"], condition["rho"])
        frozen = degrees[arm, condition["noise_fA"], condition["rho"]]
        np.testing.assert_allclose(bank["amplitude_uC_m2"], frozen["amplitude_uC_m2"], rtol=0, atol=1e-12)
        dim = fitted.projection.shape[0]
        if dim != frozen["residual_dimension"]:
            raise ValueError("The Step 5 projection rank has changed.")
        thresholds = np.array(frozen["cutoffs"])
        for (truth_index, name), amplitude_index, (oi, offset), (si, scale) in itertools.product(
            enumerate(reduced["truth_name"]), range(len(bank["fraction"])),
            enumerate(step6["electrode_offsets_mV"]), enumerate(step6["rectification_scale_fA"]),
        ):
            center = truth_center(fitted, mechanism, reduced, truth_index, amplitude_index, offset, scale, 1, 0)
            raw_seed = (arm_index, scenario, truth_index, amplitude_index, oi, si)
            data = center + innovations(step6["seed"], "validation", raw_seed, draws_per_cell, dim)
            masks, inadequate = build_sets(
                profile_loss(fitted, data), thresholds, frozen["chi_square_cutoff"],
                frozen["misfit_cutoff"], fitted.zero, endpoints,
            )
            for method, mask in masks.items():
                cells.append({
                    "arm": arm, **condition, "truth": str(name), "method": method,
                    "fraction": float(bank["fraction"][amplitude_index]),
                    "amplitude_uC_m2": float(bank["amplitude_uC_m2"][amplitude_index]),
                    "offset_mV": offset, "rectification_scale_fA": scale,
                    **validation_row(mask, inadequate, bank["amplitude_uC_m2"], fitted.zero, amplitude_index),
                })
        print(f"{arm} noise={condition['noise_fA']:g} rho={condition['rho']:g}", flush=True)
    return cells, summarize(cells, step6["coverage_target"])


def terminal_covariance(terminal, noise, rho):
    salt = np.array([x["salt_mM"] for x in terminal])
    contiguous = np.r_[0, np.cumsum(salt[1:] != salt[:-1])]
    observation_lag = np.abs(np.arange(len(salt))[:, None] - np.arange(len(salt)))
    return noise**2 * rho**observation_lag * np.equal.outer(contiguous, contiguous)


def distance_and_detrended(terminal, raw_difference, noise, rho):
    covariance = terminal_covariance(terminal, noise, rho)
    chol = np.linalg.cholesky(covariance)
    raw = solve_triangular(chol, raw_difference, lower=True)
    salts = np.array([row["salt_mM"] for row in terminal])
    voltages = np.array([row["command_mV"] for row in terminal])
    slopes = np.column_stack([voltages * (salts == salt) for salt in sorted(set(salts))])
    whitened_slopes = solve_triangular(chol, slopes, lower=True)
    direction = np.linalg.lstsq(whitened_slopes, raw, rcond=None)[0]
    remaining = raw - whitened_slopes @ direction
    operator, _ = even_coordinates(terminal, 0)
    even_chol = np.linalg.cholesky(operator @ covariance @ operator.T)
    even = solve_triangular(even_chol, operator @ raw_difference, lower=True)
    return tuple(float(np.linalg.norm(values)) for values in (raw, remaining, even))


def paired_power(distance, size):
    return float(norm.cdf(norm.ppf(size) + distance))


def simple_pairs(bank, name, arm_info, conditions, target):
    zero = list(bank["fraction"]).index(0)
    offsets = np.flatnonzero(np.isclose(abs(bank["fraction"]), .6))
    _, odd = parity_contrast(bank["truth_mean_fA"], zero)
    results = []
    for arm, terminal in arm_info.items():
        s = [list(bank["salt_mM"]).index(entry["salt_mM"]) for entry in terminal]
        v = [list(bank["voltage_mV"]).index(entry["command_mV"]) for entry in terminal]
        for geometry_index, ai, setting in itertools.product(range(len(bank["truth_name"])), offsets, conditions):
            signal = odd[geometry_index, ai, s, v]
            sd, rho = setting["noise_fA"], setting["rho"]
            raw, profiled, even = distance_and_detrended(terminal, signal, sd, rho)
            if even > 1e-8:
                raise AssertionError("Counterfeit differs in the retained even coordinates.")
            threshold = norm.ppf(target["target_power"]) - norm.ppf(target["target_size"])
            results.append({
                "model": name, "geometry_index": geometry_index, "arm": arm, **setting,
                "fraction": float(bank["fraction"][ai]), "amplitude_uC_m2": float(bank["amplitude_uC_m2"][ai]),
                "raw_difference_norm_fA": float(np.linalg.norm(signal)),
                "max_terminal_difference_fA": float(np.max(abs(signal))),
                "raw_distance": raw, "even_distance": even, "detrended_distance": profiled,
                "raw_power": paired_power(raw, target["target_size"]),
                "even_power": paired_power(even, target["target_size"]),
                "detrended_power": paired_power(profiled, target["target_size"]),
                "terminal_sd_ceiling_fA": raw * sd / threshold,
            })
    return results


def choose_partition(cation_change, total_even):
    """Least separation allowed when the counterfeit's carrier split is unknown."""
    if total_even == 0:
        return 0.0
    return float(np.clip(cation_change / total_even, 0.0, 1.0))


def species_check(reduced, schedules, signed, step6):
    specification = step6["species_observation"]
    target = step6["simple_pair"]
    arm = specification["arm"]
    record = schedules["arms"][arm]
    reference, = record["calibration_observations"]
    if (reference["kind"] != "rectification_control" or
        reference["duration_s"] != specification["rectification_reference_slot_s"]):
        raise ValueError("The hypothetical observation must replace the frozen paid slot.")
    if record["terminal_sequence"][-1] != {"salt_mM": specification["salt_mM"],
                                            "command_mV": specification["command_mV"]}:
        raise ValueError("The substituted readout must use the final held command.")
    raw_rows = [r for r in signed if r["model"] == "reduced" and r["arm"] == arm
                and r["noise_fA"] == specification["terminal_noise_fA"] and r["rho"] == 0]
    fractions = list(reduced["fraction"])
    zero = fractions.index(0)
    s = list(reduced["salt_mM"]).index(specification["salt_mM"])
    v = list(reduced["voltage_mV"]).index(specification["command_mV"])
    species = list(reduced["species_name"]).index("cation")
    even, _ = parity_contrast(reduced["truth_mean_fA"], zero)
    maximin_distance = norm.ppf(target["target_power"]) - norm.ppf(target["target_size"])
    result = []
    for row in raw_rows:
        geometry, ai = row["geometry_index"], fractions.index(row["fraction"])
        total_shift = even[geometry, ai, s, v]
        influx = reduced["truth_species_current_fA"]
        cation = influx[geometry, ai, s, v, species] - influx[geometry, zero, s, v, species]
        raw = row["raw_distance"]
        optimum = choose_partition(cation, total_shift)
        partitions = [("eta_" + str(value), value) for value in specification["counterfeit_partitions"]]
        partitions.append(("least_separation", optimum))
        for (label, eta), noise in itertools.product(partitions, specification["species_sd_fA"]):
            signed_gap = float(cation - eta * total_shift)
            distance = float(np.hypot(raw, signed_gap / noise))
            ceiling = (abs(signed_gap) / np.sqrt(maximin_distance**2 - raw**2)
                       if raw < maximin_distance else None)
            result.append({
                "arm": arm, "geometry_index": geometry, "fraction": row["fraction"],
                "amplitude_uC_m2": row["amplitude_uC_m2"], "partition": label, "eta": eta, "optimal_eta": optimum,
                "reference_noise_fA": noise, "species_gap_fA": abs(signed_gap), "signed_species_gap_fA": signed_gap,
                "wall_cation_change_fA": float(cation), "counterfeit_total_even_fA": float(total_shift),
                "raw_distance": raw, "combined_distance": distance,
                "oracle_power": paired_power(distance, target["target_size"]),
                "reference_sd_ceiling_fA": ceiling,
                "charged_seconds": record["timing"]["charged_seconds"],
                "readout_seconds": specification["rectification_reference_slot_s"],
            })
    return result


def timed(call):
    samples = []
    for _ in range(7):
        started = time.perf_counter_ns()
        call()
        samples.append((time.perf_counter_ns() - started) / 1e6)
    return float(np.median(samples)), float(min(samples)), float(max(samples))


def runtime(bank, mechanism, schedules, step4, step5, degrees):
    rows = []
    for index, arm in enumerate(step5["arms"]):
        arguments = (bank, mechanism, schedules["arms"][arm], step4, 5.0, 0.0)
        model = make_assay(*arguments)
        frozen = degrees[arm, 5.0, 0.0]
        thresholds = np.array(frozen["cutoffs"])
        n = 2048
        data = np.random.default_rng(8150 + index).normal(size=(n, model.projection.shape[0]))
        endpoints = np.flatnonzero(np.isclose(abs(bank["fraction"]), .6)).tolist()
        losses = profile_loss(model, data)
        set_args = (losses, thresholds, frozen["chi_square_cutoff"], frozen["misfit_cutoff"], model.zero, endpoints)
        build_sets(*set_args)
        samples = {
            "setup": timed(lambda: make_assay(*arguments)),
            "profile": timed(lambda: profile_loss(model, data)),
            "sets": timed(lambda: build_sets(*set_args)),
        }
        rows.append({
            "arm": arm, "n_draws": n, "retained_dimension": model.projection.shape[0],
            **{f"{method}_ms_{stat}": value for method, times in samples.items()
               for stat, value in zip(("median", "min", "max"), times)},
        })
    return rows


def main():
    out = ROOT / "results/step06"
    files = [
        ROOT / "protocol/step06_independent_validation.json", ROOT / "protocol/step05_inference.json",
        ROOT / "protocol/step04_design.json", ROOT / "results/step04/candidate_schedules.json",
        ROOT / "results/step05/inference_summary.json", ROOT / "results/step03/profile_bank.npz",
        ROOT / "results/step05/forward_truth.npz", out / "reduced_transport.npz",
        ROOT / "results/step04/mechanisms.npz",
    ]
    step6, step5, step4, schedules, frozen = [json.loads(path.read_text(encoding="utf-8")) for path in files[:5]]
    arrays = []
    for path in files[5:]:
        with np.load(path, allow_pickle=False) as content:
            arrays.append(dict(content))
    bank, cpc, reduced, mechanisms = arrays
    align(cpc, reduced, bank)
    degrees = verify_frozen_inference(frozen)
    mechanism = mechanisms["mean_fA_per_scale"][list(mechanisms["name"]).index(step4["nominal_rectification_name"])]
    arms = {arm: schedules["arms"][arm]["terminal_sequence"] for arm in step5["arms"]}
    scope = step6["simple_pair"]
    signed = [detail for model, name in ((cpc, "fine_cpc"), (reduced, "reduced"))
              for detail in simple_pairs(model, name, arms, step5["noise_scenarios"], scope)]
    species = species_check(reduced, schedules, signed, step6)
    cross_rows = compare_models(cpc, reduced, list(bank["fraction"]).index(0))
    cells, rows = evaluate_locked(bank, reduced, mechanism, schedules, step4, step5, step6, degrees)
    results_file = out / "validation_cells.csv"
    with results_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    summary = {
        "protocol_version": step6["version"], "cells_sha256": digest(results_file),
        "input_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in [
            *files, Path(__file__).resolve(), ROOT / "scripts/run_stage5_inference.py",
            ROOT / "scripts/run_stage4_design.py", ROOT / "scripts/run_stage3_benchmark.py",
        ]},
        "frozen_cutoffs_unchanged": True,
        "validation_draws_scored": sum(row["n"] for row in cells if row["method"] == "calibrated"),
        "validation_rows": rows,
        "fine_reference_rows": [row for row in frozen["validation_rows"] if row["truth"].startswith("fine_grid")],
        "cross_model_rows": cross_rows, "signed_oracle_rows": signed, "species_rows": species,
        "runtime_rows": runtime(bank, mechanism, schedules, step4, step5, degrees),
        "runtime_scope": {"python": platform.python_version(), "numpy": np.__version__,
                          "system": platform.system(), "architecture": platform.machine(), "implementation": sys.implementation.name},
    }
    write_json(out / "validation_summary.json", summary)
    print(f"{summary['validation_draws_scored']:,} locked held-out replicate evaluations", flush=True)


if __name__ == "__main__":
    main()
