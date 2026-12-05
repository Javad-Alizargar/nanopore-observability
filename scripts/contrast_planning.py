"""Translate verified simulated contrasts into conditional Gaussian planning diagnostics."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


PAIRS = {
    "first_axial_odd": ("odd_plus", "odd_minus", "odd_mirror"),
    "second_axial_even": ("even_plus", "even_minus", "even_twin"),
}
PROTOCOLS = {
    "positive_only": (25.0, 50.0, 50.0),
    "mixed_polarity": (25.0, 50.0, -50.0),
}
CORRELATIONS = {"independent": 0.0, "within_salt_AR1": 0.30}
CALIBRATION_NOISE_RATIO = 1.0
ALPHA = 0.05
TARGET_POWER = 0.80
TRIAGE_FACTOR = 10.0


def two_sided_power(distance, alpha=ALPHA):
    """Power of a two-sided standardized normal test at a fixed mean shift."""
    critical = norm.isf(alpha / 2)
    distance = abs(distance)
    return float(norm.sf(critical - distance) + norm.cdf(-critical - distance))


def distance_for_power(alpha=ALPHA, target_power=TARGET_POWER):
    if not 0 < alpha < target_power < 1:
        raise ValueError("Require 0 < alpha < target power < 1.")
    return float(brentq(lambda d: two_sided_power(d, alpha) - target_power, 0, 40))


def conditional_norm(signal, covariance, nuisance=None, calibration_noise_ratio=None):
    """Return the noise-whitened distance after projecting fitted nuisance terms.

    covariance is the relative observation covariance. An optional independent
    calibration of each nuisance coefficient adds identity observation rows,
    with noise SD expressed relative to the per-reading noise SD.
    """
    signal = np.asarray(signal, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if signal.ndim != 1 or covariance.shape != (signal.size, signal.size):
        raise ValueError("Signal and covariance dimensions disagree.")
    if not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-14):
        raise ValueError("Covariance must be symmetric.")
    chol = np.linalg.cholesky(covariance)
    whitened_signal = np.linalg.solve(chol, signal)
    if nuisance is None:
        if calibration_noise_ratio is not None:
            raise ValueError("Calibration requires a nuisance design matrix.")
        return float(np.linalg.norm(whitened_signal))
    nuisance = np.asarray(nuisance, dtype=float)
    if nuisance.ndim != 2 or nuisance.shape[0] != signal.size:
        raise ValueError("Nuisance design must have one row per reading.")
    whitened_nuisance = np.linalg.solve(chol, nuisance)
    if calibration_noise_ratio is not None:
        if not np.isfinite(calibration_noise_ratio) or calibration_noise_ratio <= 0:
            raise ValueError("Independent calibration noise SD must be positive.")
        count = nuisance.shape[1]
        whitened_nuisance = np.vstack(
            [whitened_nuisance, np.eye(count) / calibration_noise_ratio]
        )
        whitened_signal = np.concatenate([whitened_signal, np.zeros(count)])
    coefficients = np.linalg.lstsq(whitened_nuisance, whitened_signal, rcond=None)[0]
    residual = whitened_signal - whitened_nuisance @ coefficients
    distance = float(np.linalg.norm(residual))
    rounding = np.finfo(float).eps * max(whitened_nuisance.shape)
    return 0.0 if distance <= rounding * np.linalg.norm(whitened_signal) else distance


def within_salt_covariance(salt_per_reading, correlation):
    """Unit-variance AR(1) correlations within disjoint salt blocks."""
    if not 0 <= correlation < 1:
        raise ValueError("The planning correlation must be in [0, 1).")
    salt = np.asarray(salt_per_reading)
    indices = np.arange(salt.size)
    lag = np.abs(indices[:, None] - indices)
    same_salt = salt[:, None] == salt
    return np.where(same_salt, correlation**lag, 0.0)


def contrast_records(forward_cases, verification):
    """Extract signed finite contrasts and their observed resolution diagnostics."""
    grid = tuple(verification["design"]["main_grids"][-1])
    currents = {}
    for row in forward_cases:
        if row["study"] != "main" or (int(row["nr"]), int(row["nz"])) != grid:
            continue
        salt, bias, profile = float(row["salt_mM"]), float(row["voltage_mV"]), row["profile"]
        key = (salt, bias, profile)
        if key in currents:
            raise ValueError(f"Duplicate forward case: {key}")
        currents[key] = float(row["current_A"])

    mesh_checks = verification["mesh_checks"]
    tolerance_checks = verification["tolerance_checks"]
    records = []
    for name, (positive, negative, pair_key) in PAIRS.items():
        for salt in sorted(verification["design"]["salt_mM"]):
            for bias in sorted(verification["design"]["voltages_mV"]):
                if bias == 0:
                    continue
                # Subtract in amperes before conversion to retain finite-contrast precision.
                delta = (currents[salt, bias, positive] - currents[salt, bias, negative]) * 1e15
                mesh = [
                    row for row in mesh_checks
                    if (row["salt_mM"], row["voltage_mV"], row["pair"]) == (salt, bias, pair_key)
                ]
                tolerance = [
                    row for row in tolerance_checks
                    if (row["salt_mM"], row["voltage_mV"], row["pair"]) == (salt, bias, pair_key)
                ]
                reflection = [
                    row["absolute_current_reflection_residual_fA"] for row in verification["reflection"]
                    if row["salt_mM"] == salt and row["bias_mV"] == abs(bias)
                    and row["profile"] in (positive, negative)
                ]
                if not mesh or not reflection:
                    raise ValueError(f"Missing mesh or reflection diagnostics: {(pair_key, salt, bias)}")
                mesh_shift = max(row["absolute_contrast_shift_fA"] for row in mesh)
                tolerance_shift = max((row["absolute_contrast_shift_fA"] for row in tolerance), default=None)
                reflection_shift = max(reflection)
                diagnostic = max(mesh_shift, tolerance_shift or 0, reflection_shift)
                compared = [
                    row[key] for row in mesh + tolerance
                    for key in ("old_current_contrast_fA", "new_current_contrast_fA")
                ]
                stable_sign = all(value * delta > 0 for value in compared)
                resolved = stable_sign and abs(delta) >= TRIAGE_FACTOR * diagnostic
                records.append({
                    "contrast": name,
                    "salt_mM": salt,
                    "voltage_mV": bias,
                    "signed_difference_fA": delta,
                    "max_observed_mesh_shift_fA": mesh_shift,
                    "max_observed_tolerance_shift_fA": tolerance_shift,
                    "max_observed_reflection_residual_fA": reflection_shift,
                    "sign_agrees_across_checks": stable_sign,
                    "passes_observed_triage": bool(resolved),
                    "tolerance_check_available": bool(tolerance),
                })
    return grid, records


def evaluate_protocols(records, target_distance):
    by_case = {(row["contrast"], row["salt_mM"], row["voltage_mV"]): row for row in records}
    salts = sorted({row["salt_mM"] for row in records})
    common_biases = sorted(set().union(*PROTOCOLS.values()))
    rows = []
    exclusions = {}
    for contrast in PAIRS:
        admissible = [
            salt for salt in salts
            if all(by_case[contrast, salt, bias]["passes_observed_triage"] for bias in common_biases)
        ]
        exclusions[contrast] = [salt for salt in salts if salt not in admissible]
        if not admissible:
            continue
        for protocol, signed_biases in PROTOCOLS.items():
            cases = [by_case[contrast, salt, bias] for salt in admissible for bias in signed_biases]
            salt_per_reading = [row["salt_mM"] for row in cases]
            signal = [row["signed_difference_fA"] for row in cases]
            offsets = np.equal.outer(salt_per_reading, admissible).astype(float)
            scenarios = {}
            for label, correlation in CORRELATIONS.items():
                covariance = within_salt_covariance(salt_per_reading, correlation)
                distances = {
                    "fixed_offsets": conditional_norm(signal, covariance),
                    "unknown_per_salt_offsets": conditional_norm(signal, covariance, offsets),
                    "independently_calibrated_offsets": conditional_norm(
                        signal, covariance, offsets, CALIBRATION_NOISE_RATIO
                    ),
                }
                scenarios[label] = {
                    key: {"contrast_norm_fA": distance,
                          "ideal_per_reading_noise_sd_for_target_power_fA":
                              distance / target_distance if distance > 0 else None}
                    for key, distance in distances.items()
                }
            rows.append({
                "contrast": contrast,
                "protocol": protocol,
                "salt_mM": admissible,
                "voltage_mV_per_salt_in_order": signed_biases,
                "terminal_reading_count": len(cases),
                "number_of_readings_without_tolerance_rerun": sum(
                    not row["tolerance_check_available"] for row in cases
                ),
                "signed_differences_fA_in_protocol_order": signal,
                "noise_scenarios": scenarios,
            })
    return rows, exclusions


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report(csv_path, verification_path):
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    with csv_path.open(newline="", encoding="utf-8") as stream:
        grid, records = contrast_records(csv.DictReader(stream), verification)
    target_distance = distance_for_power()
    protocols, exclusions = evaluate_protocols(records, target_distance)

    rng = np.random.default_rng(20261204)
    draws = 100_000
    critical = norm.isf(ALPHA / 2)
    null_noise = rng.normal(size=draws)
    alternative_noise = rng.normal(size=draws)
    return {
        "status": "Step 1 analytic planning smoke test on simulated finite contrasts",
        "inputs": {
            "forward_csv": csv_path.name,
            "forward_csv_sha256": sha256(csv_path),
            "forward_report": verification_path.name,
            "forward_report_sha256": sha256(verification_path),
            "source": verification["source"],
            "main_grid": grid,
        },
        "definition": {
            "contrast": "Signed current for plus profile minus minus profile at equal nominal mean wall charge.",
            "comparison": "Two fixed, simulated profiles. Noise covariance is shared and known within each hypothetical scenario.",
            "ideal_noise_scale": "Per-reading noise SD that gives 5% two-sided type-I error and 80% power in this conditional Gaussian comparison, using the finite contrast norm divided by the target standardized distance. Null means no positive noise SD can reach that target under exact confounding.",
            "proposal_status": "These noise scales are instrument requirements under stated assumptions. The experiment has no calibrated detection threshold, noise model or matched-cost ranking yet.",
            "offset_model": "One unknown, constant additive current offset per salt block. The independent calibration scenario adds one separate measurement per salt, with the stated noise ratio and with no simulated charge signal.",
            "independent_calibration_noise_sd_to_reading_noise_sd": CALIBRATION_NOISE_RATIO,
            "within_salt_noise_correlations_by_lag_one": CORRELATIONS,
            "baseline_comparability": "The positive-only and mixed-polarity examples have equal terminal reading counts, salt sets and sets of absolute biases within each contrast. They are not cost-, covariance-, or geometry-calibrated device protocols. An independent calibration adds measurements outside these counts.",
            "numerical_triage": "Require common salt/voltage coverage, stable contrast sign and absolute signal at least 10 times the largest observed mesh, available solver-tolerance, or reflection residual diagnostic. Missing tolerance checks are flagged; observed shifts are not certified error bounds.",
            "excluded_salts_mM_by_contrast": exclusions,
            "alpha_two_sided": ALPHA,
            "target_power": TARGET_POWER,
            "required_standardized_distance": target_distance,
        },
        "contrasts": records,
        "protocol_examples": protocols,
        "analytic_gaussian_check": {
            "independent_truth_draws_per_group": draws,
            "seed": 20261204,
            "null_rejection_fraction": float(np.mean(np.abs(null_noise) > critical)),
            "alternative_rejection_fraction": float(
                np.mean(np.abs(alternative_noise + target_distance) > critical)
            ),
            "note": "Checks the ideal normal-test calculation with independent seeded draws. These are not new PNP solves or experimental measurements.",
        },
    }


def main():
    default_dir = Path(__file__).resolve().parents[1] / "results" / "step01"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=default_dir)
    args = parser.parse_args()
    folder = args.results_dir
    report = build_report(folder / "forward_preflight.csv", folder / "forward_preflight.json")
    out = folder / "contrast_planning.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
