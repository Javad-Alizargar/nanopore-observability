"""Evaluate the frozen one-salt parity-even benchmark on independent draws."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import beta, binom, chi2


ROOT = Path(__file__).resolve().parents[1]
ROLE = {"calibrate": 8, "null": 16, "alternative": 24}


def even_coordinates(sequence, reference_count):
    pairs = defaultdict(lambda: defaultdict(list))
    coordinates = []
    count = len(sequence) + reference_count
    for index, reading in enumerate(sequence):
        salt, bias = reading["salt_mM"], reading["command_mV"]
        if bias == 0:
            coordinates.append(((salt, 0), (index,), 1.0))
        else:
            pairs[salt, abs(bias)][np.sign(bias)].append(index)
    for key, readings in pairs.items():
        negative, positive = readings[-1], readings[1]
        if len(negative) != len(positive):
            raise ValueError(f"Unbalanced signed observations at {key}")
        coordinates.extend((key, pair, 0.5) for pair in zip(negative, positive))
    for index in range(reference_count):
        coordinates.append((("reference", index), (len(sequence) + index,), 1.0))
    keys = tuple(dict.fromkeys(key for key, _, _ in coordinates))
    operator = np.zeros((len(coordinates), count))
    design = np.zeros((len(coordinates), len(keys)))
    for row, (key, indices, weight) in enumerate(coordinates):
        operator[row, indices] = weight
        design[row, keys.index(key)] = 1
    return operator, design


def noise_covariance(sequence, references, noise, rho, protocol):
    blocks = [0]
    for previous, current in zip(sequence, sequence[1:]):
        blocks.append(blocks[-1] + (previous["salt_mM"] != current["salt_mM"]))
    separation = np.abs(np.arange(len(sequence))[:, None] - np.arange(len(sequence)))
    size = len(sequence) + len(references)
    covariance = np.zeros((size, size))
    covariance[:len(sequence), :len(sequence)] = noise**2 * rho**separation * np.equal.outer(blocks, blocks)
    paid = protocol["independent_calibration_scenario"]
    precision = {"current_readout_offset": paid["current_offset_sd_fA"],
                 "electrode_voltage_offset": paid["electrode_offset_sd_mV"]}
    for index, ref in enumerate(references, start=len(sequence)):
        covariance[index, index] = precision[ref["kind"]] ** 2
    return covariance


def residual_operator(even, design, covariance, nuisance, relative_cutoff):
    # Compress replicated even measurements to their GLS sufficient directions.
    # Orthogonal replicate residuals add the same squared norm to every fit.
    repetition_covariance = np.linalg.cholesky(even @ covariance @ even.T)
    white = solve_triangular(repetition_covariance, even, lower=True)
    weighted_design = solve_triangular(repetition_covariance, design, lower=True)
    signal_basis, _ = np.linalg.qr(weighted_design, mode="reduced")
    sufficient = signal_basis.T @ white
    columns = sufficient @ nuisance
    norms = np.linalg.norm(columns, axis=0)
    columns = columns[:, norms > 0] / norms[norms > 0]
    u, singular, _ = np.linalg.svd(columns, full_matrices=True)
    rank = int(np.count_nonzero(singular > relative_cutoff * singular[0])) if singular.size else 0
    return u[:, rank:].T @ sufficient, singular.tolist()


@dataclass
class Experiment:
    templates: np.ndarray
    null_bank: np.ndarray
    truth_bank: np.ndarray
    noise_map: np.ndarray
    nuisance_singular_values: list
    zero: int
    template_norms_squared: np.ndarray

    def score(self, mean, innovation):
        draws = mean + innovation[:, :self.noise_map.shape[1]] @ self.noise_map.T
        flattened = self.templates.reshape(self.templates.shape[0] * self.templates.shape[1], draws.shape[1])
        distances = self.template_norms_squared - 2 * (draws @ flattened.T)
        profiles = distances.reshape(len(draws), *self.templates.shape[:2]).min(axis=1)
        return profiles[:, self.zero] - profiles.min(axis=1), profiles


def make_experiment(bank, arm, protocol, noise, rho):
    sequence = arm["terminal_sequence"]
    references = arm["calibration_observations"]
    salts = [entry["salt_mM"] for entry in sequence + references]
    salt_indices = [list(bank["salt_mM"]).index(salt) for salt in salts[:len(sequence)]]
    voltage_indices = [list(bank["voltage_mV"]).index(entry["command_mV"]) for entry in sequence]
    zero = list(bank["fraction"]).index(0)
    nominal_radius = list(bank["radius_nm"]).index(5.0)
    nominal_access = list(bank["access_multiplier"]).index(1.0)
    signal = bank["mean_fA"][..., salt_indices, voltage_indices]
    slope = bank["voltage_offset_fA_per_mV"][..., salt_indices, voltage_indices]
    truth_signal = bank["truth_mean_fA"][..., salt_indices, voltage_indices]
    truth_slope = bank["truth_voltage_offset_fA_per_mV"][..., salt_indices, voltage_indices]
    shape = (*signal.shape[:-1], len(salts))
    truth_shape = (*truth_signal.shape[:-1], len(salts))
    means, slopes = np.zeros(shape), np.zeros(shape)
    truth_means, truth_slopes = np.zeros(truth_shape), np.zeros(truth_shape)
    offset = np.zeros((len(salts), len(set(salts))))
    for salt_number, salt in enumerate(dict.fromkeys(salts)):
        offset[:len(sequence), salt_number] = np.equal(salts[:len(sequence)], salt)
    means[..., :len(sequence)], slopes[..., :len(sequence)] = signal, slope
    truth_means[..., :len(sequence)], truth_slopes[..., :len(sequence)] = truth_signal, truth_slope
    for index, reference in enumerate(references, start=len(sequence)):
        if reference["kind"] == "electrode_voltage_offset":
            slopes[..., index] = 1
            truth_slopes[..., index] = 1
        else:
            offset[index, list(dict.fromkeys(salts)).index(reference["salt_mM"])] = 1
    nominal = slopes[nominal_radius, nominal_access, zero]
    electrode = np.column_stack([nominal * np.equal(salts, salt) for salt in dict.fromkeys(salts)])
    nuisance = np.column_stack((offset, electrode))
    covariance = noise_covariance(sequence, references, noise, rho, protocol)
    even, design = even_coordinates(sequence, len(references))
    projection, singular = residual_operator(even, design, covariance, nuisance, protocol["projection_relative_cutoff"])
    mapping = projection @ np.linalg.cholesky(covariance)
    np.testing.assert_allclose(mapping @ mapping.T, np.eye(len(projection)), atol=1e-8)
    common = protocol["readout_offset_stress_fA"] * offset.sum(axis=1)
    templates = (means @ projection.T).reshape(np.prod(means.shape[:2]), len(bank["fraction"]), len(projection))
    null_bank = np.stack([((means[:, :, zero] + delta * slopes[:, :, zero] + common) @ projection.T)
                          .reshape(templates.shape[0], len(projection)) for delta in protocol["voltage_offset_stress_mV"]])
    truth_bank = np.stack([(truth_means + delta * truth_slopes + common) @ projection.T
                           for delta in protocol["voltage_offset_stress_mV"]])
    norms = (templates**2).sum(axis=-1).ravel()
    return Experiment(templates, null_bank, truth_bank, mapping, singular, zero, norms)


def cutoff_order(n, alpha, cells, gamma=.05):
    indices = np.arange(1, n + 1)
    acceptable = binom.sf(indices - 1, n, 1 - alpha) <= gamma / cells
    if not np.any(acceptable):
        raise ValueError("Too few cutoff draws for the requested calibration tolerance")
    return int(indices[acceptable][0])


def bounds(successes, count):
    lower = float(beta.ppf(.05, successes, count - successes + 1)) if successes else 0.0
    upper = float(beta.ppf(.95, successes + 1, count - successes)) if successes < count else 1.0
    return lower, upper


def innovation(protocol, role, scenario, coordinates, count, width):
    seed = np.random.SeedSequence([protocol["seed"], ROLE[role], scenario, *coordinates])
    return np.random.default_rng(seed).standard_normal((count, width))


def smallest_passing(cells, target_power):
    levels = sorted({abs(cell["amplitude_uC_m2"]) for cell in cells})
    passes = {level: all(cell["lower95"] >= target_power for cell in cells
                         if abs(cell["amplitude_uC_m2"]) == level) for level in levels}
    return next((level for level in levels if all(passes[x] for x in levels if x >= level)), None)


def evaluate(bank, arms, protocol):
    scenarios = [(noise, 0.0) for noise in protocol["main_assumed_noise_fA"]]
    scenarios.extend((noise, protocol["stress_lag1_correlation"]) for noise in protocol["correlation_stress_noise_fA"])
    width = max(arm["total_observation_count"] for arm in arms.values())
    cutoff_count = protocol["calibration_draws_per_cell"]
    offsets = protocol["voltage_offset_stress_mV"]
    reference_drop = chi2.ppf(.95, df=1)
    alpha, power = protocol["target_size"], protocol["target_power"]
    fractions, amplitudes = bank["fraction"], bank["amplitude_uC_m2"]
    cells, summaries, calibrations = [], [], []
    for (arm_name, arm), (scenario, (noise, rho)) in itertools.product(arms.items(), enumerate(scenarios)):
        experiment = make_experiment(bank, arm, protocol, noise, rho)
        candidates = []
        settings = list(np.ndindex(experiment.null_bank.shape[:2]))
        k = cutoff_order(cutoff_count, alpha, len(settings))
        for index in settings:
            sampled = innovation(protocol, "calibrate", scenario, index, cutoff_count, width)
            scores, _ = experiment.score(experiment.null_bank[index], sampled)
            candidates.append(float(np.partition(scores, k - 1)[k - 1]))
        cutoff = max(candidates)
        calibration = {"arm": arm_name, "noise_fA": noise, "rho": rho,
                       "cell_order": k, "draws_per_cell": cutoff_count, "cell_count": len(settings),
                       "cell_order_statistics": candidates, "cutoff": cutoff,
                       "nuisance_singular_values": experiment.nuisance_singular_values,
                       "projected_template_range": np.ptp(experiment.templates, axis=(0, 1)).tolist()}
        calibrations.append(calibration)
        for truth_index, truth_name in enumerate(bank["truth_name"]):
            block = []
            for offset_index, fraction_index in np.ndindex(len(offsets), len(fractions)):
                null = fraction_index == experiment.zero
                count = protocol["null_validation_draws_per_cell" if null else "alternative_draws_per_cell"]
                sampled = innovation(protocol, "null" if null else "alternative", scenario,
                                     (truth_index, offset_index, fraction_index), count, width)
                scores, profiles = experiment.score(experiment.truth_bank[offset_index, truth_index, fraction_index], sampled)
                reject = scores > cutoff
                rejected = int(reject.sum())
                lower, upper = bounds(rejected, count)
                best_drop = profiles - profiles.min(axis=1, keepdims=True)
                if null:
                    correct_sign = 0
                else:
                    ties = best_drop <= 1e-10
                    same_sign = np.sign(fractions) == np.sign(fractions[fraction_index])
                    correct_sign = int(np.count_nonzero(reject & ~ties[:, ~same_sign].any(axis=1)))
                block.append({"arm": arm_name, "noise_fA": noise, "rho": rho, "truth": str(truth_name),
                              "offset_mV": offsets[offset_index], "fraction": float(fractions[fraction_index]),
                              "amplitude_uC_m2": float(amplitudes[fraction_index]), "n": count,
                              "rejected": rejected, "rate": rejected / count, "lower95": lower, "upper95": upper,
                              "sign_correct": correct_sign,
                              "reference_membership": int(np.count_nonzero(best_drop[:, fraction_index] <= reference_drop))})
            null_rows = [row for row in block if not row["fraction"]]
            alt_rows = [row for row in block if row["fraction"]]
            max_upper = max(row["upper95"] for row in null_rows)
            size_pass = max_upper <= alpha
            summaries.append({"arm": arm_name, "noise_fA": noise, "rho": rho, "truth": str(truth_name),
                              "size_pass": size_pass, "max_null_upper95": max_upper,
                              "max_null_rate": max(row["rate"] for row in null_rows),
                              "min_passing_amplitude_uC_m2": smallest_passing(alt_rows, power) if size_pass else None,
                              "cutoff": cutoff, "residual_dimension": experiment.noise_map.shape[0]})
            cells.extend(block)
    return cells, summaries, calibrations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--rank-sensitivity", action="store_true")
    args = parser.parse_args()
    args.root = args.root.resolve()
    output = args.root / "results/step03"
    inputs = [args.root / "protocol/step03_benchmark.json", output / "schedules.json", output / "profile_bank.npz"]
    protocol, schedules = [json.loads(path.read_text(encoding="utf-8")) for path in inputs[:2]]
    prefix = "benchmark"
    if args.rank_sensitivity:
        inputs.append(args.root / "protocol/step03_rank_sensitivity.json")
        protocol.update(json.loads(inputs[-1].read_text(encoding="utf-8"))["overrides"])
        prefix = "rank_sensitivity"
    arms = schedules["families"][schedules["primary_family"]]["arms"]
    with np.load(inputs[2], allow_pickle=False) as bank:
        cells, summaries, calibrations = evaluate(bank, arms, protocol)
        geometry = [[float(radius), float(access)] for radius, access in
                    itertools.product(bank["radius_nm"], bank["access_multiplier"])]
    with (output / f"{prefix}_cells.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    summary = {
        "protocol_version": protocol["version"],
        "projection_relative_cutoff": protocol["projection_relative_cutoff"],
        "input_sha256": {
            **{path.relative_to(args.root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
            "scripts/run_stage3_benchmark.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "fit_evaluations": {"cutoff_draws": sum(row["draws_per_cell"] * row["cell_count"] for row in calibrations),
                            "held_out_null_draws": sum(row["n"] for row in cells if not row["fraction"]),
                            "held_out_alternative_draws": sum(row["n"] for row in cells if row["fraction"])},
        "calibration_cell_axes": {"offset_mV": protocol["voltage_offset_stress_mV"], "radius_nm_access_multiplier": geometry},
        "calibration_cells": calibrations,
        "rows": summaries,
    }
    (output / f"{prefix}_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(summary["fit_evaluations"])


if __name__ == "__main__":
    main()
