"""Independently evaluate the finite-bank calibration and discrimination equations."""

from functools import lru_cache
from hashlib import sha256
import json
from math import comb, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.linalg import cho_factor, cho_solve


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
N_CALIBRATION = 4096
NORMAL = NormalDist()
Z_SIZE = NORMAL.inv_cdf(.05)
TARGET_DISTANCE = NORMAL.inv_cdf(.80) - Z_SIZE


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def array_file(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def compare(calculated, observed):
    np.testing.assert_allclose(calculated, observed, rtol=1e-9, atol=1e-10)


def calibration_orders(design, inference, union):
    # The binomial probability is exactly the integer sum divided by 20**n.
    denominator = 20 ** N_CALIBRATION
    inference_cells = inference["calibration_total_cells"]
    transfer_cells = union["calibration_total_cells"]
    cases = (
        (27, {r["cell_order"] for r in design["cutoff"]}),
        (inference_cells, {inference["calibration_order"]}),
        (transfer_cells, {union["calibration_order"]}),
    )
    assert (inference_cells, transfer_cells) == (3780, 1512)
    checked = []
    for cells, orders in cases:
        order, = orders
        numerator = sum(comb(N_CALIBRATION, j) * 19 ** j for j in range(order, N_CALIBRATION + 1))
        previous = numerator + comb(N_CALIBRATION, order - 1) * 19 ** (order - 1)
        assert numerator * 20 * cells <= denominator < previous * 20 * cells
        checked.append({"calibration_cells": cells, "minimal_order": order, "tail_probability": numerator / denominator})
    return checked


def parity_contrasts(bank):
    zero = list(bank["fraction"]).index(0)
    commands = bank["voltage_mV"]
    np.testing.assert_array_equal(commands, -commands[::-1])
    compare(bank["amplitude_uC_m2"], -35.71544658709793 * bank["fraction"])
    delta = bank["truth_mean_fA"] - bank["truth_mean_fA"][:, [zero]]
    reflected = delta[..., ::-1]
    return (delta + reflected) / 2, (delta - reflected) / 2


def alias_scope(bank, fixed_even):
    levels = np.flatnonzero(np.isclose(abs(bank["fraction"]), .60))
    zero = list(bank["fraction"]).index(0)
    signed = bank["truth_shifted_mean_fA"]
    delta = signed - signed[:, [zero]]
    shifted_even = (delta + delta[:, :, :, ::-1, :]) / 2
    gap = abs(shifted_even[:, levels] - fixed_even[:, levels, :, :, None])
    maximum = gap.max(axis=(0, 1, 2, 3))
    offsets = bank["electrode_offset_mV"].tolist()
    assert maximum[offsets.index(0)] < 1e-12
    assert all(value > 0 for offset, value in zip(offsets, maximum) if offset != 0)
    return [{"electrode_offset_mV": offset, "largest_even_gap_fA": float(value)} for offset, value in zip(offsets, maximum)]


def known_pair_checks(banks, parity, schedules, rows):
    @lru_cache(maxsize=None)
    def schedule_records(arm, noise, rho):
        sequence = schedules["arms"][arm]["terminal_sequence"]
        salt = np.array([r["salt_mM"] for r in sequence])
        volts = np.array([r["command_mV"] for r in sequence])
        block = np.r_[0, np.cumsum(salt[:-1] != salt[1:])]
        idx = np.arange(len(sequence))
        covariance = noise ** 2 * rho ** abs(idx[:, None] - idx) * (block[:, None] == block)
        directions = np.column_stack([volts * (salt == value) for value in np.unique(salt)])
        factor = cho_factor(covariance)
        weighted_directions = cho_solve(factor, directions)
        gram = directions.T @ weighted_directions
        return salt, volts, factor, weighted_directions, gram, directions

    assert len(rows) == 160
    max_distance_error = 0.0
    for row in rows:
        model, sd = row["model"], row["noise_fA"]
        bank = banks[model]
        salt, volts, factor, weighted_directions, gram, directions = schedule_records(row["arm"], sd, row["rho"])
        s = np.searchsorted(bank["salt_mM"], salt)
        v = np.searchsorted(bank["voltage_mV"], volts)
        a = list(bank["fraction"]).index(row["fraction"])
        signal = parity[model][1][row["geometry_index"], a, s, v]
        distance = sqrt(max(0.0, signal @ cho_solve(factor, signal)))
        fitted = directions @ np.linalg.solve(gram, weighted_directions.T @ signal)
        residual = signal - fitted
        adjusted = sqrt(max(0.0, residual @ cho_solve(factor, residual)))
        compare([distance, adjusted, NORMAL.cdf(Z_SIZE + distance), NORMAL.cdf(Z_SIZE + adjusted), distance * sd / TARGET_DISTANCE],
                [row[k] for k in ("raw_distance", "detrended_distance", "raw_power", "detrended_power", "terminal_sd_ceiling_fA")])
        compare([0, .05], [row["even_distance"], row["even_power"]])
        max_distance_error = max(max_distance_error, abs(distance - row["raw_distance"]))
    return {"comparisons": len(rows), "max_absolute_whitened_distance_difference": max_distance_error}


def species_checks(bank, even, rows, signed):
    zero = list(bank["fraction"]).index(0)
    salt = list(bank["salt_mM"]).index(100)
    voltage = list(bank["voltage_mV"]).index(50)
    cation = list(bank["species_name"]).index("cation")
    raw_distances = {(r["geometry_index"], r["fraction"]): r["raw_distance"] for r in signed
                     if r["arm"] == "candidate_0033" and r["model"] == "reduced" and r["noise_fA"] == 5 and r["rho"] == 0}
    compare(bank["truth_species_current_fA"].sum(axis=-1), bank["truth_mean_fA"])
    compare(bank["truth_shifted_species_current_fA"].sum(axis=-1), bank["truth_shifted_mean_fA"])
    assert len(rows) == 96
    for row in rows:
        geometry, fraction = row["geometry_index"], row["fraction"]
        amplitude = list(bank["fraction"]).index(fraction)
        currents = bank["truth_species_current_fA"]
        change = currents[geometry, amplitude, salt, voltage, cation] - currents[geometry, zero, salt, voltage, cation]
        total = even[geometry, amplitude, salt, voltage]
        ratio = max(0.0, min(1.0, change / total))
        eta = ratio if row["partition"] == "least_separation" else float(row["partition"].removeprefix("eta_"))
        gap = change - eta * total
        terminal = raw_distances[geometry, fraction]
        combined = sqrt(terminal ** 2 + (gap / row["reference_noise_fA"]) ** 2)
        ceiling = abs(gap) / sqrt(TARGET_DISTANCE ** 2 - terminal ** 2)
        compare([eta, ratio, gap, combined, NORMAL.cdf(Z_SIZE + combined), ceiling],
                [row[k] for k in ("eta", "optimal_eta", "signed_species_gap_fA", "combined_distance", "oracle_power", "reference_sd_ceiling_fA")])
    return {"comparisons": len(rows), "unshifted_and_shifted_species_current_sum_checks": True}


def main():
    bank_paths = {"fine_cpc": RESULTS / "step05/forward_truth.npz", "reduced": RESULTS / "step06/reduced_transport.npz"}
    paths = {"design": RESULTS / "step04/design_summary.json", "inference": RESULTS / "step05/inference_summary.json",
             "union": RESULTS / "step05/transfer_union_summary.json", "schedules": RESULTS / "step04/candidate_schedules.json",
             "validation": RESULTS / "step06/validation_summary.json"}
    data = {key: json_file(path) for key, path in paths.items()}
    banks = {key: array_file(path) for key, path in bank_paths.items()}
    parity = {key: parity_contrasts(bank) for key, bank in banks.items()}
    signed = data["validation"]["signed_oracle_rows"]
    summary = {"source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                                  for p in (*paths.values(), *bank_paths.values())},
               "calibration": calibration_orders(data["design"], data["inference"], data["union"]),
               "fixed_alias_with_shifted_baselines": {key: alias_scope(bank, parity[key][0]) for key, bank in banks.items()},
               "known_pair_gaussian": known_pair_checks(banks, parity, data["schedules"], signed),
               "species_proxy": species_checks(banks["reduced"], parity["reduced"][0], data["validation"]["species_rows"], signed)}
    (RESULTS / "step08/scientific_equation_audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Verified 3 exact calibration ranks, 160 Gaussian pairs and 96 cation-proxy scenarios.")
    print("Fixed alias gaps by electrode offset:", summary["fixed_alias_with_shifted_baselines"])


if __name__ == "__main__":
    main()
