"""Select cost-matched voltage/salt schedules and test charge discrimination."""

import argparse
from collections import Counter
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
from scipy.stats import norm

from run_stage3_benchmark import (
    ROOT, bounds, cutoff_order, even_coordinates, innovation, residual_operator, smallest_passing,
)


REFERENCE_KIND = "rectification_control"
ELECTRODE_KIND = "electrode_voltage_offset"


def bounded_profile_drop(inner_product, direction_norm_squared, limit):
    """Residual-sum-of-squares improvement from fitting one bounded coefficient."""
    if direction_norm_squared == 0:
        return np.zeros_like(inner_product)
    estimate = np.clip(inner_product / direction_norm_squared, -limit, limit)
    return estimate * (2 * inner_product - direction_norm_squared * estimate)


@dataclass
class Assay:
    projection: np.ndarray
    templates: np.ndarray
    nominal_shift: np.ndarray
    null_by_geometry: np.ndarray
    null_slopes: np.ndarray
    mapped_noise: np.ndarray
    salt_index: np.ndarray
    bias_index: np.ndarray
    reference_kinds: tuple
    rectification: np.ndarray
    raw_readout: np.ndarray
    zero: int
    limit: float

    @property
    def null(self):
        return self.templates[:, self.zero]

    def score(self, data):
        templates = self.templates.reshape(self.templates.shape[0] * self.templates.shape[1], data.shape[1])
        norms = np.square(templates).sum(axis=1)
        deviations = norms - 2 * data @ templates.T
        residual_inner = (data @ self.nominal_shift)[:, None] - (templates @ self.nominal_shift)[None, :]
        deviations -= bounded_profile_drop(residual_inner, self.nominal_shift @ self.nominal_shift, self.limit)
        profiles = deviations.reshape(len(data), *self.templates.shape[:2]).min(axis=1)
        return profiles[:, self.zero] - profiles.min(axis=1)

    def distance(self, alternatives, shift=True):
        residual = alternatives[:, None, :] - self.null[None, :, :]
        distance = np.square(residual).sum(axis=-1)
        if shift:
            distance -= bounded_profile_drop(
                residual @ self.nominal_shift, self.nominal_shift @ self.nominal_shift, 2 * self.limit
            )
        return np.sqrt(np.maximum(distance, 0))

    def extract_raw(self, curves, electrode=False, interference=False):
        terminal = curves[..., self.salt_index, self.bias_index]
        references = np.zeros((*terminal.shape[:-1], len(self.reference_kinds)))
        if electrode:
            references[..., [kind == ELECTRODE_KIND for kind in self.reference_kinds]] = 1
        if interference:
            references[..., [kind == REFERENCE_KIND for kind in self.reference_kinds]] = 1
        return np.concatenate((terminal, references), axis=-1)

    def projected_truth(self, bank, mechanism, geometry, fraction, offset, scale):
        terminal = self.extract_raw(bank["truth_mean_fA"][geometry, fraction])
        derivative = self.extract_raw(bank["truth_voltage_offset_fA_per_mV"][geometry, fraction], electrode=True)
        rectification = self.extract_raw(mechanism, interference=True)
        return (terminal + offset * derivative + scale * rectification + self.raw_readout) @ self.projection.T

    def alias_means(self, bank, index):
        geometry = list(bank["truth_name"]).index("matched_nominal")
        null_raw = self.extract_raw(bank["truth_mean_fA"][geometry, self.zero])
        alternative_raw = self.extract_raw(bank["truth_mean_fA"][geometry, index])
        # Each even coordinate is shared exactly by the two stories. A blind
        # independent reference has zero loading under both stories.
        shared = alternative_raw @ self.projection.T
        null = null_raw @ self.projection.T
        observed_counterfeit = shared - null
        return shared, null + observed_counterfeit


def make_assay(bank, mechanism, arm, protocol, noise, rho, control_sd=None):
    sequence = arm["terminal_sequence"]
    references = tuple(ref["kind"] for ref in arm["calibration_observations"])
    salt_index = np.array([list(bank["salt_mM"]).index(x["salt_mM"]) for x in sequence])
    bias_index = np.array([list(bank["voltage_mV"]).index(x["command_mV"]) for x in sequence])
    length = len(sequence)
    zero = list(bank["fraction"]).index(0.0)
    nominal = (list(bank["radius_nm"]).index(5.0), list(bank["access_multiplier"]).index(1.0))
    fit = protocol["fit"]
    exact_bound_mV = fit["electrode_bound_mV"]
    precision = {ELECTRODE_KIND: fit["electrode_reference_sd_mV"],
                 REFERENCE_KIND: fit["rectification_control_sd_fA"] if control_sd is None else control_sd}
    covariance = np.zeros((length + len(references), length + len(references)))
    blocks = np.r_[0, np.cumsum(salt_index[1:] != salt_index[:-1])]
    lags = np.abs(np.arange(length)[:, None] - np.arange(length))
    covariance[:length, :length] = noise**2 * rho**lags * np.equal.outer(blocks, blocks)
    for index, ref in enumerate(references, start=length):
        covariance[index, index] = precision[ref] ** 2
    offset = np.zeros((len(covariance), len(set(salt_index))))
    for col, salt in enumerate(sorted(set(salt_index))):
        offset[:length, col] = salt_index == salt
    rect = np.r_[mechanism[salt_index, bias_index], [kind == REFERENCE_KIND for kind in references]].astype(float)
    even, design = even_coordinates(sequence, len(references))
    projection, _ = residual_operator(even, design, covariance, np.column_stack((offset, rect)), 1e-10)
    if rho:
        mapped_noise = projection @ np.linalg.cholesky(covariance)
    else:
        mapped_noise = projection * np.sqrt(np.diag(covariance))
    np.testing.assert_allclose(mapped_noise @ mapped_noise.T, np.eye(len(projection)), atol=1e-8)
    padded = np.zeros((*bank["mean_fA"].shape[:3], len(covariance)))
    padded[..., :length] = bank["mean_fA"][..., salt_index, bias_index]
    shape = (int(np.prod(padded.shape[:2])), padded.shape[2], len(projection))
    templates = (padded @ projection.T).reshape(shape)
    null_raw = padded[:, :, zero].reshape(shape[0], len(covariance))
    derivative = np.zeros_like(null_raw)
    derivative[:, :length] = bank["voltage_offset_fA_per_mV"][:, :, zero, salt_index, bias_index].reshape(shape[0], length)
    derivative[:, length:] = [kind == ELECTRODE_KIND for kind in references]
    nominal_index = np.ravel_multi_index(nominal, bank["mean_fA"].shape[:2])
    nominal_shift = derivative[nominal_index] @ projection.T
    return Assay(projection, templates, nominal_shift, null_raw @ projection.T,
                 derivative @ projection.T, mapped_noise, salt_index, bias_index, references,
                 rect @ projection.T, protocol["readout_truth_fA"] * offset.sum(axis=1), zero, exact_bound_mV)


def geometry_distance(assay, bank):
    middle = np.isclose(abs(bank["fraction"]), .30)
    alternate = assay.templates[:, middle].reshape(assay.templates.shape[0] * int(middle.sum()), len(assay.projection))
    return float(assay.distance(alternate).min())


def select_schedules(bank, mechanism, schedules, protocol):
    rankings = []
    for name, arm in schedules["arms"].items():
        assay = make_assay(bank, mechanism, arm, protocol, 5, 0)
        refs = [entry["kind"] for entry in arm["calibration_observations"]]
        criterion = geometry_distance(assay, bank)
        rankings.append({"arm": name, "min_distance": criterion,
                         "terminal_count": len(arm["terminal_sequence"]),
                         "salt_count": len(set(assay.salt_index)),
                         "paid_rectification_control": REFERENCE_KIND in refs,
                         "paid_electrode_control": ELECTRODE_KIND in refs,
                         "active_seconds": arm["timing"]["active_seconds"],
                         "charged_seconds": arm["timing"]["charged_seconds"]})
    rankings.sort(key=lambda row: (-row["min_distance"], row["active_seconds"], row["arm"]))
    chosen = {category: next(row["arm"] for row in rankings if row["paid_rectification_control"] == with_ref)
              for category, with_ref in [("terminal_only", False), ("paid_rectification_control", True)]}
    selected = list(dict.fromkeys([*schedules["baseline_names"], *chosen.values()]))
    return {"ranking": rankings, "winners": chosen, "selected": selected}


def truth_cases(bank, mechanisms, protocol):
    nominal = list(mechanisms["name"]).index(protocol["nominal_rectification_name"])
    truth_geo = list(bank["truth_name"])
    cases = [
        ("matched_family_nominal", truth_geo.index("matched_nominal"), nominal),
        ("matched_family_off_grid", truth_geo.index("off_grid_geometry_access"), nominal),
        ("matched_family_slope_discrepancy", truth_geo.index("symmetric_pore_discrepancy"), nominal),
    ]
    cases.extend((str(name), truth_geo.index("matched_nominal"), index)
                 for index, name in enumerate(mechanisms["name"]) if index != nominal)
    return cases


def sample(assay, center, protocol, role, scenario, index, count, width):
    raw = innovation(protocol, role, scenario, index, count, width)
    return center + raw[:, :assay.mapped_noise.shape[1]] @ assay.mapped_noise.T


def validate(bank, mechanisms, schedules, protocol, selection):
    models = mechanisms["mean_fA_per_scale"]
    nominal = models[list(mechanisms["name"]).index(protocol["nominal_rectification_name"])]
    settings = list(enumerate(protocol["noise_scenarios"]))
    chosen = selection["selected"]
    arms = {name: schedules["arms"][name] for name in chosen}
    width = max(len(a["terminal_sequence"]) + len(a["calibration_observations"]) for a in arms.values())
    geometry_count = int(np.prod(bank["mean_fA"].shape[:2]))
    deltas = protocol["electrode_calibration_grid_mV"]
    n_calibrate = protocol["calibration_draws_per_cell"]
    calibration_settings = list(itertools.product(range(geometry_count), enumerate(deltas)))
    order = cutoff_order(n_calibrate, protocol["target_size"], len(calibration_settings))
    cases = truth_cases(bank, mechanisms, protocol)
    cells, rows, alias_rows, calibration, precision = [], [], [], [], []
    counts = Counter()
    for arm, (scenario_index, condition) in itertools.product(arms, settings):
        noise, rho = condition["noise_fA"], condition["rho"]
        assay = make_assay(bank, nominal, arms[arm], protocol, noise, rho)
        if np.linalg.norm(assay.rectification) > 1e-7:
            raise AssertionError("The nominal rectification nuisance is not eliminated.")
        order_statistics = []
        for geometry, (delta_index, delta) in calibration_settings:
            center = assay.null_by_geometry[geometry] + delta * assay.null_slopes[geometry]
            draws = sample(assay, center, protocol, "calibrate", scenario_index, (geometry, delta_index), n_calibrate, width)
            scores = assay.score(draws)
            order_statistics.append(float(np.partition(scores, order - 1)[order - 1]))
        cutoff = max(order_statistics)
        counts["cutoff"] += n_calibrate * len(calibration_settings)
        dimensions = len(assay.projection)
        calibration.append({"arm": arm, **condition, "cutoff": cutoff, "cell_order": order,
                            "cell_order_statistics": order_statistics, "residual_dimension": dimensions})
        for case_index, (truth_name, geometry, mechanism_index) in enumerate(cases):
            block = []
            for (offset_index, offset), (scale_index, scale), (fraction_index, fraction) in itertools.product(
                enumerate(protocol["electrode_holdout_grid_mV"]),
                enumerate(protocol["rectification_holdout_scales_fA"]),
                enumerate(bank["fraction"]),
            ):
                origin = fraction_index == assay.zero
                center = assay.projected_truth(bank, models[mechanism_index], geometry, fraction_index, offset, scale)
                n = protocol["null_validation_draws_per_cell" if origin else "alternative_draws_per_cell"]
                role = "null" if origin else "alternative"
                draws = sample(assay, center, protocol, role, scenario_index,
                               (case_index, offset_index, scale_index, fraction_index), n, width)
                rejected = int((assay.score(draws) > cutoff).sum())
                lo, hi = bounds(rejected, n)
                block.append({"arm": arm, **condition, "truth": truth_name, "offset_mV": offset,
                              "rectification_scale_fA": scale, "fraction": float(fraction),
                              "amplitude_uC_m2": float(bank["amplitude_uC_m2"][fraction_index]), "n": n,
                              "rejected": rejected, "rate": rejected / n, "lower95": lo, "upper95": hi})
                counts[role] += n
            nulls = [cell for cell in block if cell["fraction"] == 0]
            alts = [cell for cell in block if cell["fraction"] != 0]
            max_upper = max(x["upper95"] for x in nulls)
            size_pass = max_upper <= protocol["target_size"]
            rows.append({"arm": arm, **condition, "truth": truth_name, "size_pass": size_pass,
                         "max_null_upper95": max_upper, "max_null_rate": max(x["rate"] for x in nulls),
                         "max_contrast_min_power_lower95": min(x["lower95"] for x in alts if abs(x["fraction"]) == .6),
                         "min_passing_amplitude_uC_m2": smallest_passing(alts, protocol["target_power"]) if size_pass else None,
                         "residual_dimension": dimensions, "cutoff": cutoff})
            cells.extend(block)
        for fraction_index in np.flatnonzero(np.isclose(abs(bank["fraction"]), .6)):
            alternate, counterfeit = assay.alias_means(bank, fraction_index)
            n = protocol["null_validation_draws_per_cell"]
            center_error = float(np.linalg.norm(alternate - counterfeit))
            if center_error > 1e-9:
                raise AssertionError("Exact alias construction changed the observation means.")
            draw = sample(assay, alternate, protocol, "null", scenario_index, (65535, int(fraction_index)), n, width)
            # The two generating stories have the same law. Reuse the exact
            # stored draws rather than let representation roundoff affect a tie.
            score = assay.score(draw)
            rejected = int(np.count_nonzero(score > cutoff))
            alias_rows.append({"arm": arm, **condition, "fraction": float(bank["fraction"][fraction_index]),
                               "n_common_draws": n, "rejected_under_each_story": rejected,
                               "rejection_rate_each_story": rejected / n, "projected_mean_difference_norm": center_error,
                               "attribution": "unresolved_by_construction"})
            counts["alias_common_draws"] += n
        print(f"{arm} noise={noise:g} rho={rho:g}", flush=True)
    for arm in chosen:
        if REFERENCE_KIND not in [r["kind"] for r in arms[arm]["calibration_observations"]]:
            continue
        for sd in protocol["control_precision_diagnostic_fA"]:
            assay = make_assay(bank, nominal, arms[arm], protocol, 5, 0, control_sd=sd)
            d = geometry_distance(assay, bank)
            precision.append({"arm": arm, "control_sd_fA": sd, "min_distance": d,
                              "oracle_simple_pair_power": float(norm.cdf(norm.ppf(protocol["target_size"]) + d))})
    return cells, {"rows": rows, "cutoff": calibration, "alias_rows": alias_rows,
                   "control_precision": precision, "score_counts": dict(counts),
                   "selection": {"winners": selection["winners"], "selected": chosen,
                                 "candidate_count": len(selection["ranking"])}}


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    result = ROOT / "results/step04"
    files = [ROOT / "protocol/step04_design.json", result / "candidate_schedules.json",
             ROOT / "results/step03/profile_bank.npz", result / "mechanisms.npz"]
    protocol, schedules = [json.loads(path.read_text(encoding="utf-8")) for path in files[:2]]
    digests = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in [*files, Path(__file__).resolve()]}
    with np.load(files[2], allow_pickle=False) as bank, np.load(files[3], allow_pickle=False) as mechanisms:
        bank, mechanisms = dict(bank), dict(mechanisms)
    selection_path = result / "selected_schedules.json"
    if args.select_only:
        nominal = mechanisms["mean_fA_per_scale"][list(mechanisms["name"]).index(protocol["nominal_rectification_name"])]
        selection = select_schedules(bank, nominal, schedules, protocol)
        write_json(selection_path, {"input_sha256": digests, **selection})
        print(selection["winners"], flush=True)
        return
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["input_sha256"] != digests:
        raise ValueError("Selection inputs changed. Produce the selection again before the held-out run.")
    cells, summary = validate(bank, mechanisms, schedules, protocol, selection)
    with (result / "design_cells.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    digests[selection_path.relative_to(ROOT).as_posix()] = hashlib.sha256(selection_path.read_bytes()).hexdigest()
    write_json(result / "design_summary.json", {"input_sha256": digests, **summary})
    print(summary["score_counts"], flush=True)


if __name__ == "__main__":
    main()
