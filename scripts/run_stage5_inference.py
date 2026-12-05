"""Calibrate and invert discrete profile tests on fresh finite-volume truth."""

import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from run_stage4_design import (
    REFERENCE_KIND, ROOT, bounded_profile_drop, make_assay, write_json,
)
from run_stage3_benchmark import bounds, cutoff_order

import numpy as np
from scipy.stats import chi2


ROLES = {"cutoff": 11, "validation": 31, "alias": 57}


def profile_loss(model, draws):
    """Absolute projected squared residual, profiled over geometry and bounded offset."""
    geometry_count, amplitude_count, dimension = model.templates.shape
    templates = model.templates.reshape(geometry_count * amplitude_count, dimension)
    differences = np.square(draws).sum(axis=1, keepdims=True) + np.square(templates).sum(axis=1)
    differences -= 2 * (draws @ templates.T)
    shift = model.nominal_shift
    inner = (draws @ shift)[:, None] - (templates @ shift)[None, :]
    differences -= bounded_profile_drop(inner, shift @ shift, model.limit)
    return np.maximum(differences, 0).reshape(len(draws), geometry_count, amplitude_count).min(axis=1)


def innovations(seed, role, index, n, dim):
    sequence = np.random.SeedSequence([seed, ROLES[role], *index])
    return np.random.default_rng(sequence).standard_normal((n, dim))


def build_sets(losses, cutoffs, reference_cutoff, absolute_cutoff, zero, endpoints):
    minimum = losses.min(axis=1, keepdims=True)
    drops = losses - minimum
    inadequacy = minimum[:, 0] > absolute_cutoff
    linked = [zero, *endpoints]
    alias_drops = drops.copy()
    alias_drops[:, zero] = drops[:, linked].min(axis=1)
    alias_cutoffs = cutoffs.copy()
    alias_cutoffs[linked] = cutoffs[linked].max()
    masks = {
        "calibrated": drops <= cutoffs,
        "chi_square": drops <= reference_cutoff,
        "alias_admitting": alias_drops <= alias_cutoffs,
    }
    return masks, inadequacy


def decisions(mask, inadequate, amplitudes, zero):
    mask = mask | inadequate[:, None]
    contains_zero = mask[:, zero]
    positive = mask[:, amplitudes > 0].any(axis=1)
    negative = mask[:, amplitudes < 0].any(axis=1)
    nonzero = positive | negative
    sign_plus = ~contains_zero & positive & ~negative
    sign_minus = ~contains_zero & negative & ~positive
    both_signs = ~contains_zero & positive & negative
    statuses = {
        "zero_only": contains_zero & ~nonzero & ~inadequate,
        "zero_or_nonzero": contains_zero & nonzero & ~inadequate,
        "both_signs_no_zero": both_signs,
        "sign_plus": sign_plus,
        "sign_minus": sign_minus,
        "model_inadequate": inadequate,
    }
    if not np.all(sum(flags.astype(int) for flags in statuses.values()) == 1):
        raise AssertionError("Confidence-set states must be an exhaustive partition.")
    return mask, statuses


def validation_row(mask, inadequate, amplitudes, zero, true_index):
    effective, states = decisions(mask, inadequate, amplitudes, zero)
    n = len(mask)
    cardinality = effective.sum(axis=1)
    covered = int(effective[:, true_index].sum())
    low, high = bounds(covered, n)
    declared = states["sign_plus"] | states["sign_minus"]
    is_null = true_index == zero
    wrong = states["sign_minus" if amplitudes[true_index] > 0 else "sign_plus"]
    wrong_count = int(wrong.sum()) if not is_null else 0
    false_nonzero = int((~effective[:, zero]).sum()) if is_null else 0
    return {
        "n": n, "raw_covered": int(mask[:, true_index].sum()),
        "covered": covered, "coverage_rate": covered / n, "coverage_lower95": low, "coverage_upper95": high,
        "false_nonzero": false_nonzero, "false_nonzero_upper95": bounds(false_nonzero, n)[1] if is_null else None,
        "wrong_sign": wrong_count, "wrong_sign_upper95": bounds(wrong_count, n)[1] if not is_null else None,
        "sign_declared": int(declared.sum()), "correct_sign_declared": int(declared.sum()) - wrong_count if not is_null else 0,
        "cardinality_mean": float(cardinality.mean()), "singleton": int((cardinality == 1).sum()),
        **{name: int(flags.sum()) for name, flags in states.items()},
    }


def cutoff_model(model, protocol, identifier, order):
    geometry_count, amplitude_count, dimension = model.templates.shape
    offsets = protocol["calibration_offsets_mV"]
    draws_per_cell = protocol["calibration_draws_per_cell"]
    thresholds = np.zeros(amplitude_count)
    order_statistics = []
    for level in range(amplitude_count):
        statistics = []
        for geometry, (offset_index, offset) in itertools.product(range(geometry_count), enumerate(offsets)):
            center = model.templates[geometry, level] + offset * model.nominal_shift
            index = (*identifier, level, geometry, offset_index)
            draws = center + innovations(protocol["seed"], "cutoff", index, draws_per_cell, dimension)
            losses = profile_loss(model, draws)
            statistic = losses[:, level] - losses.min(axis=1)
            statistics.append(float(np.partition(statistic, order - 1)[order - 1]))
        order_statistics.append(statistics)
        thresholds[level] = max(statistics)
    return thresholds, order_statistics


def validate_bank_axes(bank, fresh):
    for axis in ("fraction", "salt_mM", "voltage_mV", "amplitude_uC_m2"):
        np.testing.assert_allclose(bank[axis], fresh[axis], atol=1e-10, rtol=0)
    values = fresh["truth_mean_fA"]
    if not np.isfinite(values).all() or values.shape != fresh["truth_voltage_offset_fA_per_mV"].shape:
        raise ValueError("Fresh finite-volume mean and derivative grids are inconsistent.")


def truth_specs(bank, fresh, protocol):
    rank = list(bank["truth_name"]).index("matched_nominal")
    offgrid = int(np.argmax(abs(fresh["radius_nm"] - 5.0)))
    stress = protocol["reference_transfer_stress"]
    return [
        ("matched_bank", bank, rank, 1.0, 0.0, 0),
        *((str(name), fresh, i, 1.0, 0.0, i + 1) for i, name in enumerate(fresh["truth_name"])),
        ("offgrid_gain_error", fresh, offgrid, stress["true_gain"], 0.0, offgrid + 1),
        ("offgrid_wall_leakage", fresh, offgrid, 1.0, stress["true_wall_leakage"], offgrid + 1),
    ]


def truth_center(model, mechanism, bank, geometry, fraction_index, delta, scale, gain, leakage):
    if "truth_shifted_mean_fA" in bank:
        index = list(bank["electrode_offset_mV"]).index(delta)
        shifted = bank["truth_shifted_mean_fA"][geometry, fraction_index, :, :, index]
        terminal = model.extract_raw(shifted)
        electrode = model.extract_raw(np.zeros_like(mechanism), electrode=True)
        competitor = model.extract_raw(mechanism, interference=True)
        center = (terminal + delta * electrode + scale * competitor + model.raw_readout) @ model.projection.T
    else:
        center = model.projected_truth(bank, mechanism, geometry, fraction_index, delta, scale)
    if REFERENCE_KIND not in model.reference_kinds or (gain == 1 and leakage == 0):
        return center
    salt = list(bank["salt_mM"]).index(100.0)
    biases = [list(bank["voltage_mV"]).index(v) for v in (-50, 50)]
    difference = bank["truth_mean_fA"][geometry, fraction_index] - bank["truth_mean_fA"][geometry, model.zero]
    wall_even = difference[salt, biases].mean()
    ref = model.extract_raw(np.zeros_like(mechanism), interference=True) @ model.projection.T
    return center + ((gain - 1) * scale + leakage * wall_even) * ref


def exact_alias_center(model, fresh, geometry, level):
    null = fresh["truth_mean_fA"][geometry, model.zero]
    alternate = fresh["truth_mean_fA"][geometry, level]
    difference = alternate - null
    mirrored = difference[:, ::-1]
    counterfeit = null + (difference + mirrored) / 2
    alt_center = (model.extract_raw(alternate) + model.raw_readout) @ model.projection.T
    counterfeit_center = (model.extract_raw(counterfeit) + model.raw_readout) @ model.projection.T
    error = float(np.linalg.norm(alt_center - counterfeit_center))
    if error > 1e-7:
        raise AssertionError("The fresh truth alias does not agree in projected observations.")
    return alt_center, error


def summarize(cells, threshold):
    groups = defaultdict(list)
    for cell in cells:
        key = tuple(cell[name] for name in ("arm", "noise_fA", "rho", "truth", "method"))
        groups[key].append(cell)
    rows = []
    for (arm, noise, rho, truth, method), group in groups.items():
        null = [cell for cell in group if cell["fraction"] == 0]
        alt = [cell for cell in group if cell["fraction"] != 0]
        lower = min(c["coverage_lower95"] for c in group)
        rows.append({
            "arm": arm, "noise_fA": noise, "rho": rho, "truth": truth, "method": method,
            "min_coverage_lower95": lower, "min_coverage_rate": min(c["coverage_rate"] for c in group),
            "all_cells_coverage_gate": bool(lower >= threshold),
            "max_false_nonzero_rate": max(c["false_nonzero"] / c["n"] for c in null),
            "max_false_nonzero_upper95": max(c["false_nonzero_upper95"] for c in null),
            "max_wrong_sign_rate": max(c["wrong_sign"] / c["n"] for c in alt),
            "max_wrong_sign_upper95": max(c["wrong_sign_upper95"] for c in alt),
            "mean_cardinality": float(np.mean([c["cardinality_mean"] for c in group])),
            "max_model_inadequate_rate": max(c["model_inadequate"] / c["n"] for c in group),
        })
    return rows


def evaluate(bank, fresh, mechanism, schedules, stage4_protocol, protocol):
    validate_bank_axes(bank, fresh)
    amplitudes = bank["amplitude_uC_m2"]
    fractions = bank["fraction"]
    endpoints = np.flatnonzero(np.isclose(abs(fractions), .6)).tolist()
    cases = truth_specs(bank, fresh, protocol)
    conditions = protocol["noise_scenarios"]
    calibration_cells = (int(np.prod(bank["mean_fA"].shape[:3])) * len(protocol["calibration_offsets_mV"])
                         * len(conditions) * len(protocol["arms"]))
    order = cutoff_order(protocol["calibration_draws_per_cell"], 1 - protocol["target_coverage"],
                         calibration_cells, protocol["tolerance_failure_budget"])
    chi_square_cutoff = float(chi2.ppf(protocol["target_coverage"], df=1))
    cutoff_records, cells, alias = [], [], []
    counted = Counter()
    for (arm_index, arm), (scenario, condition) in itertools.product(enumerate(protocol["arms"]), enumerate(conditions)):
        model = make_assay(bank, mechanism, schedules["arms"][arm], stage4_protocol,
                           condition["noise_fA"], condition["rho"])
        identifier = (arm_index, scenario)
        dim = model.projection.shape[0]
        thresholds, local = cutoff_model(model, protocol, identifier, order)
        counted["calibration"] += sum(len(stats) for stats in local) * protocol["calibration_draws_per_cell"]
        absolute_cutoff = float(chi2.ppf(.99, df=dim)) if dim else 0.0
        common = {"arm": arm, **condition}
        cutoff_records.append({
            **common, "amplitude_uC_m2": amplitudes.tolist(), "cutoffs": thresholds.tolist(),
            "alias_linked_cutoff": float(thresholds[[model.zero, *endpoints]].max()),
            "chi_square_cutoff": chi_square_cutoff, "misfit_cutoff": absolute_cutoff,
            "residual_dimension": dim, "calibration_order_statistics": local,
        })
        for name, source, geometry, gain, leakage, stream_case in cases:
            for fraction_index, (oi, delta), (si, scale) in itertools.product(
                range(len(fractions)), enumerate(protocol["validation_offsets_mV"]),
                enumerate(protocol["validation_rectification_scales_fA"]),
            ):
                center = truth_center(model, mechanism, source, geometry, fraction_index, delta, scale, gain, leakage)
                n = protocol["validation_draws_per_cell"]
                index = (*identifier, stream_case, fraction_index, oi, si)
                draw = center + innovations(protocol["seed"], "validation", index, n, dim)
                losses = profile_loss(model, draw)
                masks, inadequate = build_sets(losses, thresholds, chi_square_cutoff, absolute_cutoff, model.zero, endpoints)
                counted["holdout_sets_scored"] += n
                for method, mask in masks.items():
                    cells.append({
                        **common, "truth": name, "method": method, "fraction": float(fractions[fraction_index]),
                        "amplitude_uC_m2": float(amplitudes[fraction_index]), "offset_mV": delta,
                        "rectification_scale_fA": scale,
                        **validation_row(mask, inadequate, amplitudes, model.zero, fraction_index),
                    })
        for geometry, level in itertools.product(range(len(fresh["truth_name"])), endpoints):
            center, difference = exact_alias_center(model, fresh, geometry, level)
            n = protocol["alias_draws_per_cell"]
            draw = center + innovations(protocol["seed"], "alias", (*identifier, geometry, level), n, dim)
            masks, inadequate = build_sets(
                profile_loss(model, draw), thresholds, chi_square_cutoff, absolute_cutoff, model.zero, endpoints
            )
            counted["alias_shared_draws"] += n
            for method, mask in masks.items():
                kept, states = decisions(mask, inadequate, amplitudes, model.zero)
                zero_retained, endpoint_retained = kept[:, model.zero], kept[:, level]
                sign = states["sign_plus"] | states["sign_minus"]
                if method == "alias_admitting" and np.any(endpoint_retained & ~zero_retained):
                    raise AssertionError("The alias-admitting set attributed an admitted endpoint.")
                alias.append({
                    **common, "truth": str(fresh["truth_name"][geometry]), "method": method, "fraction": float(fractions[level]),
                    "amplitude_uC_m2": float(amplitudes[level]), "n": n,
                    "contains_zero": int(zero_retained.sum()), "contains_endpoint": int(endpoint_retained.sum()),
                    "contains_both": int((zero_retained & endpoint_retained).sum()),
                    "unsupported_endpoint_attribution": int((endpoint_retained & ~zero_retained).sum()),
                    "unresolved": int((states["zero_or_nonzero"] | states["both_signs_no_zero"] | states["model_inadequate"]).sum()),
                    "sign_declared": int(sign.sum()), "model_inadequate": int(inadequate.sum()),
                    "projected_mean_difference_norm": difference,
                })
        print(f"{arm} noise={condition['noise_fA']:g} rho={condition['rho']:g}", flush=True)
    return cells, {
        "calibration_total_cells": calibration_cells, "calibration_order": order, "score_counts": dict(counted),
        "cutoffs": cutoff_records, "validation_rows": summarize(cells, protocol["target_coverage"]), "alias_rows": alias,
    }


def main():
    output = ROOT / "results/step05"
    sources = [
        ROOT / "protocol/step05_inference.json", ROOT / "protocol/step04_design.json",
        ROOT / "results/step04/candidate_schedules.json", ROOT / "results/step04/mechanisms.npz",
        ROOT / "results/step03/profile_bank.npz", output / "forward_truth.npz", Path(__file__).resolve(),
    ]
    protocol, step4, schedules = [json.loads(path.read_text(encoding="utf-8")) for path in sources[:3]]
    arrays = []
    for path in sources[3:6]:
        with np.load(path, allow_pickle=False) as loaded:
            arrays.append(dict(loaded))
    mechanisms, bank, fresh = arrays
    mechanism = mechanisms["mean_fA_per_scale"][list(mechanisms["name"]).index(step4["nominal_rectification_name"])]
    cells, summary = evaluate(bank, fresh, mechanism, schedules, step4, protocol)
    cell_path = output / "inference_cells.csv"
    with cell_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    inputs = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in [*sources, ROOT / "scripts/run_stage4_design.py", ROOT / "scripts/run_stage3_benchmark.py"]}
    write_json(output / "inference_summary.json", {
        "protocol_version": protocol["version"], "input_sha256": inputs,
        "cells_sha256": hashlib.sha256(cell_path.read_bytes()).hexdigest(), **summary,
    })
    print(summary["score_counts"], flush=True)


if __name__ == "__main__":
    main()
