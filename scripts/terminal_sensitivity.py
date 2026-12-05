"""Quantify local and finite terminal signatures under declared nuisance scenarios."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from terminal_forward import REFERENCE_RADIUS_NM, SALTS_MM, group_curves, hall_series_resistance, load_numeric, write_csv


COMMANDS_MV = (-50.0, -25.0, -10.0, 0.0, 10.0, 25.0, 50.0)
PLANS = {
    "one_magnitude_pair": (-50.0, 50.0),
    "one_magnitude_and_zero": (-50.0, 0.0, 50.0),
    "two_magnitudes": (-50.0, -25.0, 25.0, 50.0),
    "two_magnitudes_and_zero": (-50.0, -25.0, 0.0, 25.0, 50.0),
    "three_magnitudes_and_zero": COMMANDS_MV,
}


def scaled_projection(target, nuisance, relative_cutoff=1e-8):
    """Project the discrete signature onto the complement of a nuisance span."""
    target = np.asarray(target, dtype=float)
    nuisance = np.asarray(nuisance, dtype=float)
    if target.ndim != 1 or nuisance.ndim != 2 or nuisance.shape[0] != len(target):
        raise ValueError("Target and nuisance row counts differ.")
    if not 0 < relative_cutoff < 1:
        raise ValueError("The singular-value threshold must lie between 0 and 1.")
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(nuisance)):
        raise ValueError("Projection inputs must be finite.")
    norms = np.linalg.norm(nuisance, axis=0)
    keep_col = norms > 0
    scaled = nuisance[:, keep_col] / norms[keep_col]
    basis, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    rank = int(np.count_nonzero(singular > relative_cutoff*singular[0])) if singular.size else 0
    basis = basis[:, :rank]
    residual = target - basis @ (basis.T @ target)
    raw = float(np.linalg.norm(target))
    after = float(np.linalg.norm(residual))
    return {
        "relative_svd_threshold": relative_cutoff, "nuisance_rank": rank,
        "scaled_nuisance_singular_values": singular.tolist(),
        "raw_signature_norm": raw, "profiled_signature_norm": after,
        "fraction_amplitude_retained": after/raw if raw else None,
        "fraction_information_retained_iid": (after/raw)**2 if raw else None,
    }


def calculate(curves, forward, source_rows):
    conductivity = {float(k): v for k, v in forward["bulk_conductivity_model_S_m"].items()}
    sigma_micro = 1e6 * source_rows[0]["mean_wall_sigma_C_m2"]

    def current(s, bias, fraction=0.0, radius=REFERENCE_RADIUS_NM, hall_multiplier=1.0, voltage_error_mV=0.0):
        resistance = hall_series_resistance(radius*1e-9, conductivity[s], hall_multiplier)
        result = curves[(s, radius, fraction)].terminal(bias/1000, resistance, electrode_offset_V=voltage_error_mV/1000)
        if abs(result["voltage_balance_residual_V"]) > 1e-13:
            raise RuntimeError("Terminal-voltage balance did not close.")
        return result["ionic_current_A"] * 1e15

    rows, series = [], []
    for salt in SALTS_MM:
        for command in COMMANDS_MV:
            nominal = current(salt, command)
            first, second = [(current(salt, command, f)-current(salt, command, -f))/(2*sigma_micro*f) for f in (0.15, 0.30)]
            pair = current(salt, command, 0.60)-current(salt, command, -0.60)
            voltage_d = (current(salt, command, voltage_error_mV=0.05)-current(salt, command, voltage_error_mV=-0.05))/0.1
            radius_d = (current(salt, command, radius=5.25)-current(salt, command, radius=4.75))/0.5
            access_d = (current(salt, command, hall_multiplier=1.25)-current(salt, command, hall_multiplier=0.75))/0.5
            rows.append({
                "salt_mM": salt, "command_mV": command, "nominal_current_pA": nominal/1000,
                "odd_sensitivity_fA_per_uC_m2": first, "odd_wide_difference_fA_per_uC_m2": second,
                "odd_pair_current_contrast_fA": pair, "radius_sensitivity_fA_per_nm": radius_d,
                "access_sensitivity_fA_per_hall_factor": access_d, "voltage_offset_sensitivity_fA_per_mV": voltage_d,
                "readout_offset_sensitivity_fA_per_fA": 1.0,
            })
        for mult in (0.0, 0.25, 0.50, 0.75, 1.0, 1.25, 1.50, 2.0):
            pair = current(salt, 50, .60, hall_multiplier=mult)-current(salt, 50, -.60, hall_multiplier=mult)
            series.append({"salt_mM": salt, "hall_multiplier": mult, "uniform_current_pA": current(salt, 50, hall_multiplier=mult)/1000,
                           "odd_pair_contrast_fA": pair})

    lookup = {(r["salt_mM"], r["command_mV"]): r for r in rows}
    summaries = []
    for salt in SALTS_MM:
        positive, negative = [lookup[(salt, v)] for v in (50.0, -50.0)]
        idx = "odd_sensitivity_fA_per_uC_m2"
        error = abs(positive[idx]-negative[idx])
        if error > max(1e-7, 2e-6*abs(positive[idx])):
            raise RuntimeError("Target parity under equal baths was not reproduced.")
        alias = 0.5 * sum(current(salt, b, voltage_error_mV=0.1)-current(salt, b) for b in (-50.0, 50.0))
        equivalent_offset_fA = abs(positive["odd_pair_current_contrast_fA"]/2)
        summaries.append({
            "salt_mM": salt, "pair_difference_terminal_50mV_fA": positive["odd_pair_current_contrast_fA"],
            "half_pair_signal_fA": equivalent_offset_fA,
            "induced_even_signal_from_0p1mV_voltage_offset_fA": alias,
            "relative_offset_to_half_pair_signal": abs(alias)/equivalent_offset_fA,
            "terminal_nuisance_note": "0.1 mV is an assumed single-step voltage offset, not an instrument calibration.",
        })

    projections = []
    for plan, voltages in PLANS.items():
        for salt_set in ((SALTS_MM[0],), (SALTS_MM[1],), (SALTS_MM[2],), SALTS_MM):
            sub = [lookup[(salt,v)] for salt in salt_set for v in voltages]
            target = np.array([row["odd_sensitivity_fA_per_uC_m2"] for row in sub])
            geometry = np.array([[row["radius_sensitivity_fA_per_nm"], row["access_sensitivity_fA_per_hall_factor"]] for row in sub])
            offsets, electrode = [], []
            for salt in salt_set:
                offsets.append([float(row["salt_mM"] == salt) for row in sub])
                electrode.append([row["voltage_offset_sensitivity_fA_per_mV"] if row["salt_mM"] == salt else 0.0 for row in sub])
            offset_only = np.column_stack([geometry, *offsets])
            unknown = np.column_stack([offset_only, *electrode])
            projections.append({
                "plan": plan, "salt_mM": list(salt_set), "commands_mV": list(voltages), "reading_count": len(sub),
                "geometry_only": scaled_projection(target, geometry),
                "geometry_and_readout_offsets": scaled_projection(target, offset_only),
                "geometry_readout_and_electrode_offsets": scaled_projection(target, unknown),
                "svd_threshold_sensitivity": [scaled_projection(target, unknown, rel)
                                              for rel in (1e-10, 1e-6, 1e-4)],
            })
    worst_35plus = max(abs(r["odd_sensitivity_fA_per_uC_m2"]-r["odd_wide_difference_fA_per_uC_m2"])
                       / abs(r["odd_sensitivity_fA_per_uC_m2"]) for r in rows if abs(r["command_mV"]) >= 25)
    return rows, series, {
        "mean_wall_charge_uC_m2": sigma_micro, "terminal_pair_summaries": summaries,
        "conditional_projections": projections,
        "max_relative_target_derivative_step_change_at_25_and_50mV": worst_35plus,
        "parameters": {"fraction_half_width": 0.15, "fraction_wider_check": 0.30, "finite_pair_fraction": 0.60,
                       "radius_half_step_nm": 0.25, "access_multiplier_half_step": 0.25, "voltage_offset_half_step_mV": 0.05,
                       "hold_mean_wall_charge_physical": True},
        "error_model": "Projection uses identity observation weighting for a local, i.i.d. scenario. The modeled readout and voltage offsets are unknown by salt. Radius and Hall scale are shared. Salt concatenation assumes a common physical contrast. Fractions describe geometry of sensitivity vectors, not device power or measured covariance.",
        "limits": "Numerically small residual norms can reflect model or differentiation floors. Constant series access preserves reflection. Asymmetry and regulated charge are later model-discrepancy scenarios. Schedules here are neither time-matched nor calibrated experiments.",
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/step02"))
    folder = parser.parse_args().results_dir
    currents = load_numeric(folder / "pore_iv_curves.csv")
    forward = json.loads((folder / "terminal_forward.json").read_text(encoding="utf-8"))
    rows, series, summary = calculate(group_curves(currents), forward, currents)
    write_csv(folder / "terminal_sensitivity.csv", rows)
    write_csv(folder / "series_access_scenarios.csv", series)
    (folder / "terminal_sensitivity.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary["terminal_pair_summaries"], indent=2))


if __name__ == "__main__":
    main()
