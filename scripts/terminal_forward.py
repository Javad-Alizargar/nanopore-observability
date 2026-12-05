"""Build signed terminal-current curves from the pinned CPC pore solver."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
import csv
from itertools import product
import json
from pathlib import Path
import sys

# Import the CPC driver before NumPy to keep worker BLAS threads bounded.
from forward_preflight import CONFIG_PATH, CURRENT_ABS_TOL_A, CURRENT_REL_TOL, MEAN_Q, verify_repository
from verify_wall_units import sigma_to_wall_q, wall_q_to_sigma

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq


MAIN_GRID = (41, 121)
REFERENCE_RADIUS_NM = 5.0
SALTS_MM = (10.0, 100.0, 1000.0)
POSITIVE_KNOTS_MV = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0)
SIGNED_KNOTS_MV = tuple(-x for x in reversed(POSITIVE_KNOTS_MV[1:])) + POSITIVE_KNOTS_MV
FRACTIONS = (0.0, 0.15, 0.30, 0.60)
RADII_NM = (4.75, REFERENCE_RADIUS_NM, 5.25)
TOLERANCE = 2.5e-11


@dataclass(frozen=True)
class Case:
    salt_mM: float
    radius_nm: float
    fraction: float
    pore_bias_mV: float


def hall_series_resistance(radius_m, conductivity_S_m, multiplier=1.0):
    """Two equal semi-infinite bulk access resistances in series."""
    if not all(np.isfinite(x) for x in (radius_m, conductivity_S_m, multiplier)):
        raise ValueError("Series resistance inputs must be finite.")
    if radius_m <= 0 or conductivity_S_m <= 0 or multiplier < 0:
        raise ValueError("Radius and conductivity must be positive, multiplier nonnegative.")
    return multiplier / (2 * radius_m * conductivity_S_m)


class PoreCurve:
    """A monotone sampled I(V) with a bracketed terminal-voltage operator."""

    def __init__(self, pore_bias_V, current_A):
        bias = np.asarray(pore_bias_V, dtype=float)
        current = np.asarray(current_A, dtype=float)
        if bias.ndim != 1 or current.shape != bias.shape or len(bias) < 3:
            raise ValueError("A curve needs at least three matching one-dimensional samples.")
        if not np.all(np.isfinite(bias)) or not np.all(np.isfinite(current)):
            raise ValueError("Curve samples must be finite.")
        if np.any(np.diff(bias) <= 0) or np.any(np.diff(current) <= 0):
            raise ValueError("Bias and current samples must be strictly increasing.")
        self.bias = bias
        self.pore_current = PchipInterpolator(bias, current, extrapolate=False)

    def terminal(self, commanded_V, access_ohm, electrode_offset_V=0.0, readout_offset_A=0.0):
        if not all(np.isfinite(x) for x in (commanded_V, access_ohm, electrode_offset_V, readout_offset_A)) or access_ohm < 0:
            raise ValueError("Terminal inputs must be finite and access resistance nonnegative.")
        effective = commanded_V + electrode_offset_V

        def voltage_balance(pore_bias):
            return pore_bias + access_ohm * float(self.pore_current(pore_bias)) - effective

        left, right = self.bias[0], self.bias[-1]
        if voltage_balance(left) > 0 or voltage_balance(right) < 0:
            raise ValueError("Command is outside the sampled terminal voltage bracket.")
        pore_bias = brentq(voltage_balance, left, right, xtol=3e-16) if access_ohm else effective
        current = float(self.pore_current(pore_bias))
        return {
            "pore_bias_V": pore_bias,
            "ionic_current_A": current,
            "observed_current_A": current + readout_offset_A,
            "voltage_balance_residual_V": voltage_balance(pore_bias),
        }


def get_config(repo):
    source_path = str(repo / "src")
    if source_path not in sys.path:
        sys.path.insert(0, source_path)
    from pnp_da_pinn.config import load_config

    return load_config(repo / CONFIG_PATH)


def solve_case(repo, case):
    base = get_config(repo)
    from pnp_da_pinn.conservative import ConservativePNP, physical_current
    from pnp_da_pinn.grid import make_grid

    config = replace(
        base,
        geometry=replace(base.geometry, nr=MAIN_GRID[0], nz=MAIN_GRID[1], radius_nm=case.radius_nm),
        physics=replace(base.physics, bulk_concentration_mol_m3=case.salt_mM, applied_voltage_V=case.pore_bias_mV / 1000),
    )
    scales = config.scales
    sigma = wall_q_to_sigma(MEAN_Q, REFERENCE_RADIUS_NM * 1e-9, scales.permittivity_F_m, scales.thermal_voltage_V)
    grid = make_grid(config.geometry)
    harmonic = np.cos(np.pi * grid.z[1:-1])
    harmonic = (harmonic - harmonic[::-1]) / 2
    wall = sigma_to_wall_q(sigma * (1 + case.fraction * harmonic), case.radius_nm * 1e-9, scales.permittivity_F_m, scales.thermal_voltage_V)
    psi = config.physics.applied_voltage_V / scales.thermal_voltage_V
    solution = ConservativePNP(grid, scales.poisson_coupling, psi, wall).solve(tolerance=TOLERANCE)
    currents = physical_current(solution, grid, config)
    current = float(np.mean(currents))
    spread = float(np.ptp(currents))
    limit = max(CURRENT_ABS_TOL_A, CURRENT_REL_TOL * abs(current))
    if not solution.converged or not np.isfinite(current) or spread > limit:
        raise RuntimeError(f"Conservative solve failed for {case}: residual={solution.residual:g}, current spread={spread:g} A")
    return {
        "salt_mM": case.salt_mM,
        "radius_nm": case.radius_nm,
        "fraction": case.fraction,
        "pore_bias_mV": case.pore_bias_mV,
        "current_A": current,
        "mean_wall_sigma_C_m2": float(sigma),
        "mean_wall_q": float(np.mean(wall)),
        "axial_current_range_A": spread,
        "solver_residual": float(solution.residual),
        "minimum_concentration": float(min(solution.c_plus.min(), solution.c_minus.min())),
        "origin": "direct_PNP",
    }


def use_symmetry(rows):
    completed = []
    for row in rows:
        fraction, voltage = row["fraction"], row["pore_bias_mV"]
        if fraction > 0 or voltage > 0:
            completed.append({**row, "fraction": -fraction if fraction else 0.0, "pore_bias_mV": -voltage,
                              "current_A": -row["current_A"], "origin": "axial_reflection"})
    return [*rows, *completed]


def group_curves(rows):
    knots = {}
    for row in rows:
        key = row["salt_mM"], row["radius_nm"], row["fraction"]
        knots.setdefault(key, []).append((row["pore_bias_mV"] / 1000, row["current_A"]))
    return {key: PoreCurve(*zip(*sorted(samples))) for key, samples in knots.items()}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_numeric(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return [{key: (value if key == "origin" else float(value)) for key, value in row.items()}
                for row in csv.DictReader(handle)]


def direct_term_current(repo, salt, radius, fraction, command_mV, access, approximate_pore_V):
    command = command_mV / 1000
    evaluations = {}

    def voltage_balance(voltage):
        if voltage not in evaluations:
            row = solve_case(repo, Case(salt, radius, fraction, voltage * 1000))
            evaluations[voltage] = row["current_A"]
        return voltage + access * evaluations[voltage] - command

    delta = 0.00025
    root = brentq(voltage_balance, approximate_pore_V - delta, approximate_pore_V + delta, xtol=2e-14)
    residual = voltage_balance(root)
    return evaluations[root], root, len(evaluations), residual


def check_terminal_holdout(root, case):
    salt, cmd, access, approximate = case
    truth = [direct_term_current(root, salt, REFERENCE_RADIUS_NM, f, cmd, access, point["pore_bias_V"])
             for f, point in zip((0.60, -0.60), approximate)]
    estimated_delta = (approximate[0]["ionic_current_A"] - approximate[1]["ionic_current_A"]) * 1e15
    direct_delta = (truth[0][0] - truth[1][0]) * 1e15
    if direct_delta * estimated_delta <= 0:
        raise RuntimeError(f"Contrast sign mismatch against direct PNP at {salt:g} mM, {cmd:g} mV.")
    return {
        "salt_mM": salt, "commanded_mV": cmd, "bidirectional_pair_fraction": 0.60,
        "series_resistance_ohm": access, "surrogate_pair_contrast_fA": estimated_delta,
        "direct_pair_contrast_fA": direct_delta, "absolute_pair_error_fA": abs(direct_delta - estimated_delta),
        "relative_pair_error": abs(direct_delta - estimated_delta) / abs(direct_delta),
        "direct_solves": sum(v[2] for v in truth),
        "maximum_direct_balance_residual_V": max(abs(v[3]) for v in truth),
    }


def validate(root, curves, nominal_hall, pool):
    checks = []
    for salt, cmd in product(SALTS_MM, (17.0, 37.0, 50.0)):
        access = nominal_hall[salt]
        forecast = [curves[(salt, REFERENCE_RADIUS_NM, f)].terminal(cmd/1000, access) for f in (0.60, -0.60)]
        checks.append((salt, cmd, access, forecast))
    return list(pool.map(partial(check_terminal_holdout, root), checks))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results/step02"))
    parser.add_argument("--jobs", type=int, default=6)
    opts = parser.parse_args()
    repo, out = opts.repo.resolve(), opts.output_dir.resolve()
    revision = verify_repository(repo)
    config = get_config(repo)
    from pnp_da_pinn.scales import FARADAY, GAS_CONSTANT

    cases = [Case(s, r, 0.0, v) for s, r, v in product(SALTS_MM, RADII_NM, POSITIVE_KNOTS_MV)]
    cases += [Case(s, REFERENCE_RADIUS_NM, f, v) for s, f, v in product(SALTS_MM, FRACTIONS[1:], SIGNED_KNOTS_MV)]
    kappa = {s: FARADAY**2 * s * (config.physics.diffusion_cation_m2_s + config.physics.diffusion_anion_m2_s)
             / (GAS_CONSTANT * config.physics.temperature_K) for s in SALTS_MM}
    hall = {s: hall_series_resistance(REFERENCE_RADIUS_NM * 1e-9, kappa[s]) for s in SALTS_MM}
    with ProcessPoolExecutor(max_workers=opts.jobs) as pool:
        rows = list(pool.map(partial(solve_case, repo), cases, chunksize=3))
        all_rows = use_symmetry(rows)
        curves = group_curves(all_rows)
        print(f"{len(rows)} direct knots completed. Checking held-out terminal roots.", flush=True)
        checkpoint = validate(repo, curves, hall, pool)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "pore_iv_curves.csv", all_rows)
    summary = {
        "revision": revision, "grid": MAIN_GRID, "solver_tolerance": TOLERANCE,
        "input_definition": "Fixed physical mean wall charge. Fraction f multiplies the first axial odd harmonic in sigma(z)=sigma0[1+f cos(pi z/L)]. The signed physical coefficient is sigma0*f.",
        "terminal_definition": "Effective command is Vcmd + electrode offset. Effective command equals pore voltage plus R_access times ionic current. A separate current readout offset is added after solving voltage balance.",
        "limitations": "Axisymmetric straight pore and equal baths. Access is a lumped symmetric Maxwell–Hall term using ideal Nernst–Einstein bulk conductivity rather than a resolved access region or calibrated conductivity. Electrode and readout offsets are scenarios. Curves are used within the simulated bias range.",
        "salt_mM": list(SALTS_MM), "radii_nm": list(RADII_NM), "fractions": list(FRACTIONS),
        "bulk_conductivity_model_S_m": kappa, "nominal_hall_series_ohm": hall,
        "direct_table_solves": len(rows), "reflection_derived_rows": len(all_rows)-len(rows),
        "direct_holdout_solves": sum(row["direct_solves"] for row in checkpoint),
        "maximum_relative_holdout_pair_error": max(row["relative_pair_error"] for row in checkpoint),
        "maximum_direct_voltage_balance_residual_V": max(row["maximum_direct_balance_residual_V"] for row in checkpoint),
        "maximum_axial_current_range_A": max(row["axial_current_range_A"] for row in rows),
        "direct_terminal_holdouts": checkpoint,
    }
    (out / "terminal_forward.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"{len(rows)} directly solved knots, {len(all_rows)-len(rows)} reflection-derived rows, {summary['direct_holdout_solves']} independent root-solve evaluations.")
    print(f"Max relative interpolation error for held-out terminal pair: {summary['maximum_relative_holdout_pair_error']:.4%}")


if __name__ == "__main__":
    main()
