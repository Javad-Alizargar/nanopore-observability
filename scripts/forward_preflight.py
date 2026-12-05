#!/usr/bin/env python3
"""Audit axial charge contrasts with the pinned, corrected CPC forward solver."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import csv
from itertools import product
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

# Each process runs sparse direct solves. Avoid nested BLAS parallelism.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import scipy


EXPECTED_REVISION = "59e74a7459aa4c1f1900411361f3d0a32e235b67"
SOURCE_URL = "https://github.com/Javad-Alizargar/nanopore-da-pinn"
CONFIG_PATH = Path("configs/surface_wall_0p036mC.yaml")
SALTS_MM = (10.0, 100.0, 1000.0)
VOLTAGES_MV = (-50.0, -25.0, -10.0, -2.0, 0.0, 2.0, 10.0, 25.0, 50.0)
MAIN_GRIDS = ((21, 61), (41, 121))
CHECK_GRID = (61, 181)
CHECK_VOLTAGES_MV = (-50.0, 50.0)
MEAN_Q = -0.01
AMPLITUDE = 0.6
SHELL_R_MIN = 0.8
MAIN_TOLERANCE = 1e-10
CHECK_TOLERANCE = 2.5e-11
CURRENT_REL_TOL = 1e-9
CURRENT_ABS_TOL_A = 5e-21
FIELD_REFLECTION_REL_TOL = 1e-6


@dataclass(frozen=True)
class RunGroup:
    study: str
    grid: tuple[int, int]
    salt: float
    voltage: float
    tolerance: float


def git(repo, *arguments):
    return subprocess.check_output(
        ["git", "-C", str(repo), *arguments], text=True, encoding="utf-8"
    ).strip()


def verify_repository(repo):
    revision = git(repo, "rev-parse", "HEAD")
    if revision != EXPECTED_REVISION:
        raise ValueError(f"Expected upstream commit {EXPECTED_REVISION}, found {revision}.")
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("The upstream clone has changes to tracked files.")
    if not (repo / CONFIG_PATH).is_file():
        raise ValueError(f"Upstream configuration missing: {CONFIG_PATH}")
    return revision


def axial_profiles(active_z):
    even = np.cos(2 * np.pi * active_z)
    odd = np.cos(np.pi * active_z)

    # Impose parity exactly on the discrete nodes before centering.
    even = (even + even[::-1]) / 2
    even -= even.mean()
    odd = (odd - odd[::-1]) / 2
    profiles = {
        "uniform": np.full_like(active_z, MEAN_Q),
        "even_plus": MEAN_Q * (1 + AMPLITUDE * even),
        "even_minus": MEAN_Q * (1 - AMPLITUDE * even),
        "odd_plus": MEAN_Q * (1 + AMPLITUDE * odd),
        "odd_minus": MEAN_Q * (1 - AMPLITUDE * odd),
    }
    for name, profile in profiles.items():
        if not np.all(profile < 0) or not np.isclose(profile.mean(), MEAN_Q, atol=1e-14, rtol=0):
            raise RuntimeError(f"Wall profile {name} violates its negative sign or mean charge.")
    if not np.array_equal(profiles["odd_plus"][::-1], profiles["odd_minus"]):
        raise RuntimeError("Odd-mode profiles are not exact axial reflections on the grid.")
    return profiles


def shell_weights(grid):
    # The annular area measure is proportional to r dr. Clip any cell
    # intersecting r/R=0.8 rather than assigning its entire area to the shell.
    left = np.maximum(SHELL_R_MIN, grid.r - grid.dr / 2)
    right = np.minimum(1.0, grid.r + grid.dr / 2)
    return np.maximum(0.0, (right**2 - left**2) / 2)


def relative_field(field, baseline, weights=None):
    diff = field - baseline
    if weights is None:
        return float(np.linalg.norm(diff) / np.linalg.norm(baseline))
    return float(np.sqrt(np.sum(weights * diff**2) / np.sum(weights * baseline**2)))


def simulate_group(repo, group):
    from pnp_da_pinn.config import load_config
    from pnp_da_pinn.conservative import ConservativePNP, physical_current
    from pnp_da_pinn.grid import make_grid
    from pnp_da_pinn.scales import voltage_to_psi

    base = load_config(repo / CONFIG_PATH)
    nr, nz = group.grid
    geometry = replace(base.geometry, nr=nr, nz=nz)
    physics = replace(
        base.physics,
        bulk_concentration_mol_m3=group.salt,
        applied_voltage_V=group.voltage / 1000,
    )
    config = replace(base, geometry=geometry, physics=physics)
    grid = make_grid(geometry)
    active_z = grid.z[1:-1]
    profiles = axial_profiles(active_z)
    radial_weights = shell_weights(grid)
    if not np.isclose(radial_weights.sum(), (1 - SHELL_R_MIN**2) / 2, atol=1e-13, rtol=0):
        raise RuntimeError(f"Shell quadrature does not integrate a constant on {group.grid}.")
    azimuthal_weights = radial_weights[:, None]

    values = {}
    summaries = []
    left_potential = voltage_to_psi(group.voltage / 1000, config.scales)
    for name, wall_profile in profiles.items():
        problem = ConservativePNP(grid, config.scales.poisson_coupling, left_potential, wall_profile)
        solution = problem.solve(tolerance=group.tolerance)
        current = physical_current(solution, grid, config)
        current_range = float(np.ptp(current))
        current_scale = float(np.max(np.abs(current)))
        conservation_floor = max(CURRENT_ABS_TOL_A, CURRENT_REL_TOL * current_scale)
        if (
            not solution.converged
            or not np.all(np.isfinite(current))
            or current_range > conservation_floor
            or (group.voltage == 0 and current_scale > CURRENT_ABS_TOL_A)
        ):
            raise RuntimeError(
                f"Forward verification failed for {group}, {name}: "
                f"converged={solution.converged}, residual={solution.residual:.3e}, "
                f"current range={current_range:.3e} A, max current={current_scale:.3e} A."
            )

        charge = solution.c_plus - solution.c_minus
        axial_charge_mean = (radial_weights @ charge) / radial_weights.sum()
        wall = charge[:, 1:-1]
        volume_rms = float(np.sqrt(np.mean((radial_weights @ wall**2) / radial_weights.sum())))
        if name == "uniform":
            reference_charge = charge
        row = {
            "study": group.study,
            "nr": nr,
            "nz": nz,
            "salt_mM": group.salt,
            "voltage_mV": group.voltage,
            "profile": name,
            "current_A": float(current.mean()),
            "current_pA": float(current.mean() * 1e12),
            "wall_mean_q": float(wall_profile.mean()),
            "wall_min_q": float(wall_profile.min()),
            "wall_max_q": float(wall_profile.max()),
            "near_wall_charge_rms": volume_rms,
            "near_wall_nodal_delta_vs_uniform_rel": relative_field(
                charge[grid.r >= SHELL_R_MIN], reference_charge[grid.r >= SHELL_R_MIN]
            ),
            "near_wall_volume_delta_vs_uniform_rel": relative_field(
                wall, reference_charge[:, 1:-1], azimuthal_weights
            ),
            "residual_inf": float(solution.residual),
            "solver_tolerance": group.tolerance,
            "iterations": int(solution.iterations),
            "axial_current_range_A": current_range,
            "axial_current_range_rel": current_range / current_scale if group.voltage else None,
            "min_cation": float(solution.c_plus.min()),
            "min_anion": float(solution.c_minus.min()),
        }
        values[name] = {"charge": charge, "row": row, "axial_charge_mean": axial_charge_mean}
        summaries.append(row)
    return group, grid, profiles, values, summaries


def describe_pairs(group, grid, values):
    nr, nz = group.grid
    pairs = []
    for label, left, right in (
        ("even_twin", "even_plus", "even_minus"),
        ("odd_mirror", "odd_plus", "odd_minus"),
    ):
        a, b = values[left], values[right]
        difference = a["row"]["current_A"] - b["row"]["current_A"]
        charge_a, charge_b = a["charge"], b["charge"]
        shell_mask = grid.r >= SHELL_R_MIN
        pairs.append({
            "study": group.study,
            "nr": nr,
            "nz": nz,
            "salt_mM": group.salt,
            "voltage_mV": group.voltage,
            "pair": label,
            "current_difference_fA": difference * 1e15,
            "absolute_current_difference_fA": abs(difference) * 1e15,
            "relative_current_difference": abs(difference) / abs(a["row"]["current_A"])
            if group.voltage else None,
            "relative_nodal_charge_difference": relative_field(charge_b[shell_mask], charge_a[shell_mask]),
            "relative_volume_charge_difference": relative_field(
                charge_b[:, 1:-1], charge_a[:, 1:-1], shell_weights(grid)[:, None]
            ),
        })
    return pairs


def mirror_label(label):
    return {"odd_plus": "odd_minus", "odd_minus": "odd_plus"}.get(label, label)


def parity_and_reflection(outputs, group):
    positive = outputs[group][2]
    negative_group = replace(group, voltage=-group.voltage)
    negative = outputs[negative_group][2]
    nr, nz = group.grid
    parity, reflection = [], []
    for profile in positive:
        p = positive[profile]
        n = negative[profile]
        mirror = negative[mirror_label(profile)]
        i_plus = p["row"]["current_A"]
        i_minus = n["row"]["current_A"]
        i_mirror = mirror["row"]["current_A"]
        even = (i_plus + i_minus) / 2
        odd = (i_plus - i_minus) / 2
        parity.append({
            "study": group.study, "nr": nr, "nz": nz, "salt_mM": group.salt,
            "bias_mV": group.voltage, "profile": profile,
            "even_current_fA": even * 1e15, "odd_current_pA": odd * 1e12,
            "odd_current_per_bias_nS": odd * 1e12 / group.voltage,
            "absolute_even_over_odd": abs(even / odd),
        })
        closure = abs(i_plus + i_mirror)
        reflected_field_error = relative_field(mirror["charge"][:, ::-1], p["charge"])
        if (
            closure > max(CURRENT_ABS_TOL_A, CURRENT_REL_TOL * max(abs(i_plus), abs(i_mirror)))
            or reflected_field_error > FIELD_REFLECTION_REL_TOL
        ):
            raise RuntimeError(f"Reflection verification failed for {group}, {profile}.")
        reflection.append({
            "study": group.study, "nr": nr, "nz": nz, "salt_mM": group.salt,
            "bias_mV": group.voltage, "profile": profile, "mirror_profile": mirror_label(profile),
            "absolute_current_reflection_residual_fA": closure * 1e15,
            "relative_reflection_field_error": reflected_field_error,
        })
    return parity, reflection


def numerical_comparison(by_pair, by_case, checks, old_study, old_grid, new_study, new_grid):
    comparisons = []
    for salt, voltage in checks:
        old = (old_study, *old_grid, salt, voltage)
        new = (new_study, *new_grid, salt, voltage)
        for label, left, right in (
            ("even_twin", "even_plus", "even_minus"),
            ("odd_mirror", "odd_plus", "odd_minus"),
        ):
            a, b = by_pair[(*old, label)], by_pair[(*new, label)]
            old_delta = a["current_difference_fA"]
            new_delta = b["current_difference_fA"]
            scale = max(abs(old_delta), abs(new_delta))
            comparisons.append({
                "old_study": old_study,
                "old_grid": list(old_grid),
                "new_study": new_study,
                "new_grid": list(new_grid),
                "salt_mM": salt, "voltage_mV": voltage, "pair": label,
                "old_current_contrast_fA": old_delta,
                "new_current_contrast_fA": new_delta,
                "absolute_contrast_shift_fA": abs(new_delta - old_delta),
                "relative_contrast_shift": abs(new_delta - old_delta) / scale if scale else None,
                "max_absolute_individual_current_shift_fA": max(
                    abs(by_case[(*old, name)]["current_A"] - by_case[(*new, name)]["current_A"]) * 1e15
                    for name in (left, right)
                ),
                "absolute_volume_relative_l2_shift": abs(
                    a["relative_volume_charge_difference"] - b["relative_volume_charge_difference"]
                ),
            })
    return comparisons


def make_groups():
    return [
        RunGroup("main", grid, salt, voltage, MAIN_TOLERANCE)
        for grid, salt, voltage in product(MAIN_GRIDS, SALTS_MM, VOLTAGES_MV)
    ] + [
        RunGroup("mesh_check", CHECK_GRID, salt, voltage, MAIN_TOLERANCE)
        for salt, voltage in product(SALTS_MM, CHECK_VOLTAGES_MV)
    ] + [
        RunGroup("tolerance_check", MAIN_GRIDS[-1], salt, voltage, CHECK_TOLERANCE)
        for salt, voltage in product(SALTS_MM, CHECK_VOLTAGES_MV)
    ]


def write_outputs(outdir, cases, report):
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "forward_preflight.csv"
    json_path = outdir / "forward_preflight.json"
    # The solver checks complete before any existing result file is replaced.
    csv_tmp = csv_path.with_suffix(".csv.tmp")
    json_tmp = json_path.with_suffix(".json.tmp")
    with csv_tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    json_tmp.write_text(
        json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    csv_tmp.replace(csv_path)
    json_tmp.replace(json_path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Upstream checkout at the corrected v0.007 commit.")
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "step01"
    )
    parser.add_argument("--jobs", type=int, default=4, help="Number of single-threaded solver workers.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    repo = args.repo.resolve()
    try:
        revision = verify_repository(repo)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    sys.path.insert(0, str(repo / "src"))

    groups = make_groups()
    outputs = {}
    pairs, cases = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for done, (group, grid, profiles, values, summaries) in enumerate(
            pool.map(simulate_group, [repo] * len(groups), groups), start=1
        ):
            outputs[group] = grid, profiles, values
            cases.extend(summaries)
            pairs.extend(describe_pairs(group, grid, values))
            if done % 6 == 0 or done == len(groups):
                print(f"Verified {done}/{len(groups)} condition groups", flush=True)
    verify_repository(repo)

    parity, reflection = [], []
    for group in groups:
        if group.voltage > 0:
            pv, rv = parity_and_reflection(outputs, group)
            parity.extend(pv)
            reflection.extend(rv)

    by_case = {(x["study"], x["nr"], x["nz"], x["salt_mM"], x["voltage_mV"], x["profile"]): x for x in cases}
    by_pair = {(x["study"], x["nr"], x["nz"], x["salt_mM"], x["voltage_mV"], x["pair"]): x for x in pairs}
    mesh_checks = numerical_comparison(
        by_pair, by_case, product(SALTS_MM, VOLTAGES_MV),
        "main", MAIN_GRIDS[0], "main", MAIN_GRIDS[1]
    ) + numerical_comparison(
        by_pair, by_case, product(SALTS_MM, CHECK_VOLTAGES_MV),
        "main", MAIN_GRIDS[1], "mesh_check", CHECK_GRID
    )
    tolerance_checks = numerical_comparison(
        by_pair, by_case, product(SALTS_MM, CHECK_VOLTAGES_MV),
        "main", MAIN_GRIDS[1], "tolerance_check", MAIN_GRIDS[1]
    )

    curves = []
    for group in groups:
        if group.study == "main" and group.grid == MAIN_GRIDS[-1] and group.voltage == 50:
            grid, profiles, values = outputs[group]
            curves.append({
                "salt_mM": group.salt, "voltage_mV": group.voltage,
                "r_over_R": grid.r.tolist(), "z_over_L": grid.z.tolist(),
                "wall_z_over_L": grid.z[1:-1].tolist(),
                "wall_profiles_q": {name: profile.tolist() for name, profile in profiles.items()},
                "shell_mean_charge_cplus_minus_cminus": {
                    name: data["axial_charge_mean"].tolist() for name, data in values.items()
                },
            })
    # Reserve one original 2-D map for inspecting the two profiles on the finest full grid.
    representative = RunGroup("main", MAIN_GRIDS[-1], 100.0, 50.0, MAIN_TOLERANCE)
    grid, _, map_fields = outputs[representative]
    map_charge = map_fields["even_minus"]["charge"] - map_fields["even_plus"]["charge"]
    report = {
        "source": {"url": SOURCE_URL, "revision": revision, "configuration": CONFIG_PATH.as_posix()},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "platform": platform.system()},
        "design": {
            "radius_nm": 5.0, "length_nm": 30.0, "temperature_K": 298.15,
            "diffusivities_m2_s": [1.96e-9, 2.03e-9],
            "boundary_conditions": "Equal 1:1 bath concentrations, left potential V, right reference 0.",
            "main_grids": MAIN_GRIDS, "check_grid": CHECK_GRID,
            "salt_mM": SALTS_MM, "voltages_mV": VOLTAGES_MV, "check_voltages_mV": CHECK_VOLTAGES_MV,
            "wall_mean_q": MEAN_Q, "wall_amplitude_fraction": AMPLITUDE,
            "wall_profiles": "Dimensionless q0[1±0.6h(u)] over active axial wall nodes, where u=z/L. The even h is centered cos(2πu); the odd h is antisymmetrized cos(πu).",
            "near_wall_radius_fraction": SHELL_R_MIN,
            "near_wall_nodal_l2": "Unweighted nodal L2 over r/R≥0.8 and all axial nodes, matching the earlier forward illustration.",
            "near_wall_volume_l2": "Annular cell areas clipped to r/R≥0.8 and active axial interior nodes, relative to the first profile in each comparison.",
            "current_parity": "Even: [I(+V)+I(-V)]/2. Odd: [I(+V)-I(-V)]/2.",
            "reflection": "With identical baths and symmetric geometry, I(V,σ)=−I(−V,σ reflected). The near-wall mobile charge field reflects axially.",
            "solver_tolerances": [MAIN_TOLERANCE, CHECK_TOLERANCE],
            "current_absolute_tolerance_A": CURRENT_ABS_TOL_A,
            "current_relative_tolerance": CURRENT_REL_TOL,
            "relative_field_reflection_tolerance": FIELD_REFLECTION_REL_TOL,
            "limits": "Deterministic forward simulations of an ideal cylindrical, constant-charge, steady PNP model. Numerical sensitivity checks and signals are not an instrument noise floor, inverse recovery, realistic measurement tolerance, or evidence of general identifiability.",
        },
        "summary": {
            "verified_cases": len(cases),
            "condition_groups": len(groups),
            "zero_bias_cases": sum(x["voltage_mV"] == 0 for x in cases),
            "reflected_comparisons": len(reflection),
            "maximum_residual_inf": max(x["residual_inf"] for x in cases),
            "maximum_relative_axial_current_range_nonzero_bias": max(
                x["axial_current_range_rel"] for x in cases if x["axial_current_range_rel"] is not None
            ),
            "maximum_absolute_reflection_residual_fA": max(
                x["absolute_current_reflection_residual_fA"] for x in reflection
            ),
            "maximum_relative_reflection_field_error": max(
                x["relative_reflection_field_error"] for x in reflection
            ),
        },
        "profile_pairs": pairs,
        "voltage_parity": parity,
        "reflection": reflection,
        "mesh_checks": mesh_checks,
        "tolerance_checks": tolerance_checks,
        "curves": curves,
        "representative_charge_map": {
            "salt_mM": 100.0, "voltage_mV": 50.0, "nr": 41, "nz": 121,
            "description": "Dimensionless mobile charge of even_minus minus even_plus, with row index r and column index z.",
            "r_over_R": grid.r.tolist(), "z_over_L": grid.z.tolist(),
            "net_charge_difference": map_charge.tolist(),
        },
    }
    write_outputs(args.output_dir.resolve(), cases, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

