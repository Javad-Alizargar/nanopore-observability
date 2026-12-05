#!/usr/bin/env python3
"""Check mesh sensitivity with one identical continuum wall-charge mode."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
import sys

from forward_preflight import (
    AMPLITUDE,
    CHECK_GRID,
    CONFIG_PATH,
    CURRENT_ABS_TOL_A,
    CURRENT_REL_TOL,
    MAIN_GRIDS,
    MAIN_TOLERANCE,
    MEAN_Q,
    SALTS_MM,
    SHELL_R_MIN,
    SOURCE_URL,
    relative_field,
    shell_weights,
    verify_repository,
)

import numpy as np
import scipy


GRIDS = (*MAIN_GRIDS, CHECK_GRID)
VOLTAGE_MV = 50.0


def fixed_even_mode(u):
    """An even mode with zero integral and endpoints, without grid recentering."""
    return (np.cos(2 * np.pi * u) - np.cos(4 * np.pi * u)) / 2


def solve_pair(repo, condition):
    from pnp_da_pinn.config import load_config
    from pnp_da_pinn.conservative import ConservativePNP, physical_current
    from pnp_da_pinn.grid import make_grid
    from pnp_da_pinn.scales import voltage_to_psi

    (nr, nz), salt = condition
    base = load_config(repo / CONFIG_PATH)
    geometry = replace(base.geometry, nr=nr, nz=nz)
    physics = replace(
        base.physics,
        bulk_concentration_mol_m3=salt,
        applied_voltage_V=VOLTAGE_MV / 1000,
    )
    config = replace(base, geometry=geometry, physics=physics)
    grid = make_grid(geometry)
    wall_z = grid.z[1:-1]
    h = fixed_even_mode(wall_z)
    endpoints = fixed_even_mode(grid.z[[0, -1]])
    mode_mean = float(h.mean())
    mode_reflection_error = float(np.max(np.abs(h - h[::-1])))
    if abs(mode_mean) > 1e-14 or np.any(endpoints != 0) or mode_reflection_error > 1e-14:
        raise RuntimeError(f"Mode quadrature/parity verification failed on the {nr}×{nz} grid.")

    initial_wall_profiles = {
        "plus": MEAN_Q * (1 + AMPLITUDE * h),
        "minus": MEAN_Q * (1 - AMPLITUDE * h),
    }
    summaries = {}
    fields = {}
    for name, profile in initial_wall_profiles.items():
        mean_q = float(profile.mean())
        if not np.all(profile < 0) or abs(mean_q - MEAN_Q) > 1e-14:
            raise RuntimeError(f"Profile {name} violates sign or mean in {condition}.")
        left = voltage_to_psi(physics.applied_voltage_V, config.scales)
        problem = ConservativePNP(grid, config.scales.poisson_coupling, left, profile)
        sol = problem.solve(tolerance=MAIN_TOLERANCE)
        i_axial = physical_current(sol, grid, config)
        i_max = float(np.max(np.abs(i_axial)))
        i_range = float(np.ptp(i_axial))
        if (
            not sol.converged
            or not np.all(np.isfinite(i_axial))
            or i_max <= 0
            or i_range > max(CURRENT_ABS_TOL_A, CURRENT_REL_TOL * i_max)
        ):
            raise RuntimeError(
                f"Forward verification failed for {condition}, {name}: "
                f"residual={sol.residual:.3e}, axial current range={i_range:.3e} A."
            )
        fields[name] = sol.c_plus - sol.c_minus
        summaries[name] = {
            "mean_wall_q": mean_q,
            "minimum_wall_q": float(profile.min()),
            "maximum_wall_q": float(profile.max()),
            "mean_current_A": float(np.mean(i_axial)),
            "relative_axial_current_range": i_range / i_max,
            "solver_residual_inf": float(sol.residual),
            "iterations": int(sol.iterations),
            "minimum_cation": float(sol.c_plus.min()),
            "minimum_anion": float(sol.c_minus.min()),
        }
    shell = shell_weights(grid)
    if not np.isclose(shell.sum(), (1 - SHELL_R_MIN**2) / 2, atol=1e-13, rtol=0):
        raise RuntimeError(f"Shell quadrature does not integrate a constant for {condition}.")
    first, second = fields["plus"][:, 1:-1], fields["minus"][:, 1:-1]
    contrast = summaries["plus"]["mean_current_A"] - summaries["minus"]["mean_current_A"]
    return {
        "nr": nr, "nz": nz, "salt_mM": salt, "voltage_mV": VOLTAGE_MV,
        "mode_active_node_mean": mode_mean,
        "mode_reflection_error_inf": mode_reflection_error,
        "profiles": summaries,
        "signed_current_contrast_fA": contrast * 1e15,
        "absolute_current_contrast_fA": abs(contrast) * 1e15,
        "current_contrast_sign": int(np.sign(contrast)),
        "relative_volume_charge_difference": relative_field(second, first, shell[:, None]),
    }


def describe_mesh_steps(records):
    by_id = {(x["nr"], x["nz"], x["salt_mM"]): x for x in records}
    diagnostics = []
    for old_grid, new_grid in zip(GRIDS, GRIDS[1:]):
        for salt in SALTS_MM:
            old = by_id[(*old_grid, salt)]
            new = by_id[(*new_grid, salt)]
            a, b = old["signed_current_contrast_fA"], new["signed_current_contrast_fA"]
            diagnostics.append({
                "old_grid": list(old_grid), "new_grid": list(new_grid), "salt_mM": salt,
                "old_signed_current_contrast_fA": a,
                "new_signed_current_contrast_fA": b,
                "absolute_current_contrast_change_fA": abs(b - a),
                "relative_current_contrast_change": abs(b - a) / max(abs(a), abs(b))
                if a or b else None,
                "current_contrast_sign_preserved": old["current_contrast_sign"] == new["current_contrast_sign"],
                "absolute_relative_volume_charge_difference_change": abs(
                    old["relative_volume_charge_difference"] - new["relative_volume_charge_difference"]
                ),
            })
    return diagnostics


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "step01" / "fixed_mode_control.json",
    )
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    repo = args.repo.resolve()
    try:
        revision = verify_repository(repo)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    sys.path.insert(0, str(repo / "src"))
    conditions = list(product(GRIDS, SALTS_MM))
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        records = list(workers.map(solve_pair, [repo] * len(conditions), conditions))
    verify_repository(repo)
    comparisons = describe_mesh_steps(records)
    report = {
        "source": {"url": SOURCE_URL, "revision": revision, "configuration": CONFIG_PATH.as_posix()},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "platform": platform.system()},
        "mode": "h(u)=[cos(2πu)−cos(4πu)]/2, where u=z/L. No mesh-specific recentering.",
        "mean_explanation": (
            "The continuum mean vanishes on [0,1]. On an equally spaced active axial grid, "
            "the sums of each cosine over interior nodes are both −1 for these frequencies "
            "and meshes, so their difference has zero mean to roundoff."
        ),
        "wall_charge": "q±=q0(1±0.6h). Here q0=-0.01 is the dimensionless wall boundary load.",
        "geometry": "5 nm radius, 30 nm length, equal 1:1 KCl baths, +50 mV left bias.",
        "near_wall_relative_l2": (
            f"Annular shell clipped to r/R≥{SHELL_R_MIN}, excluding reservoir nodes, "
            "L2 of minus minus plus divided by the L2 norm of plus."
        ),
        "current_contrast": "Mean axial terminal current of plus minus that of minus, in fA.",
        "solver_tolerance": MAIN_TOLERANCE,
        "verified_solves": 2 * len(records),
        "records": records,
        "mesh_comparisons": comparisons,
        "limits": (
            "This fixed continuum mode checks profile-sampling confounding for one shape. "
            "It does not certify continuum accuracy, the mesh behavior of a different mode, "
            "measurement precision, or inverse detectability."
        ),
    }
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(out)
    print(f"Verified {report['verified_solves']} fixed-mode solves.")
    for row in comparisons:
        print(
            f"{row['salt_mM']:g} mM {tuple(row['old_grid'])}->{tuple(row['new_grid'])}: "
            f"contrast={row['new_signed_current_contrast_fA']:.8f} fA, "
            f"relative shift={row['relative_current_contrast_change']:.3%}"
        )


if __name__ == "__main__":
    main()

