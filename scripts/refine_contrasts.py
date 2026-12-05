#!/usr/bin/env python3
"""Refine fixed-input wall-charge contrasts on independent radial and axial grids."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import sys

from check_fixed_mode import fixed_even_mode
from forward_preflight import (
    AMPLITUDE,
    CONFIG_PATH,
    CURRENT_ABS_TOL_A,
    CURRENT_REL_TOL,
    MAIN_TOLERANCE,
    MEAN_Q,
    SOURCE_URL,
    relative_field,
    shell_weights,
    verify_repository,
)

import numpy as np
import scipy
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator, gmres, splu


PROJECT = Path(__file__).resolve().parents[1]
STEP1 = PROJECT / "results" / "step01"
STEP2 = PROJECT / "results" / "step02"
MAIN_GRID = (41, 121)
RADIAL_GRID = (81, 121)
AXIAL_GRID = (41, 241)
JOINT_GRID = (81, 241)
FINE_GRID = (121, 361)
TIGHT_TOL = 2.5e-12
TIGHT_FALLBACK = 2.5e-11
KCL_LEVELS = (100.0, 1000.0)
MODES = ("odd", "fixed_even")


@dataclass(frozen=True)
class Condition:
    salt_mM: float
    bias_mV: float
    mode: str
    grid: tuple[int, int]
    amplitude_fraction: float = AMPLITUDE
    tolerance: float = MAIN_TOLERANCE


def case_list():
    coarse_to_joint = (RADIAL_GRID, AXIAL_GRID, JOINT_GRID)
    cases = [Condition(salt, 50.0, mode, grid) for salt, mode, grid in product(KCL_LEVELS, MODES, coarse_to_joint)]
    cases.extend(Condition(1000.0, 50.0, mode, FINE_GRID) for mode in MODES)
    cases.extend(Condition(salt, 50.0, mode, JOINT_GRID, tolerance=TIGHT_TOL) for salt, mode in product(KCL_LEVELS, MODES))
    cases.extend(Condition(1000.0, 50.0, mode, FINE_GRID, tolerance=TIGHT_TOL) for mode in MODES)
    cases.extend(Condition(1000.0, 25.0, "odd", grid) for grid in coarse_to_joint)
    cases.append(Condition(1000.0, -50.0, "odd", JOINT_GRID, tolerance=TIGHT_TOL))
    cases.extend(Condition(salt, 50.0, "odd", JOINT_GRID, a, TIGHT_TOL) for salt, a in product(KCL_LEVELS, (0.30, 0.15, 0.075)))
    return cases


def mode_values(mode, z):
    if mode == "fixed_even":
        return fixed_even_mode(z)
    raw = np.cos(np.pi * z)
    return (raw - raw[::-1]) / 2


def bernoulli_derivative(delta):
    small = np.abs(delta) < 0.02
    x, y = delta[small], delta[~small]
    value = np.empty_like(delta)
    value[small] = -0.5 + x / 6 - x**3 / 180 + x**5 / 5040
    em = np.expm1(y)
    value[~small] = (em - y * np.exp(y)) / em**2
    return value


def solve_neutral_split(problem, voltage, tolerance, bernoulli):
    """Retain the stock PNP discrete equations with neutral backgrounds split out.

    Write psi = v(1-z/L) + perturbation and c_s = 1 + deviation_s.
    The sum of weighted neutral voltage increments is zero on each free
    control volume. B(-delta)-B(delta)=delta exactly, giving the deviation
    equation without subtraction of O(1) ion concentrations or voltages.
    The supplied problem must have zero reservoir potential, so its load
    represents only wall charge. Add the neutral voltage back in face fluxes.
    """
    free, row, col = problem.free, problem.row, problem.col
    n, grid, beta = problem.n, problem.grid, problem.beta
    if problem.left != 0:
        raise ValueError("Neutral-split problem load requires zero reservoir potential.")
    axial_stride = col % grid.z.size - row % grid.z.size
    base_edge = -voltage * axial_stride * grid.dz
    screen = np.zeros(n)
    screen[free] = 2 * beta
    pressure = splu((problem.poisson_matrix + diags(screen)).tocsc())
    operator_shape = (len(free), len(free))

    def lift(value):
        full = np.zeros(n)
        full[free] = value
        return full

    precondition = LinearOperator(
        operator_shape, lambda rhs: pressure.solve(problem.poisson_matrix @ lift(rhs))[free], dtype=float
    )
    x = np.zeros(len(free))
    best = None
    for iteration in range(9):
        phi = lift(x)
        edge = phi[col] - phi[row]
        concentrations, factors = [], []
        for sign in (1, -1):
            delta = sign * (edge + base_edge)
            factor = splu(problem.matrix(bernoulli(delta), bernoulli(-delta)).tocsc())
            y = factor.solve(np.bincount(row, weights=problem.weight * sign * edge, minlength=n))
            coefficient = problem.weight * (bernoulli_derivative(delta) * (y[row] - y[col]) - 1.0 - y[col])
            factors.append((sign, factor, coefficient))
            concentrations.append(y)
        charge = concentrations[0][free] - concentrations[1][free]
        target = problem.poisson_lu.solve(problem.load.ravel() + beta * lift(charge))[free]
        residual = target - x
        error = float(np.max(np.abs(residual)))
        state = (phi.reshape(grid.shape), *(y.reshape(grid.shape) for y in concentrations), error, iteration)
        if best is None or error < best[3]:
            best = state
        if error < tolerance:
            return (*state, tolerance)

        def minus_jacobian(update):
            dphi = lift(update)
            d_edge = dphi[col] - dphi[row]
            d_ions = [
                factor.solve(-np.bincount(row, weights=sign * coefficient * d_edge, minlength=n))
                for sign, factor, coefficient in factors
            ]
            d_charge = d_ions[0][free] - d_ions[1][free]
            return update - problem.poisson_lu.solve(beta * lift(d_charge))[free]

        update, status = gmres(
            LinearOperator(operator_shape, minus_jacobian, dtype=float), residual,
            M=precondition, rtol=1e-8, atol=1e-14, restart=30, maxiter=6,
        )
        if status != 0:
            if tolerance == TIGHT_TOL and best[3] < TIGHT_FALLBACK:
                break
            raise RuntimeError(f"Neutral-split linear step did not converge, GMRES code {status}.")
        x += update
    if tolerance == TIGHT_TOL and best[3] < TIGHT_FALLBACK:
        return (*best, TIGHT_FALLBACK)
    raise RuntimeError(f"Neutral-split potential correction {best[3]:.3g} did not reach tolerance {tolerance:.3g}.")


def split_current(psi_perturbation, cation_deviation, anion_deviation, grid, config, voltage, bernoulli):
    from pnp_da_pinn.baseline import current_scale_A
    from pnp_da_pinn.sg_solver import annular_control_volume_weights

    drop = np.diff(psi_perturbation, axis=1) - voltage * grid.dz

    def flux(u, delta):
        return (-delta + bernoulli(delta) * u[:, :-1] - bernoulli(-delta) * u[:, 1:]) / grid.dz

    dp, dm = config.physics.diffusion_cation_m2_s, config.physics.diffusion_anion_m2_s
    weighted = annular_control_volume_weights(grid)[:, None]
    return 2 * np.pi * np.sum((dp * flux(cation_deviation, drop) - dm * flux(anion_deviation, -drop)) * weighted, axis=0) * current_scale_A(config) / ((dp + dm) / 2)


def result_row(case, current_plus, current_minus, shell_l2, residual, conservation, source, iterations, accepted_tolerance=None):
    delta = (current_plus - current_minus) * 1e15
    return {
        "salt_mM": case.salt_mM,
        "bias_mV": case.bias_mV,
        "mode": case.mode,
        "amplitude_fraction": case.amplitude_fraction,
        "nr": case.grid[0],
        "nz": case.grid[1],
        "nominal_tolerance": case.tolerance,
        "accepted_tolerance": accepted_tolerance if accepted_tolerance is not None else case.tolerance,
        "nominal_tolerance_met": residual < case.tolerance,
        "current_plus_A": current_plus,
        "current_minus_A": current_minus,
        "signed_contrast_fA": delta,
        "absolute_contrast_fA": abs(delta),
        "relative_shell_l2": shell_l2,
        "peak_relative_axial_current_range": conservation,
        "max_solver_residual": residual,
        "central_derivative_fA_per_amplitude": delta / (2 * case.amplitude_fraction) if case.mode == "odd" else None,
        "max_iterations": iterations,
        "source": source,
    }


def solve_pair(repo, case):
    from pnp_da_pinn.config import load_config
    from pnp_da_pinn.conservative import ConservativePNP
    from pnp_da_pinn.grid import make_grid
    from pnp_da_pinn.scales import voltage_to_psi
    from pnp_da_pinn.sg_solver import bernoulli

    base = load_config(repo / CONFIG_PATH)
    geometry = replace(base.geometry, nr=case.grid[0], nz=case.grid[1])
    physics = replace(base.physics, bulk_concentration_mol_m3=case.salt_mM, applied_voltage_V=case.bias_mV / 1000)
    config = replace(base, geometry=geometry, physics=physics)
    grid = make_grid(geometry)
    h = mode_values(case.mode, grid.z[1:-1])
    if abs(float(h.mean())) > 1e-14:
        raise ValueError(f"Expected the fixed mode to have zero discrete mean for {case}.")
    currents = []
    relative_ranges = []
    residuals = []
    fields = []
    iterations = []
    accepted_tolerances = []
    for sign in (1, -1):
        profile = MEAN_Q * (1 + sign * case.amplitude_fraction * h)
        if np.any(profile >= 0) or abs(float(profile.mean()) - MEAN_Q) > 1e-14:
            raise ValueError(f"Wall-mean or sign check failed for {case}.")
        left_psi = voltage_to_psi(config.physics.applied_voltage_V, config.scales)
        problem = ConservativePNP(grid, config.scales.poisson_coupling, 0.0, profile)
        psi, cp, cm, residual, iteration, accepted_tolerance = solve_neutral_split(problem, left_psi, case.tolerance, bernoulli)
        current = split_current(psi, cp, cm, grid, config, left_psi, bernoulli)
        scale = float(np.max(np.abs(current)))
        current_range = float(np.ptp(current))
        if (
            residual >= accepted_tolerance or not np.all(np.isfinite(cp)) or not np.all(np.isfinite(cm))
            or np.any(cp <= -1) or np.any(cm <= -1)
            or not np.all(np.isfinite(current)) or scale <= 0
            or current_range > max(CURRENT_ABS_TOL_A, CURRENT_REL_TOL * scale)
            or np.sign(np.mean(current)) != np.sign(case.bias_mV)
        ):
            raise RuntimeError(f"Solver, conservation or current-sign check failed for {case}, profile sign {sign:+d}.")
        currents.append(float(np.mean(current)))
        relative_ranges.append(current_range / scale)
        residuals.append(residual)
        fields.append((cp - cm)[:, 1:-1])
        iterations.append(iteration)
        accepted_tolerances.append(accepted_tolerance)
    weighted_l2 = relative_field(fields[1], fields[0], shell_weights(grid)[:, None])
    return result_row(case, *currents, weighted_l2, max(residuals), max(relative_ranges), "step02_neutral_split", max(iterations), max(accepted_tolerances))


def conditions_from_step1(path, revision):
    forward_path, fixed_path = path / "forward_preflight.json", path / "fixed_mode_control.json"
    forward, fixed = (json.loads(p.read_text(encoding="utf-8")) for p in (forward_path, fixed_path))
    if any(record["source"]["revision"] != revision for record in (forward, fixed)):
        raise ValueError("Cached Step 1 baselines belong to a different reference commit.")
    source_rows = {}
    for row in forward["profile_pairs"]:
        if row["pair"] == "odd_mirror" and row["salt_mM"] in KCL_LEVELS and row["voltage_mV"] in (25.0, 50.0):
            if row["study"] not in ("main", "mesh_check"):
                continue
            key = (row["study"], row["salt_mM"], row["voltage_mV"], row["nr"], row["nz"])
            source_rows[key] = row
    cases = {}
    csv_path = path / "forward_preflight.csv"
    with csv_path.open(encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            if row["profile"] not in ("odd_plus", "odd_minus"):
                continue
            key = row["study"], float(row["salt_mM"]), float(row["voltage_mV"]), int(row["nr"]), int(row["nz"])
            if key in source_rows:
                cases.setdefault(key, {})[row["profile"]] = row
    results = []
    for key, pair in cases.items():
        _, salt, bias, nr, nz = key
        if (nr, nz) not in (MAIN_GRID, (61, 181)) or (bias == 25.0 and salt != 1000.0):
            continue
        profiles = [pair[p] for p in ("odd_plus", "odd_minus")]
        result = result_row(
            Condition(salt, bias, "odd", (nr, nz)),
            float(profiles[0]["current_A"]), float(profiles[1]["current_A"]),
            source_rows[key]["relative_volume_charge_difference"],
            max(float(p["residual_inf"]) for p in profiles), max(float(p["axial_current_range_rel"]) for p in profiles),
            "step01_forward_pilot", max(int(p["iterations"]) for p in profiles),
        )
        if abs(result["signed_contrast_fA"] - source_rows[key]["current_difference_fA"]) > 1e-10:
            raise ValueError(f"Cached odd contrast does not agree with its original current rows at {key}.")
        results.append(result)
    for row in fixed["records"]:
        grid = (row["nr"], row["nz"])
        if row["salt_mM"] not in KCL_LEVELS or grid not in (MAIN_GRID, (61, 181)):
            continue
        plus, minus = (row["profiles"][p] for p in ("plus", "minus"))
        result = result_row(
            Condition(row["salt_mM"], row["voltage_mV"], "fixed_even", grid),
            plus["mean_current_A"], minus["mean_current_A"], row["relative_volume_charge_difference"],
            max(plus["solver_residual_inf"], minus["solver_residual_inf"]),
            max(plus["relative_axial_current_range"], minus["relative_axial_current_range"]),
            "step01_fixed_even_control", max(plus["iterations"], minus["iterations"]),
        )
        if abs(result["signed_contrast_fA"] - row["signed_current_contrast_fA"]) > 1e-10:
            raise ValueError(f"Cached fixed-even contrast does not agree with its original current rows at {grid}.")
        results.append(result)
    return results, {p.name: sha256(p.read_bytes()).hexdigest() for p in (forward_path, fixed_path, csv_path)}


def row_condition(row):
    return Condition(row["salt_mM"], row["bias_mV"], row["mode"], (row["nr"], row["nz"]), row["amplitude_fraction"], row["nominal_tolerance"])


def comparison(label, old, new):
    a, b = old["signed_contrast_fA"], new["signed_contrast_fA"]
    shift = abs(b - a)
    largest = max(abs(a), abs(b))
    return {
        "kind": label, "salt_mM": new["salt_mM"], "bias_mV": new["bias_mV"], "mode": new["mode"],
        "old_grid": [old["nr"], old["nz"]], "new_grid": [new["nr"], new["nz"]],
        "old_nominal_tolerance": old["nominal_tolerance"], "new_nominal_tolerance": new["nominal_tolerance"],
        "old_accepted_tolerance": old["accepted_tolerance"], "new_accepted_tolerance": new["accepted_tolerance"],
        "old_contrast_fA": a, "new_contrast_fA": b,
        "signed_contrast_change_fA": b - a, "absolute_contrast_change_fA": shift,
        "relative_contrast_change": shift / largest if largest else None,
        "contrast_sign_retained": a * b > 0,
        "max_individual_current_shift_fA": max(abs(new[key] - old[key]) for key in ("current_plus_A", "current_minus_A")) * 1e15,
        "relative_shell_l2_change": new["relative_shell_l2"] - old["relative_shell_l2"],
    }


def summarize(rows):
    by_case = {row_condition(row): row for row in rows}
    if len(by_case) != len(rows):
        raise ValueError("Refinement cases are not unique.")
    comparisons, metrics, ladders = [], [], []
    cases = [*product(KCL_LEVELS, (50.0,), MODES), (1000.0, 25.0, "odd")]
    for salt, bias, mode in cases:
        key = Condition(salt, bias, mode, MAIN_GRID)
        base, radial, axial, joint = (by_case[replace(key, grid=grid)] for grid in (MAIN_GRID, RADIAL_GRID, AXIAL_GRID, JOINT_GRID))
        group = [
            comparison("radial_only_from_base", base, radial), comparison("axial_only_from_base", base, axial),
            comparison("joint_from_base", base, joint), comparison("axial_only_after_radial", radial, joint),
            comparison("radial_only_after_axial", axial, joint),
        ]
        relevant = group[3:5]
        endpoint = joint
        if bias == 50.0:
            tight = by_case[replace(key, grid=JOINT_GRID, tolerance=TIGHT_TOL)]
            group.append(comparison("joint_tolerance", joint, tight))
            relevant.append(group[-1])
            if salt == 1000.0:
                fine = by_case[replace(key, grid=FINE_GRID)]
                fine_tight = by_case[replace(key, grid=FINE_GRID, tolerance=TIGHT_TOL)]
                group.extend((comparison("finer_joint_mesh", joint, fine), comparison("finer_tolerance", fine, fine_tight)))
                relevant.extend(group[-2:])
                endpoint = fine_tight
        max_change = max(x["absolute_contrast_change_fA"] for x in relevant)
        stable = all(x["contrast_sign_retained"] for x in group)
        ratio = endpoint["absolute_contrast_fA"] / max_change if max_change > 0 else None
        contrasts = [r["signed_contrast_fA"] for r in (base, radial, axial, joint)]
        metrics.append({
            "salt_mM": salt, "bias_mV": bias, "mode": mode,
            "endpoint_grid": [endpoint["nr"], endpoint["nz"]], "endpoint_tolerance": endpoint["nominal_tolerance"],
            "endpoint_accepted_tolerance": endpoint["accepted_tolerance"],
            "endpoint_nominal_tolerance_met": endpoint["nominal_tolerance_met"],
            "endpoint_contrast_fA": endpoint["signed_contrast_fA"], "max_recent_change_fA": max_change,
            "contrast_over_observed_recent_change": ratio, "all_contrast_signs_retained": stable,
            "passes_practical_10x_gate": stable and ratio is not None and ratio >= 10,
            "observed_2x2_interaction_fA": contrasts[3] - contrasts[1] - contrasts[2] + contrasts[0],
            "tight_tolerance_checked": bias == 50.0,
        })
        comparisons.extend(group)
    for salt in KCL_LEVELS:
        key = Condition(salt, 50.0, "odd", JOINT_GRID, tolerance=TIGHT_TOL)
        values = [by_case[replace(key, amplitude_fraction=a)] for a in (0.6, 0.3, 0.15, 0.075)]
        last_two = values[-2:]
        derivatives = [r["central_derivative_fA_per_amplitude"] for r in last_two]
        ladders.append({
            "salt_mM": salt, "bias_mV": 50.0, "mode": "odd", "grid": list(JOINT_GRID), "nominal_tolerance": TIGHT_TOL,
            "values": [{k: r[k] for k in ("amplitude_fraction", "signed_contrast_fA", "central_derivative_fA_per_amplitude")} for r in values],
            "last_halving_relative_change": abs(derivatives[1] - derivatives[0]) / abs(derivatives[1]),
        })
    a = by_case[Condition(1000.0, 50.0, "odd", JOINT_GRID, tolerance=TIGHT_TOL)]
    b = by_case[Condition(1000.0, -50.0, "odd", JOINT_GRID, tolerance=TIGHT_TOL)]
    closure = max(abs(a["current_plus_A"] + b["current_minus_A"]), abs(a["current_minus_A"] + b["current_plus_A"])) * 1e15
    return comparisons, metrics, ladders, {
        "salt_mM": 1000.0, "grid": list(JOINT_GRID), "absolute_bias_mV": 50.0,
        "max_current_reflection_closure_fA": closure,
        "contrast_difference_between_polarities_fA": a["signed_contrast_fA"] - b["signed_contrast_fA"],
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--step1-dir", default=STEP1, type=Path)
    parser.add_argument("--output-dir", default=STEP2, type=Path)
    parser.add_argument("--jobs", default=3, type=int)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    repo = args.repo.resolve()
    revision = verify_repository(repo)
    sys.path.insert(0, str(repo / "src"))
    references, input_hashes = conditions_from_step1(args.step1_dir, revision)
    tasks = case_list()
    overlap_tasks = [Condition(1000.0, 50.0, mode, MAIN_GRID) for mode in MODES]
    completed = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        total = tasks + overlap_tasks
        for i, row in enumerate(pool.map(solve_pair, [repo] * len(total), total), start=1):
            completed.append(row)
            print(f"{i}/{len(total)} {row['mode']} {row['salt_mM']:g} mM {row['bias_mV']:+g} mV {row['nr']}x{row['nz']} {row['signed_contrast_fA']:+.8g} fA", flush=True)
    verify_repository(repo)
    baseline = {row_condition(row): row for row in references}
    overlapping = completed[len(tasks):]
    overlap = [comparison("stock_vs_neutral_split", baseline[row_condition(row)], row) for row in overlapping]
    for item in overlap:
        if not item["contrast_sign_retained"] or item["absolute_contrast_change_fA"] > 2e-5 or item["max_individual_current_shift_fA"] > 2e-4:
            raise RuntimeError(f"Agreement with the reproducible stock control was not achieved: {item}.")
    completed = completed[:len(tasks)]
    rows = sorted(references + completed, key=lambda r: (r["salt_mM"], r["bias_mV"], r["mode"], r["nr"], r["nz"], -r["amplitude_fraction"], -r["nominal_tolerance"]))
    comparisons, metrics, ladders, reflection = summarize(rows)
    report = {
        "source": {"url": SOURCE_URL, "revision": revision, "configuration": CONFIG_PATH.as_posix(), "step1_input_sha256": input_hashes},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.system(), "workers": args.jobs},
        "setting": {
            "radius_nm": 5.0, "length_nm": 30.0, "temperature_K": 298.15,
            "baths": "Equal 1:1 KCl concentrations, left bias, right potential reference zero.",
            "wall_definition": "q_plus/minus = -0.01(1 ± a h(z/L)); h_odd=cos(πz/L) analytically, enforced antisymmetric to roundoff; h_even=[cos(2πz/L)−cos(4πz/L)]/2 fixed on all grids. Both modes have zero area-weighted mean on the cylinder.",
            "contrast": "Mean cross-section axial I for q_plus minus that for q_minus, in fA. Shell L2 uses annular areas clipped to r/R>=0.8 and active axial interior nodes, normalized by q_plus field L2.",
            "neutral_split": "The same Scharfetter–Gummel ion and cylindrical Poisson matrices are evaluated without the neutral concentrations and the exactly linear voltage background. The discrete linear voltage field has zero interior divergence. Subtracting it and c=1 algebraically avoids cancellation at small wall loads and fine grids. Species LU factorizations are reused inside each exact Newton Jacobian action. The stock path was stopped during the finest-grid run after failing to make practical progress.",
            "tolerance": "Stopping tolerance is the infinity norm of the preconditioned potential fixed-point correction. At the stricter 2.5e−12 setting, a solve that can only establish a correction below 2.5e−11 is tagged as a fallback with the requested and accepted tolerances. These are iteration diagnostics, not discretization bounds.",
            "numerical_gate": "Exploratory resolution rule: stable sign and |finest tested contrast| >= 10 times the maximum observed recent change after independent r, z, finer-joint, and available tolerance checks. This is an observed numerical diagnostic, not a certified continuum bound or device noise threshold.",
            "central_difference": "(I(+a)-I(-a))/(2a), holding the nominal mean q and other conditions fixed, where a is the dimensionless fraction multiplying the prescribed mode. Convergence across a is reported separately from spatial refinement.",
        },
        "new_verified_paired_conditions": len(completed), "new_verified_solves": 2 * len(completed), "reused_step1_paired_conditions": len(references),
        "stock_overlap_solve_count": 2 * len(overlapping), "stock_overlap_checks": overlap,
        "maximum_new_relative_axial_current_range": max(r["peak_relative_axial_current_range"] for r in completed),
        "maximum_new_solver_residual": max(r["max_solver_residual"] for r in completed),
        "rows": rows, "comparisons": comparisons, "resolution_summary": metrics,
        "odd_amplitude_ladders": ladders, "reflected_polarity_check": reflection,
    }
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = (out / ("contrast_refinement." + ext) for ext in ("csv", "json"))
    csv_tmp, json_tmp = (p.with_suffix(p.suffix + ".tmp") for p in (csv_path, json_path))
    with csv_tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    csv_tmp.replace(csv_path)
    json_tmp.replace(json_path)
    print(f"Verified {2 * len(completed)} new forward solves and reused {len(references)} paired conditions.")
    for row in metrics:
        print(f"{row['salt_mM']:g} mM {row['bias_mV']:+g} mV {row['mode']}: {row['endpoint_contrast_fA']:+.8g} fA, ratio {row['contrast_over_observed_recent_change']:.4g}, stable sign={row['all_contrast_signs_retained']}")


if __name__ == "__main__":
    main()
