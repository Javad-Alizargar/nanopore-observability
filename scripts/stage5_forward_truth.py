"""Generate independent fine-grid CPC means at centered and shifted terminal commands."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import gettempdir

from build_stage3_bank import PoreLibrary
from forward_preflight import CURRENT_ABS_TOL_A, CURRENT_REL_TOL, SOURCE_URL, verify_repository
from refine_contrasts import solve_neutral_split, split_current
from terminal_forward import PoreCurve, get_config, hall_series_resistance, load_numeric
from verify_wall_units import sigma_to_wall_q

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STAGE2 = ROOT / "results" / "step02"
GRID = (61, 181)
TOLERANCE = 2.5e-11
TERMINAL_BALANCE_TOLERANCE_V = 1e-12
TRUTH_NAMES = ("fine_grid_nominal", "fine_grid_off_geometry")
RADII_NM = (5.0, 5.125)
ACCESS_MULTIPLIERS = (1.0, 1.125)
SALTS_MM = (10.0, 100.0, 1000.0)
FRACTIONS = (-0.60, -0.30, -0.15, 0.0, 0.15, 0.30, 0.60)
COMMANDS_MV = (-50.0, -25.0, -10.0, 0.0, 10.0, 25.0, 50.0)
OFFSET_MV = (-0.075, 0.0, 0.075)
SAMPLING_COMMANDS_MV = (0.0, 10.0, 25.0, 50.2)


@dataclass(frozen=True)
class Case:
    radius_nm: float
    salt_mM: float
    fraction: float
    command_mV: float
    pore_V: float
    access_ohm: float
    mean_sigma_C_m2: float
    stage: str
    offset_mV: float = 0
    pore_slope_S: float = 0


def worker_init(repo):
    sys.path.insert(0, str(repo / "src"))
    get_config(repo)


@lru_cache(maxsize=12)
def fixed_problem(repo, radius, salt):
    from pnp_da_pinn.grid import make_grid

    base = get_config(repo)
    geometry = replace(base.geometry, nr=GRID[0], nz=GRID[1], radius_nm=radius)
    config = replace(base, geometry=geometry, physics=replace(base.physics, bulk_concentration_mol_m3=salt))
    grid = make_grid(geometry)
    harmonic = np.cos(np.pi * grid.z[1:-1])
    return config, grid, (harmonic - harmonic[::-1]) / 2


def solve_at_pore_voltage(repo, case, pore_V):
    from pnp_da_pinn.conservative import ConservativePNP
    from pnp_da_pinn.sg_solver import bernoulli

    config, grid, harmonic = fixed_problem(repo, case.radius_nm, case.salt_mM)
    polygon = case.mean_sigma_C_m2 * (1 + case.fraction * harmonic)
    wall = sigma_to_wall_q(polygon, case.radius_nm * 1e-9, config.scales.permittivity_F_m, config.scales.thermal_voltage_V)
    expected_q = sigma_to_wall_q(case.mean_sigma_C_m2, case.radius_nm * 1e-9,
                                 config.scales.permittivity_F_m, config.scales.thermal_voltage_V)
    if np.any(wall >= 0) or abs(float(wall.mean()) - expected_q) > 1e-14:
        raise RuntimeError(f"Fixed-wall sign or mean invalid: {case}.")
    voltage = pore_V / config.scales.thermal_voltage_V
    problem = ConservativePNP(grid, config.scales.poisson_coupling, 0.0, wall)
    phi, cp, cm, residual, iterations, accepted = solve_neutral_split(problem, voltage, TOLERANCE, bernoulli)
    currents = split_current(phi, cp, cm, grid, config, voltage, bernoulli)
    current = float(np.mean(currents))
    peak = float(np.max(np.abs(currents)))
    span = float(np.ptp(currents))
    minimum_c = 1 + float(min(cp.min(), cm.min()))
    if (not np.all(np.isfinite(currents)) or not np.isfinite(residual) or residual >= accepted
            or not minimum_c > 0 or span > max(CURRENT_ABS_TOL_A, CURRENT_REL_TOL * peak)
            or (pore_V != 0 and np.sign(current) != np.sign(pore_V))):
        raise RuntimeError(f"PNP accuracy or conservation check failed: {case}, residual {residual:g}, span {span:g} A.")
    terminal_V = pore_V + case.access_ohm * current
    return {
        "stage": case.stage, "radius_nm": case.radius_nm, "salt_mM": case.salt_mM, "fraction": case.fraction,
        "reference_command_mV": case.command_mV, "electrode_offset_mV": case.offset_mV,
        "pore_bias_V": pore_V, "implicit_terminal_V": terminal_V,
        "voltage_balance_residual_V": terminal_V - (case.command_mV + case.offset_mV) / 1000,
        "ionic_current_A": current, "axial_current_range_A": span, "peak_axial_current_A": peak,
        "potential_correction": float(residual), "minimum_reduced_concentration": minimum_c,
        "iterations": iterations, "mean_wall_sigma_C_m2": case.mean_sigma_C_m2, "mean_wall_q": float(wall.mean()),
        "access_ohm": case.access_ohm, "pnps_in_terminal_root": 1,
    }


def run_case(arguments):
    repo, case = arguments
    if case.stage == "curve_knot":
        return solve_at_pore_voltage(repo, case, case.pore_V), []
    pore_V = case.pore_V
    iterations = []
    for _ in range(5):
        row = solve_at_pore_voltage(repo, case, pore_V)
        iterations.append(row)
        error = row["voltage_balance_residual_V"]
        if abs(error) < TERMINAL_BALANCE_TOLERANCE_V:
            row = {**row, "pnps_in_terminal_root": len(iterations)}
            return row, iterations[:-1]
        pore_V -= error / (1 + case.access_ohm * case.pore_slope_S)
    raise RuntimeError(f"Direct terminal root failed to meet voltage balance: {case}.")


def run_batch(pool, repo, cases, label):
    results, intermediate = [], []
    for i, (result, steps) in enumerate(pool.map(run_case, [(repo, case) for case in cases]), 1):
        results.append(result)
        intermediate.extend({**row, "stage": "direct_root_iteration"} for row in steps)
        if i % 18 == 0 or i == len(cases):
            print(f"{label}: {i}/{len(cases)} finished", flush=True)
    return results, intermediate


def curves_from_knots(knots):
    grouped = {}
    for row in knots:
        key = row["radius_nm"], row["salt_mM"], row["fraction"]
        pore, current = row["pore_bias_V"], row["ionic_current_A"]
        grouped.setdefault(key, []).append((pore, current))
        if pore > 0:
            reflected = key[0], key[1], -key[2]
            grouped.setdefault(reflected, []).append((-pore, -current))
    return {key: PoreCurve(*zip(*sorted(points))) for key, points in grouped.items()}


def terminal_at(curve, command, access, offset=0):
    point = curve.terminal(command / 1000, access, electrode_offset_V=offset / 1000)
    slope = float(curve.pore_current.derivative()(point["pore_bias_V"]))
    return point, slope, (slope / (1 + access * slope)) * 1e12


def holdout_cases(curves, access, sigma):
    samples = [
        (50.0, 0.60, 0.0), (50.0, -0.60, 0.0), (-50.0, 0.60, 0.0), (-50.0, -0.60, 0.0),
        (25.0, 0.30, 0.0), (-10.0, -0.15, 0.0), (50.0, 0.60, 0.075),
    ]
    holdouts = []
    for radius, salt, (command, fraction, offset) in product(RADII_NM, SALTS_MM, samples):
        resistance = access[radius, salt]
        point, slope, _ = terminal_at(curves[radius, salt, fraction], command, resistance, offset)
        holdouts.append(Case(radius, salt, fraction, command, point["pore_bias_V"], resistance, sigma,
                             "direct_terminal_holdout", offset, slope))
    return holdouts


def build_arrays(curves, access):
    shape = len(RADII_NM), len(FRACTIONS), len(SALTS_MM), len(COMMANDS_MV)
    mean, slope, balance = (np.empty(shape) for _ in range(3))
    shifted = np.empty((*shape, len(OFFSET_MV)))
    for ir, ia, isalt, iv in np.ndindex(shape):
        radius, fraction, salt, command = RADII_NM[ir], FRACTIONS[ia], SALTS_MM[isalt], COMMANDS_MV[iv]
        curve, resistance = curves[radius, salt, fraction], access[radius, salt]
        point, _, derivative = terminal_at(curve, command, resistance)
        mean[ir, ia, isalt, iv] = point["ionic_current_A"] * 1e15
        slope[ir, ia, isalt, iv] = derivative
        balance[ir, ia, isalt, iv] = point["voltage_balance_residual_V"]
        for io, offset in enumerate(OFFSET_MV):
            shifted[ir, ia, isalt, iv, io] = terminal_at(curve, command, resistance, offset)[0]["ionic_current_A"] * 1e15
    np.testing.assert_allclose(shifted[..., 1], mean, rtol=0, atol=1e-9)
    np.testing.assert_allclose(mean, -mean[:, ::-1, :, ::-1], rtol=0, atol=2e-7)
    if not np.all(np.diff(mean, axis=-1) > 0) or not np.all(slope > 0) or np.max(abs(balance)) > 3e-15:
        raise RuntimeError("Generated terminal curves failed order, slope, or circuit checks.")
    return mean, slope, shifted, balance


def checks_for(knots, holdouts, intermediate, curves, access, mean, slope, shifted, coarse):
    full = [*knots, *holdouts, *intermediate]
    holdout_pairs = {}
    for row in holdouts:
        r, s, a, v, e = (row[key] for key in ("radius_nm", "salt_mM", "fraction", "reference_command_mV", "electrode_offset_mV"))
        fitted = terminal_at(curves[r, s, a], v, access[r, s], e)[0]["ionic_current_A"] * 1e15
        direct = row["ionic_current_A"] * 1e15
        holdout_pairs[r, s, a, v, e] = (direct, fitted)
        row["curve_minus_direct_current_fA"] = fitted - direct

    reflection_errors, contrast_errors, contrasts = [], [], []
    for r, s, v in product(RADII_NM, SALTS_MM, (50.0, -50.0)):
        plus = holdout_pairs[r, s, 0.60, v, 0.0]
        minus = holdout_pairs[r, s, -0.60, v, 0.0]
        actual, estimate = plus[0] - minus[0], plus[1] - minus[1]
        if actual * estimate <= 0:
            raise RuntimeError("A direct terminal PNP mirror contrast changed sign.")
        reflection_errors.append(abs(plus[0] + holdout_pairs[r, s, -0.60, -v, 0.0][0]))
        contrast_errors.append(abs(estimate - actual))
        contrasts.append({"radius_nm": r, "salt_mM": s, "command_mV": v,
                          "direct_terminal_contrast_fA": actual, "interpolated_terminal_contrast_fA": estimate})

    current_error = max(abs(row["curve_minus_direct_current_fA"]) for row in holdouts)
    if current_error > 0.05 or max(contrast_errors) > 0.05 or max(reflection_errors) > 0.05:
        raise RuntimeError(f"Fine-grid terminal accuracy gate failed: mean {current_error:g}, mirror {max(contrast_errors):g}, reflection {max(reflection_errors):g} fA.")
    finer_mirror = mean[0, -1, :, -1] - mean[0, 0, :, -1]
    previous_mirror = coarse[-1, :, -1] - coarse[0, :, -1]
    if np.any(finer_mirror * previous_mirror <= 0):
        raise RuntimeError("The fine nominal Stage 5 sign disagrees with Stage 3.")
    linearized = mean[..., None] + slope[..., None] * np.array(OFFSET_MV)
    return {
        "new_pnp_solve_count": len(full), "curve_knot_pnp_solve_count": len(knots),
        "reflected_negative_pore_curve_knots": sum(row["pore_bias_V"] > 0 for row in knots),
        "independent_direct_terminal_target_count": len(holdouts),
        "independent_direct_terminal_pnp_solve_count": len(holdouts) + len(intermediate),
        "maximum_potential_correction": max(row["potential_correction"] for row in full),
        "minimum_reduced_concentration": min(row["minimum_reduced_concentration"] for row in full),
        "maximum_axial_current_range_A": max(row["axial_current_range_A"] for row in full),
        "maximum_direct_terminal_residual_V": max(abs(row["voltage_balance_residual_V"]) for row in holdouts),
        "maximum_held_out_current_error_fA": current_error,
        "maximum_held_out_mirror_contrast_error_fA": max(contrast_errors),
        "maximum_direct_signed_reflection_error_fA": max(reflection_errors),
        "maximum_offset_linearization_error_fA": float(np.max(np.abs(shifted - linearized))),
        "maximum_zero_command_current_fA": float(np.max(np.abs(mean[..., 3]))),
        "nominal_stage3_41x121_mirror_fA_by_salt": previous_mirror.tolist(),
        "nominal_stage5_61x181_mirror_fA_by_salt": finer_mirror.tolist(),
        "nominal_stage5_relative_change_by_salt": ((finer_mirror - previous_mirror) / previous_mirror).tolist(),
        "direct_terminal_mirrors": contrasts,
    }


def find_repository():
    for candidate in sorted(Path(gettempdir()).glob("cpc-nanopore-*")):
        if candidate.is_dir() and (candidate / ".git").exists():
            try:
                verify_repository(candidate)
            except (ValueError, OSError):
                continue
            return candidate
    raise RuntimeError("No clean pinned CPC source clone found under the temporary directory.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, help="Clean pinned CPC checkout")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    repo = args.repo or find_repository()
    revision = verify_repository(repo)
    pore_path = STAGE2 / "pore_iv_curves.csv"
    forward_path = STAGE2 / "terminal_forward.json"
    coarse_path = ROOT / "results" / "step03" / "profile_bank.npz"
    coarse_manifest_path = ROOT / "results" / "step03" / "profile_bank.json"
    inputs = [pore_path, forward_path, coarse_path, coarse_manifest_path]
    input_sha = {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in inputs}
    coarse_manifest = json.loads(coarse_manifest_path.read_text(encoding="utf-8"))
    if input_sha[coarse_path.relative_to(ROOT).as_posix()] != coarse_manifest["profile_bank_npz_sha256"]:
        raise RuntimeError("The Stage 3 refinement comparison bank does not match its manifest.")
    sigma_values = {row["mean_wall_sigma_C_m2"] for row in load_numeric(pore_path)}
    if len(sigma_values) != 1:
        raise RuntimeError("The fixed wall-charge mean was not constant in the Step 2 input.")
    sigma = sigma_values.pop()
    preflight = json.loads(forward_path.read_text(encoding="utf-8"))
    if preflight["revision"] != revision:
        raise RuntimeError("The Step 2 numerical bank was generated at a different CPC commit.")
    kappa = preflight["bulk_conductivity_model_S_m"]
    access = {(r, s): hall_series_resistance(r * 1e-9, kappa[str(s)], multiplier)
              for (r, multiplier), s in product(zip(RADII_NM, ACCESS_MULTIPLIERS), SALTS_MM)}
    coarse = PoreLibrary(load_numeric(pore_path))
    cases = []
    for radius, salt, a, command in product(RADII_NM, SALTS_MM, FRACTIONS, SAMPLING_COMMANDS_MV):
        resistance = access[radius, salt]
        pore_V = coarse.curve(salt, radius, a).terminal(command / 1000, resistance)["pore_bias_V"] if command else 0.0
        cases.append(Case(radius, salt, a, command, pore_V, resistance, sigma, "curve_knot"))

    print(f"Starting {len(cases)} independent 61×181 CPC curve knots with {args.workers} workers.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init, initargs=(repo,)) as pool:
        knots, _ = run_batch(pool, repo, cases, "Independent curve knots")
        curves = curves_from_knots(knots)
        holdouts, intermediate = run_batch(pool, repo, holdout_cases(curves, access, sigma), "Independent terminal roots")

    mean, slope, shifted, balance = build_arrays(curves, access)
    with np.load(coarse_path, allow_pickle=False) as bank:
        np.testing.assert_array_equal(bank["fraction"], FRACTIONS)
        np.testing.assert_array_equal(bank["salt_mM"], SALTS_MM)
        np.testing.assert_array_equal(bank["voltage_mV"], COMMANDS_MV)
        checks = checks_for(knots, holdouts, intermediate, curves, access, mean, slope, shifted, bank["mean_fA"][1, 1])

    out = ROOT / "results" / "step05"
    out.mkdir(exist_ok=True)
    npz = out / "forward_truth.npz"
    csv_path = out / "forward_truth.csv"
    origin = np.broadcast_to(np.array([
        "fine_pnp_reflected_pchip" if v < 0 else "fine_pnp_direct_equilibrium" if v == 0
        else "fine_pnp_direct_knots_pchip" for v in COMMANDS_MV]), mean.shape)
    np.savez_compressed(npz, truth_mean_fA=mean, truth_voltage_offset_fA_per_mV=slope,
                        truth_shifted_mean_fA=shifted, truth_name=np.array(TRUTH_NAMES), fraction=np.array(FRACTIONS),
                        amplitude_uC_m2=np.array(FRACTIONS) * sigma * 1e6, salt_mM=np.array(SALTS_MM),
                        voltage_mV=np.array(COMMANDS_MV), electrode_offset_mV=np.array(OFFSET_MV),
                        radius_nm=np.array(RADII_NM), access_multiplier=np.array(ACCESS_MULTIPLIERS),
                        evaluation_origin=origin, voltage_balance_residual_V=balance)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fields = [*knots[0], "curve_minus_direct_current_fA"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([*knots, *holdouts, *intermediate])

    metadata = {
        "source": {"url": SOURCE_URL, "revision": revision, "configuration": "configs/surface_wall_0p036mC.yaml"},
        "input_sha256": input_sha,
        "output_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in (npz, csv_path)},
        "truth_names": list(TRUTH_NAMES), "grid_cell_nodes_nr_nz": list(GRID),
        "sigma0_C_m2": sigma, "radius_nm": RADII_NM, "access_multiplier": ACCESS_MULTIPLIERS,
        "salt_mM": SALTS_MM, "fraction": FRACTIONS, "voltage_mV": COMMANDS_MV, "electrode_offset_mV": OFFSET_MV,
        "mean_axes": ["truth_name", "fraction", "salt_mM", "voltage_mV"],
        "shifted_mean_axes": ["truth_name", "fraction", "salt_mM", "voltage_mV", "electrode_offset_mV"],
        "wall_model": "Physical mean sigma0 is held constant at both radii, with the antisymmetrized first discrete axial cosine harmonic. The sign of the physical coefficient is reversed relative to fraction because sigma0 is negative.",
        "sampling": "Each signed fraction at both radii and all salts has direct 61×181 neutral-split CPC solves at zero and near positive center commands 10, 25 and 50.2 mV. A coarser Step 2 interpolation only supplies initial pore-voltage locations. The 50.2 mV guard covers all offset queries without extrapolation. Negative pore-voltage knots use axial reflection with simultaneous fraction sign reversal. The new pore currents use PCHIP and a bracketed Hall terminal solve at the requested commands. The shifted means re-evaluate that terminal curve at the stated command offsets, and are distinct from the local derivative approximation.",
        "direct_check": "The independent terminal checks run new fine-grid PNP evaluations inside the voltage-balance root at centered signed ±50 mV, selected interior commands, and +50 mV with +0.075 mV electrode offset. Every evaluation and holdout result is recorded in the CSV, with iteration evaluations separate from final roots. Positive and negative direct contrasts check reflection. No raw knot outside the sampled voltage range is used.",
        "dependency_scope": "These are independent finite-volume evaluations on a finer mesh and at a previously unsolved off-grid charged radius. The equations, charge family, reservoirs, conductivity model, and idealized access operator remain shared with the fitter. This is a numerical discretization and geometry challenge, with no independent device, resolved access region, or alternate transport mechanism.",
        "checks": checks,
    }
    (out / "forward_truth.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
