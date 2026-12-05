"""Independent cross-section-averaged axial finite-volume PNP transport."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, gmres


ROOT = Path(__file__).resolve().parents[1]
GRIDS = (61, 121, 241)
TRUTH_NAMES = ("reduced_axial_nominal", "reduced_axial_off_geometry")
RADII_NM = (5.0, 5.125)
ACCESS_MULTIPLIERS = (1.0, 1.125)
SALTS_MM = (10.0, 100.0, 1000.0)
FRACTIONS = (-0.60, -0.30, -0.15, 0.0, 0.15, 0.30, 0.60)
COMMANDS_MV = (-50.0, -25.0, -10.0, 0.0, 10.0, 25.0, 50.0)
OFFSETS_MV = (-0.075, 0.0, 0.075)
SPECIES_NAMES = ("cation", "anion")

# Shared scalar physical inputs; the solver imports no CPC implementations.
LENGTH_M = 30e-9
TEMPERATURE_K = 298.15
PERMITTIVITY_F_M = 78.5 * 8.8541878128e-12
FARADAY = 96485.33212
GAS_CONSTANT = 8.314462618
THERMAL_V = GAS_CONSTANT * TEMPERATURE_K / FARADAY
VALENCE = np.array([1.0, -1.0])
DIFFUSIVITY_M2_S = np.array([1.96e-9, 2.03e-9])
POISSON_TOLERANCE = 3e-9
TERMINAL_TOLERANCE_V = 3e-15


def exponential_mean_and_derivative(delta):
    """Evaluate expm1(x)/x and its derivative without subtracting near zero."""
    small = np.abs(delta) < 0.02
    x, y = delta[small], delta[~small]
    value, derivative = np.empty_like(delta), np.empty_like(delta)
    value[small] = 1 + x * (0.5 + x * (1 / 6 + x * (1 / 24 + x * (1 / 120 + x / 720))))
    derivative[small] = 0.5 + x * (1 / 3 + x * (1 / 8 + x * (1 / 30 + x * (1 / 144 + x / 840))))
    numerator = np.expm1(y)
    value[~small] = numerator / y
    derivative[~small] = (y * np.exp(y) - numerator) / y**2
    return value, derivative


@dataclass
class TransportState:
    concentration: np.ndarray
    resistance: np.ndarray
    resistance_total: np.ndarray
    normalized_cumulative: np.ndarray
    resistance_delta_derivative: np.ndarray
    left_difference: np.ndarray
    inverse_exp: np.ndarray
    dimensionless_flux: np.ndarray


@dataclass
class PoreResult:
    species_current_A: np.ndarray
    state: TransportState
    poisson_residual: float
    iterations: int


class AxialPNP:
    """Finite-volume Poisson coupled to analytically eliminated SG concentrations."""

    def __init__(self, n, radius_nm, salt_mM, access_multiplier, sigma):
        radius = radius_nm * 1e-9
        self.n = n
        self.cell_width = 1 / n
        x = np.arange(n, dtype=float) / n + self.cell_width / 2
        self.left_basis = np.r_[1.0, 1 - x, 0.0]
        self.face_distance = np.full(n + 1, self.cell_width)
        self.face_distance[[0, -1]] *= 0.5
        harmonic = np.cos(np.pi * x) * np.sinc(self.cell_width / 2)
        self.wall_harmonic = (harmonic - harmonic[::-1]) / 2
        self.volume_charge_ratio = (2 * sigma / radius) / (FARADAY * salt_mM)
        self.poisson_coupling = FARADAY * salt_mM * LENGTH_M**2 / (PERMITTIVITY_F_M * THERMAL_V)
        self.species_scale = np.pi * radius**2 * FARADAY * salt_mM * DIFFUSIVITY_M2_S * VALENCE / LENGTH_M
        self.neutral_conductance_S = np.pi * radius**2 * FARADAY * salt_mM * DIFFUSIVITY_M2_S.sum() / (LENGTH_M * THERMAL_V)
        self.conductivity_S_m = FARADAY * salt_mM * DIFFUSIVITY_M2_S.sum() / THERMAL_V
        self.access_ohm = access_multiplier / (2 * radius * self.conductivity_S_m)

        self.poisson_diagonal = (1 / self.face_distance[:-1] + 1 / self.face_distance[1:]) / self.cell_width
        self.poisson_adjacent = -1 / self.cell_width**2
        banded = np.zeros((3, n))
        banded[0, 1:] = banded[2, :-1] = self.poisson_adjacent
        banded[1] = self.poisson_diagonal + 2 * self.poisson_coupling
        self.screened_poisson = LinearOperator((n, n), dtype=float, matvec=lambda v: solve_banded(
            (1, 1), banded, v, check_finite=False))

    def minus_laplacian(self, interior):
        result = self.poisson_diagonal * interior
        result[1:] += self.poisson_adjacent * interior[:-1]
        result[:-1] += self.poisson_adjacent * interior[1:]
        return result

    def transport(self, potential):
        species_potential = VALENCE[:, None] * potential
        delta = np.diff(species_potential, axis=1)
        mean, mean_prime = exponential_mean_and_derivative(delta)
        resistance_scale = self.face_distance * np.exp(species_potential[:, :-1])
        resistance = resistance_scale * mean
        cumulative = np.cumsum(resistance, axis=1)
        total = cumulative[:, -1]
        fraction = cumulative[:, :-1] / total[:, None]
        left_difference = np.expm1(species_potential[:, 0])
        inverse_exp = np.exp(-species_potential[:, 1:-1])
        concentration = inverse_exp * (1 + (1 - fraction) * left_difference[:, None])
        return TransportState(concentration, resistance, total, fraction, resistance_scale * mean_prime,
                              left_difference, inverse_exp, left_difference / total)

    def transport_direction(self, state, potential_direction):
        dw = VALENCE[:, None] * potential_direction
        resistance_derivative = state.resistance * dw[:, :-1] + state.resistance_delta_derivative * np.diff(dw, axis=1)
        cumulative = np.cumsum(resistance_derivative, axis=1)
        total_derivative = cumulative[:, -1]
        fraction_derivative = (cumulative[:, :-1] - state.normalized_cumulative * total_derivative[:, None]) / state.resistance_total[:, None]
        left_derivative = (1 + state.left_difference) * dw[:, 0]
        concentration_derivative = -state.concentration * dw[:, 1:-1] + state.inverse_exp * (
            (1 - state.normalized_cumulative) * left_derivative[:, None] - state.left_difference[:, None] * fraction_derivative)
        flux_derivative = (left_derivative - state.dimensionless_flux * total_derivative) / state.resistance_total
        return concentration_derivative, flux_derivative

    def linearized_poisson(self, state, rhs):
        def operator(direction):
            ionic, _ = self.transport_direction(state, np.r_[0.0, direction, 0.0])
            return self.minus_laplacian(direction) - self.poisson_coupling * (ionic[0] - ionic[1])

        correction, info = gmres(LinearOperator((self.n, self.n), matvec=operator, dtype=float), rhs,
                                  M=self.screened_poisson, rtol=1e-9, atol=1e-12, restart=25, maxiter=5)
        if info:
            raise RuntimeError(f"The independent axial Newton linear solve failed (GMRES code {info}).")
        return correction

    def pore(self, pore_V, fraction):
        base = self.left_basis * (pore_V / THERMAL_V)
        fixed = self.volume_charge_ratio * (1 + fraction * self.wall_harmonic)
        correction = np.zeros(self.n)
        for iteration in range(8):
            potential = base + np.r_[0.0, correction, 0.0]
            state = self.transport(potential)
            charge = state.concentration[0] - state.concentration[1] + fixed
            residual = self.minus_laplacian(correction) - self.poisson_coupling * charge
            residual_norm = float(np.max(np.abs(residual)))
            if residual_norm < POISSON_TOLERANCE:
                current = self.species_scale * state.dimensionless_flux
                return PoreResult(current, state, residual_norm, iteration), potential
            correction += self.linearized_poisson(state, -residual)
        raise RuntimeError(f"Axial Poisson residual {residual_norm:g} did not reach {POISSON_TOLERANCE:g}.")

    def terminal(self, command_V, fraction):
        cache = {}

        def balance(pore_V):
            if pore_V not in cache:
                cache[pore_V] = self.pore(pore_V, fraction)
            return pore_V + self.access_ohm * cache[pore_V][0].species_current_A.sum() - command_V

        neutral_derivative = 1 + self.access_ohm * self.neutral_conductance_S
        pore_V = command_V / neutral_derivative
        for _ in range(5):
            error = balance(pore_V)
            if abs(error) < TERMINAL_TOLERANCE_V:
                return *cache[pore_V], pore_V, error, len(cache)
            pore_V -= error / neutral_derivative

        pore_V = brentq(balance, min(0.0, command_V), max(0.0, command_V), xtol=1e-16)
        return *cache[pore_V], pore_V, balance(pore_V), len(cache)

    def terminal_conductance(self, state):
        concentration_derivative, _ = self.transport_direction(state, self.left_basis)
        rhs = self.poisson_coupling * (concentration_derivative[0] - concentration_derivative[1])
        correction = self.linearized_poisson(state, rhs)
        _, flux_derivative = self.transport_direction(state, self.left_basis + np.r_[0.0, correction, 0.0])
        pore_slope = float(self.species_scale @ flux_derivative / THERMAL_V)
        return pore_slope / (1 + self.access_ohm * pore_slope)

    def current_range_A(self, state, potential):
        # Reassemble each local face flux from the numerical concentrations.
        reduced = np.column_stack((np.ones(2), state.concentration, np.ones(2)))
        delta = VALENCE[:, None] * np.diff(potential)
        forward = exponential_mean_and_derivative(delta)[0]
        reverse = exponential_mean_and_derivative(-delta)[0]
        flux = (reduced[:, :-1] / forward - reduced[:, 1:] / reverse) / self.face_distance
        return np.ptp(self.species_scale[:, None] * flux, axis=1)


def model_run(work):
    mesh, geometry, salt_index, sigma = work
    radius, access = RADII_NM[geometry], ACCESS_MULTIPLIERS[geometry]
    salt = SALTS_MM[salt_index]
    model = AxialPNP(mesh, radius, salt, access, sigma)
    neutral = AxialPNP(mesh, radius, salt, access, 0.0)
    neutral_error = 0.0
    for voltage_mV in (-50.0, 0.0, 50.0):
        measured = neutral.terminal(voltage_mV / 1000, 0.0)[0].species_current_A
        target = (voltage_mV / 1000) * neutral.neutral_conductance_S / (
            1 + neutral.access_ohm * neutral.neutral_conductance_S) * DIFFUSIVITY_M2_S / DIFFUSIVITY_M2_S.sum()
        neutral_error = max(neutral_error, float(np.max(np.abs(measured - target))) * 1e15)

    equilibrium = model.pore(0, 0.0)
    if (not np.all(equilibrium[1][1:-1] < 0) or not np.all(equilibrium[0].state.concentration[0] > 1)
            or not np.all(equilibrium[0].state.concentration[1] < 1)):
        raise RuntimeError("Negative smeared wall charge did not give negative potential and cation enrichment at equilibrium.")

    shape = len(FRACTIONS), len(COMMANDS_MV), len(OFFSETS_MV)
    currents = np.empty((*shape, 2))
    voltages = np.empty(shape)
    slopes = np.empty(shape[:-1])
    rows = []
    for ia, iv, io in np.ndindex(shape):
        fraction, command, offset = FRACTIONS[ia], COMMANDS_MV[iv], OFFSETS_MV[io]
        result, potential, pore_V, balance, evaluations = model.terminal((command + offset) / 1000, fraction)
        span = model.current_range_A(result.state, potential)
        current = result.species_current_A * 1e15
        minimum = float(np.min(result.state.concentration))
        if (minimum <= 0 or not np.all(np.isfinite(current)) or np.max(span) > 2e-20
                or abs(balance) > 5e-15 or (command + offset != 0 and np.sign(current.sum()) != np.sign(command + offset))):
            raise RuntimeError(f"Axial transport or voltage-balance check failed at n={mesh}, R={radius}, salt={salt}, f={fraction}, V={command}, offset={offset}.")

        currents[ia, iv, io] = current
        voltages[ia, iv, io] = pore_V
        if offset == 0:
            slopes[ia, iv] = model.terminal_conductance(result.state) * 1e12
        rows.append({
            "axial_cell_count": mesh, "truth_name": TRUTH_NAMES[geometry], "radius_nm": radius,
            "access_multiplier": access, "salt_mM": salt, "fraction": fraction, "terminal_command_mV": command,
            "electrode_offset_mV": offset, "pore_voltage_V": pore_V, "access_ohm": model.access_ohm,
            "current_fA": float(current.sum()), "cation_current_fA": current[0], "anion_current_fA": current[1],
            "cation_face_current_range_A": span[0], "anion_face_current_range_A": span[1],
            "poisson_max_residual_dimensionless": result.poisson_residual, "min_relative_concentration": minimum,
            "terminal_balance_residual_V": balance, "poisson_iterations_at_root": result.iterations,
            "pore_solves_in_terminal_root": evaluations,
        })
    return mesh, geometry, salt_index, currents, voltages, slopes, rows, neutral_error


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    step5 = ROOT / "results" / "step05"
    inputs = [step5 / "forward_truth.json", step5 / "forward_truth.npz",
              ROOT / "results" / "step02" / "terminal_forward.json"]
    input_sha = {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in inputs}
    metadata = json.loads(inputs[0].read_text(encoding="utf-8"))
    sigma = metadata["sigma0_C_m2"]
    if input_sha[inputs[1].relative_to(ROOT).as_posix()] != metadata["output_sha256"]["forward_truth.npz"]:
        raise RuntimeError("The Stage 5 comparison grid failed the recorded input hash check.")
    source_conductivity = json.loads(inputs[2].read_text(encoding="utf-8"))["bulk_conductivity_model_S_m"]
    conductivity = [FARADAY * salt * DIFFUSIVITY_M2_S.sum() / THERMAL_V for salt in SALTS_MM]
    np.testing.assert_allclose(conductivity, [source_conductivity[str(salt)] for salt in SALTS_MM], rtol=1e-14, atol=0)

    shape = len(GRIDS), len(RADII_NM), len(FRACTIONS), len(SALTS_MM), len(COMMANDS_MV), len(OFFSETS_MV)
    all_species = np.empty((*shape, len(SPECIES_NAMES)))
    all_voltages = np.empty(shape)
    all_slopes = np.empty(shape[:-1])
    rows, neutral_errors = [], []
    jobs = [(mesh, geometry, salt, sigma) for mesh, geometry, salt in product(
        GRIDS, range(len(RADII_NM)), range(len(SALTS_MM)))]
    print(f"Starting {len(jobs)} independent reduced geometry/salt/mesh jobs with {args.workers} workers.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (mesh, geometry, salt, currents, voltages, slopes, local_rows, neutral_error) in enumerate(pool.map(model_run, jobs), 1):
            ix = GRIDS.index(mesh)
            all_species[ix, geometry, :, salt] = currents
            all_voltages[ix, geometry, :, salt] = voltages
            all_slopes[ix, geometry, :, salt] = slopes
            rows.extend(local_rows)
            neutral_errors.append(neutral_error)
            print(f"Independent reduced geometry/salt/mesh jobs: {i}/{len(jobs)}", flush=True)

    all_current = all_species.sum(axis=-1)
    mean = all_current[-1, ..., 1]
    slope = all_slopes[-1]
    shifted = all_current[-1]
    reflecting_current = float(np.max(np.abs(all_species + all_species[:, :, ::-1, :, ::-1, ::-1])))
    if reflecting_current > 1e-6 or max(neutral_errors) > 1e-6 or np.any(slope <= 0) or not np.all(np.diff(mean, axis=-1) > 0):
        raise RuntimeError("An analytic neutral, reflection, or monotone-current regression check failed.")
    terminal_linearization_error = float(np.max(np.abs(shifted - mean[..., None] - slope[..., None] * OFFSETS_MV)))
    offset_secants = (shifted[..., 2] - shifted[..., 0]) / (OFFSETS_MV[2] - OFFSETS_MV[0])
    slope_relative_error = float(np.max(np.abs(offset_secants - slope) / slope))
    if slope_relative_error > 2e-7:
        raise RuntimeError("The analytic axial terminal conductance disagrees with offset secants.")
    mesh_pair = all_current[:, :, -1, :, :, 1] - all_current[:, :, 0, :, :, 1]
    coarser = float(np.max(np.abs(mesh_pair[1] - mesh_pair[0])))
    finer = float(np.max(np.abs(mesh_pair[2] - mesh_pair[1])))
    if finer >= coarser or finer > 0.02 or np.any(mesh_pair[:, :, :, -1] * mesh_pair[-1, :, :, -1] <= 0):
        raise RuntimeError(f"Signed mirror contrasts failed mesh convergence: changes {coarser:g}, {finer:g} fA.")

    amplitude = np.array(FRACTIONS) * (sigma * 1e6)
    with np.load(inputs[1], allow_pickle=False) as fresh:
        np.testing.assert_array_equal(fresh["amplitude_uC_m2"], amplitude)
        np.testing.assert_array_equal(fresh["salt_mM"], SALTS_MM)
        np.testing.assert_array_equal(fresh["voltage_mV"], COMMANDS_MV)
        np.testing.assert_array_equal(fresh["electrode_offset_mV"], OFFSETS_MV)
        fresh_pair = fresh["truth_mean_fA"][:, -1, :, -1] - fresh["truth_mean_fA"][:, 0, :, -1]

    out = ROOT / "results" / "step06"
    out.mkdir(exist_ok=True)
    npz_path = out / "reduced_transport.npz"
    csv_path = out / "reduced_transport.csv"
    np.savez_compressed(
        npz_path, truth_name=np.array(TRUTH_NAMES), radius_nm=np.array(RADII_NM), access_multiplier=np.array(ACCESS_MULTIPLIERS),
        fraction=np.array(FRACTIONS), amplitude_uC_m2=amplitude, salt_mM=np.array(SALTS_MM), voltage_mV=np.array(COMMANDS_MV),
        electrode_offset_mV=np.array(OFFSETS_MV), species_name=np.array(SPECIES_NAMES), axial_cell_count=np.array(GRIDS),
        truth_mean_fA=mean, truth_voltage_offset_fA_per_mV=slope, truth_shifted_mean_fA=shifted,
        truth_species_current_fA=all_species[-1, ..., 1, :], truth_shifted_species_current_fA=all_species[-1],
        truth_pore_bias_V=all_voltages[-1, ..., 1], mesh_shifted_mean_fA=all_current,
        mesh_terminal_mirror_contrast_fA=mesh_pair,
    )
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    records = {
        "input_sha256": input_sha,
        "output_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in (npz_path, csv_path)},
        "truth_name": TRUTH_NAMES,
        "coordinates": {"radius_nm": RADII_NM, "access_multiplier": ACCESS_MULTIPLIERS, "salt_mM": SALTS_MM,
                        "fraction": FRACTIONS, "voltage_mV": COMMANDS_MV, "electrode_offset_mV": OFFSETS_MV,
                        "species_name": SPECIES_NAMES, "axial_cell_count": GRIDS},
        "mean_axes": ["truth_name", "fraction", "salt_mM", "voltage_mV"],
        "shifted_axes": ["truth_name", "fraction", "salt_mM", "voltage_mV", "electrode_offset_mV"],
        "physical_scalars": {"reference_source": metadata["source"], "length_m": LENGTH_M, "temperature_K": TEMPERATURE_K,
                             "permittivity_F_m": PERMITTIVITY_F_M, "diffusion_m2_s_by_species": DIFFUSIVITY_M2_S.tolist(),
                             "wall_mean_C_m2": sigma, "bulk_conductivity_S_m_by_salt": conductivity},
        "equations": {
            "poisson": "-u'' = [F c_b L^2/(epsilon V_T)] (c_plus - c_minus + 2 sigma/(R F c_b)); u=potential/V_T, axial coordinate z/L, concentrations relative to c_b. A negative wall gives negative fixed volume charge. The finite-volume wall cosine is averaged per cell and antisymmetrized.",
            "species_flux": "With w=z_i u, B(x)=x/expm1(x), and delta=w_right-w_left, the oriented SG face flux is [B(delta)c_left-B(-delta)c_right]/distance. Positive flux points left to right. Include half-cell distances at equal-concentration Dirichlet baths.",
            "terminal_current": "Species contributions are pi R^2 F c_b D_i z_i times dimensionless flux divided by L. Anion contribution includes its negative valence. The signed ionic current sums both contributions. Vcmd + offset = Vpore + I times the idealized symmetric two-sided Maxwell-Hall access resistance.",
            "nonlinear_solver": "Slotboom face resistances analytically eliminate steady-state concentrations. A screened-Poisson-preconditioned Newton method uses directional derivatives of the cumulative face resistances. Near-zero exponential means use a Taylor series. Every signed command and shifted command was evaluated directly; no branch reflection or I-V interpolation is used. Terminal conductance uses analytic tangent differentiation.",
        },
        "scope": "The reduced model has a different radial closure and independent implementation of charge, species flux, Poisson and terminal root. It shares the continuum PNP equations, ideal equal baths, physical scalar inputs, and lumped access assumptions. Its species contributions describe modeled electrical currents, not an established species-resolved sensor or device measurement.",
        "checks": {
            "terminal_targets_across_meshes": len(rows),
            "pore_solves_across_terminal_targets": sum(row["pore_solves_in_terminal_root"] for row in rows),
            "maximum_neutral_analytic_species_error_fA": max(neutral_errors),
            "maximum_direct_signed_species_reflection_error_fA": reflecting_current,
            "maximum_species_face_current_range_A": max(max(row["cation_face_current_range_A"], row["anion_face_current_range_A"]) for row in rows),
            "maximum_poisson_residual_dimensionless": max(row["poisson_max_residual_dimensionless"] for row in rows),
            "maximum_terminal_voltage_balance_residual_V": max(abs(row["terminal_balance_residual_V"]) for row in rows),
            "minimum_relative_concentration": min(row["min_relative_concentration"] for row in rows),
            "maximum_centered_offset_linearization_error_fA": terminal_linearization_error,
            "maximum_tangent_vs_offset_secant_relative_error": slope_relative_error,
            "maximum_mirror_contrast_change_61_to_121_cells_fA": coarser,
            "maximum_mirror_contrast_change_121_to_241_cells_fA": finer,
            "largest_mirror_contrast_at_50mV_fA_by_mesh_geometry_salt": mesh_pair[..., -1].tolist(),
            "corresponding_stage5_mirror_contrast_at_50mV_fA_by_geometry_salt": fresh_pair.tolist(),
            "reduced_minus_stage5_relative_mirror_change": ((mesh_pair[-1, ..., -1] - fresh_pair) / fresh_pair).tolist(),
        },
    }
    (out / "reduced_transport.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(records["checks"], ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
