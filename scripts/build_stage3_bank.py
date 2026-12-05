"""Build the Step 3 signed-current hypotheses and deterministic synthetic truths."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

# The Step 2 driver configures BLAS before NumPy is imported.
from terminal_forward import (
    PoreCurve,
    REFERENCE_RADIUS_NM,
    SIGNED_KNOTS_MV,
    group_curves,
    hall_series_resistance,
    load_numeric,
)

import numpy as np
from scipy.interpolate import PchipInterpolator


ROOT = Path(__file__).resolve().parents[1]
SALTS = np.array([10.0, 100.0, 1000.0])
COMMANDS = np.array([-50.0, -25.0, -10.0, 0.0, 10.0, 25.0, 50.0])
FRACTIONS = np.array([-0.60, -0.30, -0.15, 0.0, 0.15, 0.30, 0.60])
RADII = np.array([4.75, 5.00, 5.25])
ACCESS = np.array([0.75, 1.00, 1.25])
PORE_BIAS_V = np.asarray(SIGNED_KNOTS_MV) / 1000
VOLTAGE_SCALE_V = 0.050


@dataclass(frozen=True)
class TruthCase:
    name: str
    radius_nm: float
    access_multiplier: float
    profile_response_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    cubic_relative_at_50mV: tuple[float, float, float] = (0.0, 0.0, 0.0)
    even_current_at_50mV_fA: tuple[float, float, float] = (0.0, 0.0, 0.0)


OFF_GRID_RADIUS = 5.125
TRUTHS = (
    TruthCase("matched_nominal", REFERENCE_RADIUS_NM, 1.0),
    TruthCase(
        "off_grid_geometry_access",
        OFF_GRID_RADIUS,
        1.125,
        ((OFF_GRID_RADIUS / REFERENCE_RADIUS_NM) ** 2,) * 3,
    ),
    TruthCase("symmetric_pore_discrepancy", 4.875, 0.875, (0.90, 1.05, 0.95), (0.002, -0.002, 0.002)),
    TruthCase(
        "rectifying_pore_discrepancy",
        4.875,
        0.875,
        (0.90, 1.05, 0.95),
        (0.002, -0.002, 0.002),
        (5.0, 10.0, 15.0),
    ),
)


class PoreLibrary:
    def __init__(self, rows):
        self.curves = group_curves(rows)
        self.uniform = {
            salt: np.stack([self.curves[salt, radius, 0.0].pore_current(PORE_BIAS_V) for radius in RADII])
            for salt in SALTS
        }
        self.profile = {
            salt: PchipInterpolator(
                FRACTIONS,
                np.stack([self.curves[salt, REFERENCE_RADIUS_NM, fraction].pore_current(PORE_BIAS_V)
                          for fraction in FRACTIONS]),
                axis=0,
                extrapolate=False,
            )
            for salt in SALTS
        }

    def curve(self, salt, radius, fraction, profile_scale=1.0, cubic=0.0, even_fA=0.0):
        if not RADII[0] <= radius <= RADII[-1] or not FRACTIONS[0] <= fraction <= FRACTIONS[-1]:
            raise ValueError("A radius or fraction is outside the sampled range.")

        source = self.curves.get((salt, radius, fraction))
        if source is not None and profile_scale == 1.0 and cubic == 0.0 and even_fA == 0.0:
            return source

        # Interpolate the Step 2 uniform current at each pore voltage in radius.
        upper = np.searchsorted(RADII, radius, side="right").clip(1, len(RADII) - 1)
        lower = upper - 1
        right_weight = (radius - RADII[lower]) / (RADII[upper] - RADII[lower])
        baseline = (1 - right_weight) * self.uniform[salt][lower] + right_weight * self.uniform[salt][upper]

        # Keep the signed charge response at the reference radius in the fitted family.
        reference = self.curves.get((salt, REFERENCE_RADIUS_NM, fraction))
        charged = reference.pore_current(PORE_BIAS_V) if reference else self.profile[salt](fraction)
        profile_delta = charged - self.uniform[salt][1]
        squared_bias = (PORE_BIAS_V / VOLTAGE_SCALE_V) ** 2
        stress = squared_bias * (cubic * baseline + even_fA * 1e-15)
        return PoreCurve(PORE_BIAS_V, baseline + profile_scale * profile_delta + stress)


def terminal_vectors(curve, resistance, commands=COMMANDS):
    points = [curve.terminal(command / 1000, resistance) for command in commands]
    currents = np.array([point["ionic_current_A"] for point in points])
    slopes = curve.pore_current.derivative()([point["pore_bias_V"] for point in points])
    local_slopes = slopes / (1 + resistance * slopes)
    largest_residual = max(abs(point["voltage_balance_residual_V"]) for point in points)
    return currents * 1e15, local_slopes * 1e12, largest_residual


def verify_bank(library, kappa, rows, means, slopes, truth, truth_slopes, forward, sensitivity):
    source_error = max(
        abs(float(library.curves[row["salt_mM"], row["radius_nm"], row["fraction"]].pore_current(
            row["pore_bias_mV"] / 1000)) - row["current_A"]) * 1e15
        for row in rows
    )
    if source_error > 1e-8:
        raise RuntimeError(f"Step 2 pore-current knot mismatch ({source_error:g} fA).")

    np.testing.assert_array_equal(truth[0], means[1, 1])
    np.testing.assert_array_equal(truth_slopes[0], slopes[1, 1])
    maximum_reflection = float(np.max(np.abs(means + means[:, :, ::-1, :, ::-1])))
    symmetric_truth_reflection = float(np.max(np.abs(truth[:3] + truth[:3, ::-1, :, ::-1])))
    if max(maximum_reflection, symmetric_truth_reflection) > 1e-7:
        raise RuntimeError("A symmetric family violates signed terminal-current reflection.")
    if not np.all(np.diff(means, axis=-1) > 0) or not np.all(np.diff(truth, axis=-1) > 0):
        raise RuntimeError("A signed terminal curve is not strictly monotone in command.")
    if not np.all(slopes > 0) or not np.all(truth_slopes > 0):
        raise RuntimeError("A terminal voltage derivative is nonpositive.")
    if np.max(np.abs(means[..., 3])) > 1e-7 or np.max(np.abs(truth[..., 3])) > 1e-7:
        raise RuntimeError("A zero command under equal baths gives a nonequilibrium current.")

    frozen_mirrors = np.array([row["pair_difference_terminal_50mV_fA"] for row in sensitivity["terminal_pair_summaries"]])
    np.testing.assert_array_equal(SALTS, [row["salt_mM"] for row in sensitivity["terminal_pair_summaries"]])
    actual_mirrors = means[1, 1, -1, :, -1] - means[1, 1, 0, :, -1]
    np.testing.assert_allclose(actual_mirrors, frozen_mirrors, rtol=0, atol=1e-8)

    direct_errors = []
    slope_errors = []
    for check in forward["direct_terminal_holdouts"]:
        salt, command = check["salt_mM"], check["commanded_mV"]
        resistance = hall_series_resistance(REFERENCE_RADIUS_NM * 1e-9, kappa[salt])
        plus = library.curve(salt, REFERENCE_RADIUS_NM, 0.60)
        minus = library.curve(salt, REFERENCE_RADIUS_NM, -0.60)
        actual = terminal_vectors(plus, resistance, [command])[0] - terminal_vectors(minus, resistance, [command])[0]
        expected = check["direct_pair_contrast_fA"]
        direct_errors.append(float(abs(actual[0] - expected) / abs(expected)))

    for salt, command in product(SALTS, COMMANDS):
        curve = library.curve(salt, REFERENCE_RADIUS_NM, 0.60)
        resistance = hall_series_resistance(REFERENCE_RADIUS_NM * 1e-9, kappa[salt])
        step_mV = 0.005
        currents = terminal_vectors(curve, resistance, [command - step_mV, command + step_mV])[0]
        finite_derivative = (currents[1] - currents[0]) / (2 * step_mV)
        local_derivative = terminal_vectors(curve, resistance, [command])[1][0]
        slope_errors.append(float(abs(finite_derivative - local_derivative) / local_derivative))

    if max(direct_errors) > forward["maximum_relative_holdout_pair_error"] + 1e-10:
        raise RuntimeError(f"Step 2 direct terminal holdout error increased ({max(direct_errors):g}).")
    if max(slope_errors) > 1e-6:
        raise RuntimeError(f"Terminal voltage derivative disagrees with finite differences ({max(slope_errors):g}).")

    zero = truth[-1, 3]
    even_current = (zero + zero[:, ::-1]) / 2
    if np.min(even_current[:, -1]) <= 0:
        raise RuntimeError("The held-out rectifying perturbation has no expected uniform-wall even signal.")

    # Exercise intermediate amplitudes without making them part of the fitted hypotheses.
    for salt, fraction in product(SALTS, (0.075, 0.225, 0.45)):
        positive = library.curve(salt, REFERENCE_RADIUS_NM, fraction).pore_current(PORE_BIAS_V)
        negative = library.curve(salt, REFERENCE_RADIUS_NM, -fraction).pore_current(PORE_BIAS_V)
        np.testing.assert_allclose(positive, -negative[::-1], rtol=0, atol=1e-22)

    return {
        "source_pore_current_knot_count": len(rows),
        "maximum_source_pore_current_knot_error_fA": source_error,
        "three_frozen_step2_nominal_50mV_contrasts_fA": actual_mirrors.tolist(),
        "step2_direct_terminal_holdout_count": len(direct_errors),
        "maximum_relative_error_against_step2_direct_holdouts": max(direct_errors),
        "maximum_fitted_reflection_error_fA": maximum_reflection,
        "maximum_symmetric_truth_reflection_error_fA": symmetric_truth_reflection,
        "maximum_nominal_relative_voltage_derivative_check_error": max(slope_errors),
        "uniform_wall_rectifying_truth_even_current_at_50mV_fA": even_current[:, -1].tolist(),
    }


def main():
    source = ROOT / "results" / "step02"
    paths = [source / name for name in ("pore_iv_curves.csv", "terminal_forward.json", "terminal_sensitivity.json")]
    rows = load_numeric(paths[0])
    forward, sensitivity = (json.loads(path.read_text(encoding="utf-8")) for path in paths[1:])
    kappa = {float(salt): value for salt, value in forward["bulk_conductivity_model_S_m"].items()}
    wall_sigma = {row["mean_wall_sigma_C_m2"] for row in rows}
    if len(wall_sigma) != 1 or min(wall_sigma) >= 0:
        raise RuntimeError("The source must have one fixed, negative mean physical wall charge.")
    sigma0_uC_m2 = wall_sigma.pop() * 1e6
    library = PoreLibrary(rows)

    means = np.empty((len(RADII), len(ACCESS), len(FRACTIONS), len(SALTS), len(COMMANDS)))
    slopes = np.empty_like(means)
    truth = np.empty((len(TRUTHS), len(FRACTIONS), len(SALTS), len(COMMANDS)))
    truth_slopes = np.empty_like(truth)
    residuals = []
    for ir, ia, ip, isalt in np.ndindex(means.shape[:-1]):
        radius, multiplier, fraction, salt = RADII[ir], ACCESS[ia], FRACTIONS[ip], SALTS[isalt]
        curve = library.curve(salt, radius, fraction)
        resistance = hall_series_resistance(radius * 1e-9, kappa[salt], multiplier)
        means[ir, ia, ip, isalt], slopes[ir, ia, ip, isalt], residual = terminal_vectors(curve, resistance)
        residuals.append(residual)

    for it, ip, isalt in np.ndindex(truth.shape[:-1]):
        case, fraction, salt = TRUTHS[it], FRACTIONS[ip], SALTS[isalt]
        curve = library.curve(salt, case.radius_nm, fraction, case.profile_response_scale[isalt],
                              case.cubic_relative_at_50mV[isalt], case.even_current_at_50mV_fA[isalt])
        resistance = hall_series_resistance(case.radius_nm * 1e-9, kappa[salt], case.access_multiplier)
        truth[it, ip, isalt], truth_slopes[it, ip, isalt], residual = terminal_vectors(curve, resistance)
        residuals.append(residual)

    checks = verify_bank(library, kappa, rows, means, slopes, truth, truth_slopes, forward, sensitivity)
    checks["maximum_terminal_voltage_balance_residual_V"] = max(residuals)
    if max(residuals) > 3e-15:
        raise RuntimeError("A Stage 3 template exceeds the terminal voltage-balance tolerance.")

    output = ROOT / "results" / "step03"
    output.mkdir(exist_ok=True)
    arrays_path = output / "profile_bank.npz"
    np.savez_compressed(arrays_path, mean_fA=means, voltage_offset_fA_per_mV=slopes,
                        truth_mean_fA=truth, truth_voltage_offset_fA_per_mV=truth_slopes,
                        fraction=FRACTIONS, exact_amplitude_index=np.arange(len(FRACTIONS)),
                        amplitude_uC_m2=sigma0_uC_m2 * FRACTIONS, radius_nm=RADII, access_multiplier=ACCESS,
                        salt_mM=SALTS, voltage_mV=COMMANDS, truth_name=np.array([case.name for case in TRUTHS]))

    metadata = {
        "input_source_revision": forward["revision"],
        "input_source_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths},
        "profile_bank_npz_sha256": sha256(arrays_path.read_bytes()).hexdigest(),
        "axes": {
            "mean_fA": ["radius_nm", "access_multiplier", "amplitude_uC_m2", "salt_mM", "voltage_mV"],
            "voltage_offset_fA_per_mV": ["radius_nm", "access_multiplier", "amplitude_uC_m2", "salt_mM", "voltage_mV"],
            "truth_mean_fA": ["truth_name", "amplitude_uC_m2", "salt_mM", "voltage_mV"],
            "truth_voltage_offset_fA_per_mV": ["truth_name", "amplitude_uC_m2", "salt_mM", "voltage_mV"],
        },
        "sigma0_uC_m2": sigma0_uC_m2,
        "amplitude_definition": "The physical signed coefficient of cos(pi*z/L) is sigma0 times fraction. The mean sigma0 is negative so the fraction and physical amplitude have opposite signs.",
        "hypothesis_grid": "All seven signed fractions in the bank are exact Step 2 amplitude knots at 5 nm. The bank uses those discrete hypotheses only; it does not optimize or extrapolate amplitude. The optional in-range interpolator in the generating script constructs PCHIP across the seven supplied amplitudes at each pore voltage, returns the stored curve at an exact nominal knot, and has symmetry checks but no independent PNP validation between amplitude knots.",
        "voltage_operator": "Step 2 monotone voltage interpolation and bracketed terminal balance. All commands stay within the sampled pore-voltage domain. Local voltage-offset derivatives use implicit differentiation; large offset effects need a new terminal solve. A constant additive readout offset has unit derivative when both mean and offset are expressed in fA.",
        "fitted_geometry": "Exact sampled uniform curves at the three fitting radii, plus the corresponding 5 nm profile response. The charged-radius interaction at non-reference radius is an additive approximation because Step 2 solved the nonuniform wall only at 5 nm. The effective two-sided access multiplier modifies a lumped nominal resistance. The fitted grid has no implied posterior, calibration, or uncertainty interval.",
        "truth_recipe": "Off-grid uniform pore currents are interpolated linearly in radius per pore voltage. The 5 nm profile increment is multiplied per salt by profile_response_scale. That scale is (R/5 nm)^2 for the off-grid geometry/access case. At pore-voltage knots let b=V_pore/(50 mV). The perturbations multiply the uniform baseline by 1+cubic_relative_at_50mV*b^2 and add even_current_at_50mV_fA*b^2, converted to A. The perturbations enter before the terminal balance. Cases beyond matched_nominal are held out from the fitted grid or fitted model form. They use the Step 2 curves as a shared base and are synthetic sensitivity tests, with no independent PNP solves or device calibration. The last case can produce even current at a uniform wall.",
        "truth_cases": [asdict(case) for case in TRUTHS],
        "checks": checks,
    }
    (output / "profile_bank.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {means.size:,} fitted and {truth.size:,} truth terminal means. "
          f"Maximum Step 2 direct holdout error: {checks['maximum_relative_error_against_step2_direct_holdouts']:.3g}.")


if __name__ == "__main__":
    main()
