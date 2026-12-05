"""Freeze terminal rectification alternatives for the Stage 4 schedule comparison."""

from hashlib import sha256
import json
from pathlib import Path

# Import the Step 3 driver before NumPy so the solver environment stays bounded.
from build_stage3_bank import PoreLibrary, load_numeric

import numpy as np
from scipy.optimize import brentq


ROOT = Path(__file__).resolve().parents[1]
STAGE3 = ROOT / "results" / "step03"
STAGE2 = ROOT / "results" / "step02"
COMMAND_SCALE_MV = 50.0
REFERENCE_SALT_MM = 100.0
NAMES = (
    "stage3_rectification",
    "flat_salt_amplitude",
    "saturating_salt_amplitude",
    "quartic_voltage_shape",
    "access_voltage_quadratic",
)
ROLES = ("design", "held_out", "held_out", "held_out", "held_out")


def even(vector):
    return (vector + vector[..., ::-1]) / 2


def index(axis, value):
    matches = np.flatnonzero(axis == value)
    if len(matches) != 1:
        raise ValueError(f"Expected precisely one matching coordinate for {value:g}.")
    return int(matches[0])


def terminal_access_current(curve, resistance, command_mV, eta):
    def balance(pore_V):
        current_A = float(curve.pore_current(pore_V))
        access_V = resistance * current_A
        return pore_V + access_V - eta * access_V**2 / (COMMAND_SCALE_MV / 1000) - command_mV / 1000

    pore_V = brentq(balance, curve.bias[0], curve.bias[-1], xtol=3e-16)
    return float(curve.pore_current(pore_V)) * 1e15


def verify_access_response(library, resistances, voltages, salts, radii, reference, edge, baseline, raw):
    highest_zero_error = 0.0
    highest_derivative_error = 0.0
    for ir, ia, isalt in np.ndindex(resistances.shape):
        curve = library.curve(salts[isalt], radii[ir], 0.0)
        resistance = resistances[ir, ia, isalt]
        scale = raw[ir, ia, reference, edge]
        eta = 1 / scale
        zero = np.array([terminal_access_current(curve, resistance, v, 0.0) for v in voltages])
        plus = np.array([terminal_access_current(curve, resistance, v, eta) for v in voltages])
        minus = np.array([terminal_access_current(curve, resistance, v, -eta) for v in voltages])
        highest_zero_error = max(highest_zero_error, float(np.max(np.abs(zero - baseline[ir, ia, isalt]))))
        highest_derivative_error = max(highest_derivative_error, float(np.max(np.abs(
            (plus - minus) / 2 - raw[ir, ia, isalt] / scale))))

    if highest_zero_error > 1e-7 or highest_derivative_error > 1e-6:
        raise RuntimeError("Independent nonlinear access roots disagree with the Stage 3 baseline or local derivative.")
    return highest_zero_error, highest_derivative_error


def main():
    bank_path = STAGE3 / "profile_bank.npz"
    bank_manifest = STAGE3 / "profile_bank.json"
    forward_path = STAGE2 / "terminal_forward.json"
    curves_path = STAGE2 / "pore_iv_curves.csv"
    provenance = {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
                  for path in (bank_path, bank_manifest, forward_path, curves_path)}
    manifest = json.loads(bank_manifest.read_text(encoding="utf-8"))
    if provenance[bank_path.relative_to(ROOT).as_posix()] != manifest["profile_bank_npz_sha256"]:
        raise RuntimeError("Stage 3 profile bank does not match its manifest.")

    with np.load(bank_path, allow_pickle=False) as bank:
        salts = bank["salt_mM"]
        commands = bank["voltage_mV"]
        radii = bank["radius_nm"]
        multipliers = bank["access_multiplier"]
        amplitudes = bank["amplitude_uC_m2"]
        truth_names = bank["truth_name"]
        mean = bank["mean_fA"]
        slopes = bank["voltage_offset_fA_per_mV"]
        truth = bank["truth_mean_fA"]

    np.testing.assert_array_equal(commands, -commands[::-1])
    np.testing.assert_array_equal(amplitudes, -amplitudes[::-1])
    izero = index(amplitudes, 0.0)
    izero_v = index(commands, 0.0)
    iref = index(salts, REFERENCE_SALT_MM)
    iedge = index(commands, COMMAND_SCALE_MV)
    ir_nominal = index(radii, 5.0)
    ia_nominal = index(multipliers, 1.0)
    isymmetric = int(np.flatnonzero(truth_names == "symmetric_pore_discrepancy").item())
    irectifying = int(np.flatnonzero(truth_names == "rectifying_pore_discrepancy").item())

    original_delta = truth[irectifying, izero] - truth[isymmetric, izero]
    observed_rectification = even(original_delta)
    observed_rectification[:, izero_v] = 0.0
    stage3_scale = observed_rectification[iref, iedge]
    stage3_signal = observed_rectification / stage3_scale
    stage3_shape = stage3_signal / stage3_signal[:, iedge, None]
    stage3_weight = stage3_signal[:, iedge]

    nominal_hall = json.loads(forward_path.read_text(encoding="utf-8"))["nominal_hall_series_ohm"]
    hall = np.array([nominal_hall[str(salt)] for salt in salts])
    resistances = (radii[ir_nominal] / radii[:, None, None]) * multipliers[None, :, None] * hall[None, None, :]
    baseline = mean[:, :, izero]
    access_drop_mV = resistances[..., None] * baseline * 1e-12
    # Add -eta (R I)^2 / 50 mV to the voltage balance and differentiate the resulting current.
    access_raw = even(slopes[:, :, izero] * access_drop_mV**2 / COMMAND_SCALE_MV)
    access_raw[..., izero_v] = 0.0
    access_signal_all = access_raw / access_raw[:, :, iref, iedge, None, None]
    access_signal = access_signal_all[ir_nominal, ia_nominal]

    # 100 mM is a declared half-response scale for this held-out synthetic challenge.
    saturating = 2 * salts / (salts + REFERENCE_SALT_MM)
    signals = np.stack([
        stage3_signal,
        stage3_shape,
        stage3_shape * saturating[:, None],
        stage3_weight[:, None] * (commands[None, :] / COMMAND_SCALE_MV) ** 4,
        access_signal,
    ])
    salt_weight = signals[..., iedge]
    shape = signals / salt_weight[..., None]

    wall_signature = even(mean) - even(baseline)[:, :, None]
    collision = even(baseline)[:, :, None] + wall_signature
    collision_error = float(np.max(np.abs(collision - even(mean))))
    signed_difference = mean - baseline[:, :, None]
    uncollided_odd_amplitude = float(np.max(np.abs(signed_difference - even(signed_difference))))
    amp_plus, amp_minus = int(np.argmax(amplitudes)), int(np.argmin(amplitudes))
    largest_wall = (wall_signature[ir_nominal, ia_nominal, amp_plus, :, iedge] -
                    wall_signature[ir_nominal, ia_nominal, amp_minus, :, iedge]) / 2
    wall_weight = largest_wall / largest_wall[iref]
    equal_noise_contrast = wall_weight - stage3_weight * (stage3_weight @ wall_weight) / (stage3_weight @ stage3_weight)
    equal_noise_contrast /= np.linalg.norm(equal_noise_contrast)
    reference_contrasts = np.delete(np.eye(len(salts)) - stage3_weight[:, None] * np.eye(len(salts))[iref], iref, axis=0)

    if not np.all(np.isfinite(signals)) or not np.all(salt_weight > 0):
        raise RuntimeError("Mechanism normalization requires finite shapes and positive edge responses.")
    np.testing.assert_allclose(salt_weight[:, iref], 1.0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(shape[..., iedge], 1.0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(shape, shape[..., ::-1], rtol=0, atol=1e-13)
    np.testing.assert_allclose(shape[..., izero_v], 0.0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(stage3_scale * signals[0], observed_rectification, rtol=0, atol=1e-13)
    np.testing.assert_allclose(equal_noise_contrast @ stage3_weight, 0.0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(reference_contrasts @ stage3_weight, 0.0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(collision, even(mean), rtol=0, atol=1e-12)

    library = PoreLibrary(load_numeric(curves_path))
    access_baseline_error, access_local_error = verify_access_response(
        library, resistances, commands, salts, radii, iref, iedge, baseline, access_raw)

    output = ROOT / "results" / "step04"
    output.mkdir(exist_ok=True)
    arrays = output / "mechanisms.npz"
    np.savez_compressed(
        arrays,
        name=np.array(NAMES), role=np.array(ROLES), salt_mM=salts, voltage_mV=commands,
        radius_nm=radii, access_multiplier=multipliers, amplitude_uC_m2=amplitudes,
        shape=shape, salt_weight=salt_weight, mean_fA_per_scale=signals,
        wall_signature_fA=wall_signature, wall_nominal_salt_weight=wall_weight,
        stage3_training_scale_fA=stage3_scale, access_geometry_fA_per_scale=access_signal_all,
        access_geometry_fA_per_eta=access_raw, equal_noise_salt_contrast=equal_noise_contrast,
        reference_salt_contrasts=reference_contrasts,
    )

    metadata = {
        "input_sha256": provenance,
        "artifact_sha256": sha256(arrays.read_bytes()).hexdigest(),
        "coordinates": {
            "name": list(NAMES), "role": list(ROLES), "salt_mM": salts.tolist(), "voltage_mV": commands.tolist(),
            "radius_nm": radii.tolist(), "access_multiplier": multipliers.tolist(),
            "amplitude_uC_m2": amplitudes.tolist(),
        },
        "axes": {
            "shape": ["name", "salt_mM", "voltage_mV"],
            "salt_weight": ["name", "salt_mM"],
            "mean_fA_per_scale": ["name", "salt_mM", "voltage_mV"],
            "wall_signature_fA": ["radius_nm", "access_multiplier", "amplitude_uC_m2", "salt_mM", "voltage_mV"],
            "wall_nominal_salt_weight": ["salt_mM"],
            "access_geometry_fA_per_scale": ["radius_nm", "access_multiplier", "salt_mM", "voltage_mV"],
            "access_geometry_fA_per_eta": ["radius_nm", "access_multiplier", "salt_mM", "voltage_mV"],
            "equal_noise_salt_contrast": ["salt_mM"],
            "reference_salt_contrasts": ["nonreference_salt_mM", "salt_mM"],
        },
        "reference": {"salt_mM": REFERENCE_SALT_MM, "absolute_command_mV": COMMAND_SCALE_MV},
        "scale_definition": "Multiply mean_fA_per_scale by a signed amplitude expressed in fA at 100 mM and either 50 mV polarity. Shape is normalized within salt to one at either 50 mV polarity. Salt weight is the 50 mV response at each salt relative to 100 mM. All mechanism arrays here are even-current coordinates at zero electrode offset.",
        "mechanism_recipes": {
            "stage3_rectification": "The parity-even difference of Stage 3 rectifying and symmetric pore discrepancies at zero physical wall amplitude. This is the one design family. Its signed reference amplitude can be fitted as a nuisance.",
            "flat_salt_amplitude": "Stage 3 voltage shapes normalized within each salt, with the same 50 mV nuisance amplitude at all salts.",
            "saturating_salt_amplitude": "Stage 3 voltage shapes with a deliberately declared saturation law c/(c + 100 mM); 100 mM is an assumed half-response scale.",
            "quartic_voltage_shape": "Stage 3 between-salt 50 mV responses, with within-salt shape (Vcmd/50 mV)^4.",
            "access_voltage_quadratic": "An illustrative asymmetric access drop uses Vcmd=Vpore+R I-eta*(R I)^2/(50 mV). At eta=0, the local derivative is terminal dI/dV times (R I)^2/(50 mV), evaluated at the Stage 3 uniform-wall baseline and symmetrized in command. The main signature uses nominal radius and nominal Hall multiplier; an array retains all bank geometries. This is a synthetic voltage-dependent access stress, not a resolved access calculation or experimental fit.",
        },
        "wall_collision": "For each geometry and signed wall hypothesis let the counterfeit equal parity-even(current at that amplitude) minus parity-even(uniform current). Added to the uniform-wall even observations, its signature is exactly the alternative by construction. This establishes a limitation for the chosen parity-even readouts when a matching nuisance is allowed. It supplies no physical probability, and the odd signed-current coordinates may differ.",
        "salt_contrast_definition": "Normalize the nominal largest signed wall mirror half-contrast at 50 mV by its 100 mM value. Project that direction orthogonally to the design rectification salt vector. The resulting unit Euclidean vector is an equal-noise single-bias screening calculation; it does not choose or optimize the clock-constrained acquisition. The two reference contrasts separately subtract each nonreference salt's design ratio times the 100 mM readout.",
        "scope": "The held-out mechanism parameters are fixed alternative scenarios. All signatures share the Step 2 and Step 3 numerical base and represent no new PNP solves, device measurements, or physical prevalence estimates. Added mechanism current is defined in the parity-even terminal channel. An independent design estimator must account for its own noise, nuisance projection, and clock budget.",
        "salt_weight_by_mechanism": dict(zip(NAMES, salt_weight.tolist())),
        "wall_mirror_half_contrast_fA_at_50mV": largest_wall.tolist(),
        "wall_nominal_salt_weight": wall_weight.tolist(),
        "equal_noise_salt_contrast": equal_noise_contrast.tolist(),
        "checks": {
            "stage3_reference_amplitude_fA": float(stage3_scale),
            "discarded_odd_component_in_stage3_rectification_fA": float(np.max(np.abs(original_delta - even(original_delta)))),
            "maximum_even_collision_error_fA": collision_error,
            "maximum_unmatched_odd_wall_component_fA": uncollided_odd_amplitude,
            "access_nonlinear_root_cases": resistances.size * len(commands),
            "maximum_access_root_baseline_error_fA": access_baseline_error,
            "maximum_access_root_linearized_error_fA_per_reference_fA": access_local_error,
        },
    }
    (output / "mechanisms.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(NAMES)} mechanism signatures and {wall_signature.shape[0] * wall_signature.shape[1]} geometry collision families.")
    print(f"Wall and design rectification salt ratios: {wall_weight.round(5)}, {stage3_weight.round(5)}.")


if __name__ == "__main__":
    main()
