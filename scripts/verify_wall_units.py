#!/usr/bin/env python3
"""Verify the physical wall charge convention in the corrected CPC solver."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

SOURCE_DOI = "10.1016/j.jcp.2020.109915"
MAXWELL_SOURCE = "https://faculty.ece.illinois.edu/rao/emlectures/Electric/Maxell/Maxell/data/notes.htm"


def _wall_scale(radius_m, permittivity_F_m, thermal_voltage_V):
    factors = np.asarray((radius_m, permittivity_F_m, thermal_voltage_V), dtype=float)
    if factors.shape != (3,) or not np.all(np.isfinite(factors)) or np.any(factors <= 0):
        raise ValueError("Radius, liquid permittivity and thermal voltage must be positive finite scalars.")
    radius_m, permittivity_F_m, thermal_voltage_V = factors
    return radius_m / (permittivity_F_m * thermal_voltage_V)


def _checked_charge(value):
    result = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError("Wall charge must be finite.")
    return result


def sigma_to_wall_q(sigma_C_m2, radius_m, permittivity_F_m, thermal_voltage_V):
    """Convert physical surface charge (C/m²) to d(φ/V_T)/d(r/R)."""
    return _checked_charge(sigma_C_m2) * _wall_scale(radius_m, permittivity_F_m, thermal_voltage_V)


def wall_q_to_sigma(q, radius_m, permittivity_F_m, thermal_voltage_V):
    """Convert the dimensionless liquid-outward derivative to C/m²."""
    return _checked_charge(q) / _wall_scale(radius_m, permittivity_F_m, thermal_voltage_V)


def checked_references(query_index):
    records = [{
        "source": MAXWELL_SOURCE,
        "locator": "Equations 1.44c and 1.45c",
        "support": "Normal-displacement jump equals the free interfacial charge with the normal orientation stated for the two media.",
    }, {
        "source": f"https://doi.org/{SOURCE_DOI}",
        "support": "An independent PNP finite-element precedent for explicit membrane surface charge. The sign of the CPC wall input is derived directly, not transferred from another code's convention.",
    }]
    if query_index:
        import requests

        response = requests.get(
            f"https://api.openalex.org/works/https://doi.org/{SOURCE_DOI}",
            params={"select": "id,doi,title,publication_year"}, timeout=15,
        )
        response.raise_for_status()
        item = response.json()
        if item["doi"].lower() != f"https://doi.org/{SOURCE_DOI}":
            raise RuntimeError("OpenAlex returned a mismatched DOI for the cited PNP reference.")
        records[1]["openalex_status"] = response.status_code
        records[1]["openalex_record"] = item
    return records


def check_equilibria(config, sigma_magnitude_C_m2):
    from pnp_da_pinn.conservative import ConservativePNP, physical_current
    from pnp_da_pinn.grid import make_grid
    from pnp_da_pinn.scales import FARADAY
    from pnp_da_pinn.sg_solver import annular_control_volume_weights

    thermal_V = config.scales.thermal_voltage_V
    epsilon = config.scales.permittivity_F_m
    axial_length_m = config.geometry.length_nm * 1e-9
    equilibrium = replace(config, physics=replace(config.physics, applied_voltage_V=0.0))
    rows = []
    for radius_nm in (3.0, 5.0, 8.0):
        radius_m = radius_nm * 1e-9
        geometry = replace(equilibrium.geometry, radius_nm=radius_nm, nr=21, nz=61)
        case = replace(equilibrium, geometry=geometry)
        grid = make_grid(geometry)
        annular_weights = annular_control_volume_weights(grid)
        area_weights_m2 = 2 * np.pi * radius_m**2 * annular_weights
        segment_m = axial_length_m * grid.dz
        active_wall_area_m2 = 2 * np.pi * radius_m * segment_m * (grid.z.size - 2)
        for sigma in (-sigma_magnitude_C_m2, sigma_magnitude_C_m2):
            q = float(sigma_to_wall_q(sigma, radius_m, epsilon, thermal_V))

            # Manufactured dimensional Poisson field, φ=A(r/R)^2. For this
            # linear verification problem, the source is entirely prescribed.
            phi_amplitude_V = sigma * radius_m / (2 * epsilon)
            manufactured_phi = phi_amplitude_V * grid.rr**2
            rho_C_m3 = -2 * sigma / radius_m
            rho_scale = FARADAY * case.physics.bulk_concentration_mol_m3
            fixed_charge = np.full(grid.shape, rho_C_m3 / rho_scale)
            manufactured = ConservativePNP(grid, case.scales.poisson_coupling, 0, q, fixed_charge)
            manufactured.load[:, 0] = manufactured_phi[:, 0] / thermal_V
            manufactured.load[:, -1] = manufactured_phi[:, -1] / thermal_V
            linear_solution_V = thermal_V * manufactured.poisson_lu.solve(
                manufactured.load.ravel()
            ).reshape(grid.shape)
            manufactured_phi_error_V = float(np.max(np.abs(linear_solution_V - manufactured_phi)))
            if manufactured_phi_error_V > 2e-12:
                raise RuntimeError("The manufactured dimensional wall flux failed.")

            solver = ConservativePNP(grid, case.scales.poisson_coupling, 0, q)
            solution = solver.solve(tolerance=2e-12)
            if not solution.converged:
                raise RuntimeError(f"Charged equilibrium failed at R={radius_nm} nm.")
            phi_V = thermal_V * solution.psi
            # At the two axial ends, D·n=-ε∂φ/∂n. The interior FV region
            # covers the segments between the first and last non-boundary faces.
            outward_axial_dphi_V_m = ((phi_V[:, 0] - phi_V[:, 1]) +
                                        (phi_V[:, -1] - phi_V[:, -2])) / segment_m
            axial_displacement_charge_C = -epsilon * float(area_weights_m2 @ outward_axial_dphi_V_m)
            mobile_charge_C = rho_scale * segment_m * float(area_weights_m2 @ (
                solution.c_plus[:, 1:-1] - solution.c_minus[:, 1:-1]
            ).sum(axis=1))
            prescribed_wall_charge_C = sigma * active_wall_area_m2
            recovered_sigma_C_m2 = (axial_displacement_charge_C - mobile_charge_C) / active_wall_area_m2
            relative_gauss_error = abs(recovered_sigma_C_m2 - sigma) / abs(sigma)
            mid = grid.z.size // 2
            wall_mid_phi_V = float(phi_V[-1, mid])
            wall_mid_cation = float(solution.c_plus[-1, mid])
            wall_mid_anion = float(solution.c_minus[-1, mid])
            zero_bias_current_max_A = float(np.max(np.abs(physical_current(solution, grid, case))))
            if (relative_gauss_error > 2e-7 or zero_bias_current_max_A > 5e-21
                    or wall_mid_phi_V * sigma <= 0
                    or (wall_mid_cation - wall_mid_anion) * sigma >= 0):
                raise RuntimeError(f"Dimensional Gauss or Boltzmann sign check failed at R={radius_nm} nm.")
            rows.append({
                "radius_nm": radius_nm, "sigma_prescribed_C_m2": sigma,
                "wall_q_dimensionless": q, "sigma_recovered_gauss_C_m2": recovered_sigma_C_m2,
                "gauss_relative_error": relative_gauss_error,
                "active_wall_area_m2": active_wall_area_m2,
                "prescribed_wall_charge_C": prescribed_wall_charge_C,
                "axial_displacement_charge_C": axial_displacement_charge_C,
                "mobile_charge_C": mobile_charge_C,
                "wall_mid_potential_V": wall_mid_phi_V,
                "wall_mid_cation_relative_to_bath": wall_mid_cation,
                "wall_mid_anion_relative_to_bath": wall_mid_anion,
                "max_zero_bias_current_A": zero_bias_current_max_A,
                "manufactured_phi_max_error_V": manufactured_phi_error_V,
                "fixed_point_residual_inf": solution.residual,
            })
    return rows


def main():
    from forward_preflight import CONFIG_PATH, SOURCE_URL, verify_repository

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--query-index", action="store_true", help="Verify the indexed PNP reference via OpenAlex.")
    parser.add_argument("--output", type=Path, default=Path("results/step02/wall_units.json"))
    args = parser.parse_args()
    repo = args.repo.resolve()
    revision = verify_repository(repo)
    sys.path.insert(0, str(repo / "src"))
    from pnp_da_pinn.config import load_config

    config = load_config(repo / CONFIG_PATH)
    epsilon = config.scales.permittivity_F_m
    thermal_V = config.scales.thermal_voltage_V
    pilot_sigma = float(wall_q_to_sigma(-0.01, 5e-9, epsilon, thermal_V))
    rows = check_equilibria(config, abs(pilot_sigma))
    report = {
        "source": {
            "repository": SOURCE_URL, "revision": revision, "configuration": CONFIG_PATH.as_posix(),
            "corrected_wall_load": f"{SOURCE_URL}/blob/{revision}/src/pnp_da_pinn/conservative.py#L48",
            "legacy_sign_note": f"{SOURCE_URL}/blob/{revision}/docs/numerical_solver_notes.md#L91",
        },
        "wall_convention": {
            "normal": "n points outward from liquid into solid, radially for the cylinder.",
            "maxwell_jump": "n·(D_solid-D_liquid)=σ and D_liquid=-ε_liquid∇φ. In the one-sided model n·D_solid=0, so σ=ε_liquid ∂φ/∂n.",
            "dimensionless_input": "ψ=φ/V_T and r̃=r/R. Thus q=∂ψ/∂r̃=σR/(ε_liquid V_T). A physical sign extends to situations with nonzero solid flux only after incorporating that flux in the displacement jump.",
            "code": "The discrete negative Laplacian moves a prescribed outward derivative into the positive load term radial_metric*q/w_last.",
            "historical_disagreement": "The historical SG solver notes write a minus sign when mapping q to σ. That expression is inconsistent with the stated q radial derivative under this liquid-outward, zero-solid-flux convention.",
            "change_radius": "For a fixed physical σ and fixed material/temperature, update q linearly with R. Holding q fixed instead changes σ in inverse proportion to R.",
        },
        "material": {"temperature_K": config.physics.temperature_K, "relative_permittivity": config.physics.relative_permittivity,
                     "thermal_voltage_V": thermal_V, "liquid_permittivity_F_m": epsilon,
                     "bulk_salt_mM": config.physics.bulk_concentration_mol_m3},
        "pilot_at_5_nm": {"nominal_q": -0.01, "nominal_sigma_C_m2": pilot_sigma,
                          "nominal_sigma_mC_m2": 1000 * pilot_sigma},
        "checks": rows,
        "maxima": {"gauss_relative_error": max(row["gauss_relative_error"] for row in rows),
                   "manufactured_phi_max_error_V": max(row["manufactured_phi_max_error_V"] for row in rows),
                   "zero_bias_current_A": max(row["max_zero_bias_current_A"] for row in rows)},
        "gauss_balance": "D_axial_out·A - Q_wall = Q_mobile, with a prescribed liquid-wall outward displacement D_n=-σ and active axial wall cells. Axial reservoir displacement is included.",
        "evidence_scope": "This verifies the interpretation of a flux boundary in the corrected, ideal, constant-permittivity, one-sided model. It does not measure a material's surface charge, infer charge in a dielectric-solid model, or generalize this radial scaling to tapered geometry.",
        "references": checked_references(args.query_index),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Six physical sign/radius cases verified. q=-0.01 gives sigma={pilot_sigma:.8g} C/m² at 5 nm.")
    print(json.dumps(report["maxima"], indent=2))


if __name__ == "__main__":
    main()
