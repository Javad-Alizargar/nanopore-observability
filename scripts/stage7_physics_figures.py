"""Assemble manuscript Figures 1, 2 and S1 from the verified forward results."""

import csv
from functools import partial
import json

from terminal_forward import group_curves, load_numeric
from stage7_figure_io import ROOT, render

from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


PREFLIGHT = "results/step01/forward_preflight.json"
CURRENT_CASES = "results/step01/forward_preflight.csv"
PILOT_SCREEN = "results/step01/pilot_panel_evidence.json"
WALL_UNITS = "results/step02/wall_units.json"
REFINEMENT = "results/step02/contrast_refinement.json"
TERMINAL = "results/step02/terminal_forward.json"
PORE_CURVES = "results/step02/pore_iv_curves.csv"
SERIES = "results/step02/series_access_scenarios.csv"
SENSITIVITY = "results/step02/terminal_sensitivity.json"
RANK = "results/step03/panel_evidence.json"
RANK_CELLS = "results/step03/benchmark_cells.csv"
TIGHT_RANK_CELLS = "results/step03/rank_sensitivity_cells.csv"
GRID = (41, 121)
SALT_COLORS = {10.0: "#176A9A", 100.0: "#C45B14", 1000.0: "#008166"}
NAVY, ORANGE, INK, GRAY = "#234F8C", "#C45B14", "#263547", "#758596"
GRIDLINE = "#DFE6EC"
PROFILES = {
    "uniform": (INK, "-", "Uniform"),
    "even_plus": (NAVY, "-", "Even +"),
    "even_minus": (NAVY, "--", "Even −"),
    "odd_plus": (ORANGE, "-", "Odd +"),
    "odd_minus": (ORANGE, "--", "Odd −"),
}
PAIR_STYLE = {"even_twin": ("s", "--", "Even pair"), "odd_mirror": ("o", "-", "Odd mirror pair")}
MODE_LABEL = {"odd": "Odd mirror", "fixed_even": "Fixed even"}


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def table(rows, fields):
    return {"columns": fields, "rows": [[row[field] for field in fields] for row in rows]}


def grid(ax):
    ax.grid(axis="y", linewidth=.65, color=GRIDLINE)
    ax.set_axisbelow(True)


def salt_legend(ax, **kwargs):
    handles = [Line2D([], [], color=color, lw=1.6, label=f"{salt:g} mM") for salt, color in SALT_COLORS.items()]
    return ax.legend(handles=handles, fontsize=8, **kwargs)


def pair_legend(ax, **kwargs):
    handles = [Line2D([], [], color=INK, marker=marker, linestyle=style, label=name, ms=4)
               for marker, style, name in PAIR_STYLE.values()]
    return ax.legend(handles=handles, fontsize=8, **kwargs)


def wall_profiles(ax, report, units):
    curve = report["curves"][0]
    source = units["pilot_at_5_nm"]
    scale = source["nominal_sigma_C_m2"] * 1e6 / source["nominal_q"]
    x = np.asarray(curve["wall_z_over_L"])
    profiles = {key: np.asarray(curve["wall_profiles_q"][key]) * scale for key in PROFILES}
    for key, (color, dash, label) in PROFILES.items():
        ax.plot(x, profiles[key], color=color, ls=dash, lw=1.45, label=label)
    means = {key: float(values.mean()) for key, values in profiles.items()}
    np.testing.assert_allclose(list(means.values()), source["nominal_sigma_C_m2"] * 1e6, atol=1e-10, rtol=0)
    np.testing.assert_allclose(profiles["odd_plus"], profiles["odd_minus"][::-1], atol=1e-10, rtol=0)
    grid(ax)
    ax.set(xlim=(0, 1), xlabel="Axial position, z/L", ylabel="Wall charge density (µC/m²)")
    ax.legend(loc="upper center", ncol=5, fontsize=7.8, bbox_to_anchor=(.5, -.20))
    return "Wall profiles with the same mean", (
        "Step 1 active wall nodes on the 41 × 121 grid, averaged with equal weight along the constant-radius cylinder. "
        r"At 5 nm, the signed input gives $\sigma=q\epsilon_{\mathrm{liq}}V_T/R$. The pilot even mode was centered on this grid."
    ), {"z_over_L": x, "charge_uC_m2": profiles, "mean_charge_uC_m2": means,
        "radius_nm": 5.0, "dimensionless_to_uC_m2_factor": scale}


def mobile_map(ax, report):
    record = report["representative_charge_map"]
    r, z = (np.asarray(record[key]) for key in ("r_over_R", "z_over_L"))
    matrix = np.asarray(record["net_charge_difference"])
    cutoff = report["design"]["near_wall_radius_fraction"]
    boundary = float(np.max(np.abs(matrix)))
    image = ax.pcolormesh(z, r, matrix, shading="nearest", cmap="RdBu_r",
                          norm=TwoSlopeNorm(vmin=-boundary, vcenter=0, vmax=boundary), rasterized=True)
    ax.axhline(cutoff, color=INK, lw=.8, ls="--")
    ax.text(.03, cutoff-.09, "Near-wall shell boundary", fontsize=8, color=INK,
            bbox={"facecolor": "white", "alpha": .86, "edgecolor": "none", "pad": 2})
    bar = ax.figure.colorbar(image, ax=ax, fraction=.049, pad=.025)
    bar.set_label("Mobile charge difference (normalized)")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Axial position, z/L", ylabel="Radial position, r/R")
    ax.text(.97, .055, f"{record['salt_mM']:g} mM, {record['voltage_mV']:+g} mV · Even− minus Even+", ha="right",
            transform=ax.transAxes, fontsize=8, bbox={"facecolor": "white", "alpha": .88, "edgecolor": "none", "pad": 2})
    radial_samples = np.arange(0, len(r), 4)
    axial_samples = np.arange(0, len(z), 6)
    return "Mobile charge changes inside the pore", (
        "The full 41 × 121 finite-volume field plots the normalized mobile (cation minus anion) concentration for "
        "pilot even− minus pilot even+. The dashed line marks the lower radial boundary of the shell used in the field norm. "
        "Audit data contain exact sampled pixels and extrema; the complete plotted grid is in the hashed source."
    ), {"salt_mM": record["salt_mM"], "pore_voltage_mV": record["voltage_mV"], "mesh_shape": matrix.shape,
        "full_grid_min": float(matrix.min()), "full_grid_max": float(matrix.max()), "shell_r_over_R_min": cutoff,
        "sample_r_over_R": r[radial_samples], "sample_z_over_L": z[axial_samples],
        "sample_mobile_difference": matrix[np.ix_(radial_samples, axial_samples)]}


def pore_iv(ax, cases, report):
    records = sorted(cases, key=lambda row: (row["salt_mM"], row["profile"], row["voltage_mV"]))
    for salt, color in SALT_COLORS.items():
        for profile in [key for key in PROFILES if key != "uniform"] + ["uniform"]:
            selected = [row for row in records if row["salt_mM"] == salt and row["profile"] == profile]
            is_uniform = profile == "uniform"
            ax.plot([row["voltage_mV"] for row in selected], [row["current_pA"] for row in selected],
                    ls="-", color=color, marker="o" if is_uniform else None, ms=3,
                    lw=1.6 if is_uniform else .65, alpha=1 if is_uniform else .49)
    grid(ax)
    ax.set_yscale("symlog", linthresh=8)
    ax.set_yticks([-1000, -100, -10, 0, 10, 100, 1000])
    ax.set(xlabel="Applied pore bias (mV)", ylabel="Mean axial current (pA)")
    salt_legend(ax, loc="upper left")
    return "Raw pore currents overlap within salt", (
        "All five wall profiles at each salt use direct 41 × 121 steady PNP solves with identical baths and fixed applied pore bias. "
        "Electromigration is included. Instrument offsets and time-varying drift are absent. The symlog scale preserves current sign and zero. "
        "Circles mark the uniform profile."
    ), {"points": table(records, ["salt_mM", "profile", "voltage_mV", "current_pA"]),
        "reservoir_boundary_conditions": report["design"]["boundary_conditions"],
        "forward_model_scope": report["design"]["limits"]}


def unresolved_pair(row, screening):
    return screening.get((row["salt_mM"], row["voltage_mV"], row["pair"])) is False


def signed_pair(ax, pairs, screening, mirror_closure):
    for salt, color in SALT_COLORS.items():
        for pair, (marker, dash, _) in PAIR_STYLE.items():
            selected = sorted((r for r in pairs if r["salt_mM"] == salt and r["pair"] == pair), key=lambda r:r["voltage_mV"])
            ax.plot([r["voltage_mV"] for r in selected], [r["current_difference_fA"] for r in selected],
                    color=color, ls=dash, marker=marker, ms=3.6, lw=1.4)
            unresolved = [r for r in selected if unresolved_pair(r, screening)]
            if unresolved:
                ax.scatter([r["voltage_mV"] for r in unresolved], [r["current_difference_fA"] for r in unresolved],
                           marker=marker, s=26, facecolor="white", edgecolor=color, linewidth=.95, zorder=4)
    grid(ax)
    ax.axhline(0, color=GRAY, linewidth=.65)
    ax.set_yscale("symlog", linthresh=0.035)
    ax.set_yticks([-.1, 0, .1, 1, 10, 100])
    ax.set_yticklabels(["−0.1", "0", "0.1", "1", "10", "100"])
    ax.set(xlabel="Applied pore bias (mV)", ylabel="Signed pair difference (fA)")
    pair_legend(ax, loc="upper center", ncol=2)
    return "Polarity separates the pilot contrasts", (
        r"For fixed left-to-right current orientation, the odd wall mirror pair gives $\Delta I_{\mathrm{mirror}}(V)=I_+(V)-I_-(V)$ "
        r"and $\Delta I_{\mathrm{mirror}}(V)=2I_{+,\mathrm{even}}(V)$, where $I_{+,\mathrm{even}}(V)=[I_+(V)+I_+(-V)]/2$. "
        "The signs label the wall modulation. The pilot even-wall contrast reverses sign with bias. "
        "The vertical symmetric-log scale is linear within ±0.035 fA and logarithmic in magnitude beyond that transition. "
        "Colors follow panel C. Open squares mark ±50 mV cases with unstable sign or contrast below ten times the largest recorded numerical shift."
    ), {"points": table(pairs, ["salt_mM", "pair", "voltage_mV", "current_difference_fA"]),
        "maximum_mirror_identity_roundoff_fA": mirror_closure,
        "flagged_points": [[r["salt_mM"],r["voltage_mV"],r["pair"]] for r in pairs if unresolved_pair(r, screening)]}


def field_vs_current(ax, pairs, screening):
    points = [r for r in pairs if r["voltage_mV"] > 0]
    for row in points:
        marker = PAIR_STYLE[row["pair"]][0]
        color = SALT_COLORS[row["salt_mM"]]
        unresolved = unresolved_pair(row, screening)
        ax.scatter(100 * row["relative_volume_charge_difference"], row["absolute_current_difference_fA"],
                   s=20 + row["voltage_mV"] * .62, marker=marker, facecolor="white" if unresolved else color,
                   alpha=.85, linewidths=.9 if unresolved else .35, edgecolors=color if unresolved else "white")
    grid(ax)
    ax.set_yscale("log")
    ax.set(xlabel="Near-wall mobile-charge difference (relative L², %)", ylabel="Absolute pair difference (fA)")
    salts = salt_legend(ax, loc="center", bbox_to_anchor=(.56,.56))
    ax.add_artist(salts)
    pair_legend(ax, loc="lower left", ncol=2)
    return "Similar field changes, different currents", (
        "For positive Step 1 biases at 41 × 121, compare equal-mean wall pairs. The field difference in cation minus anion concentration uses annular-volume "
        r"weights clipped to $r/R\ge0.8$ at active axial sites, relative to the plus-profile field norm. The current axis is $|I_+-I_-|$ in fA. "
        "Marker area increases with bias. Open squares mark +50 mV cases that failed the tenfold numerical screen in panel D."
    ), {"points": table(points, ["salt_mM", "pair", "voltage_mV", "relative_volume_charge_difference", "absolute_current_difference_fA"]),
        "flagged_points": [[r["salt_mM"],r["voltage_mV"],r["pair"]] for r in points if unresolved_pair(r, screening)]}


def fixed_mesh(ax, refinement):
    records = [r for r in refinement["rows"] if r["bias_mV"] == 50 and r["amplitude_fraction"] == .60
               and r["nominal_tolerance"] == 1e-10 and r["nz"] == 3*r["nr"]-2]
    meshes = sorted({(r["nr"], r["nz"]) for r in records})
    for salt in (100.0, 1000.0):
        for mode, marker in (("odd", "o"), ("fixed_even", "s")):
            points = sorted((r for r in records if r["salt_mM"] == salt and r["mode"] == mode), key=lambda r:r["nr"])
            contrast = np.asarray([r["signed_contrast_fA"] for r in points])
            ax.plot([meshes.index((r["nr"], r["nz"])) for r in points], abs(contrast), marker=marker,
                    color=SALT_COLORS[salt], markerfacecolor="white" if np.all(contrast < 0) else SALT_COLORS[salt],
                    ls="--" if mode == "fixed_even" else "-", lw=1.35, ms=4.4,
                    label=f"{MODE_LABEL[mode]}, {salt:g} mM")
    grid(ax)
    ax.set_yscale("log")
    ax.set_xticks(range(len(meshes)), [f"{r}×{z}" for r, z in meshes])
    ax.set(xlabel="Radial × axial nodes", ylabel="Absolute pore-current contrast (fA)", ylim=(4e-5, 180))
    ax.legend(loc="center", ncol=2, fontsize=7.8)
    return "Fixed-profile contrasts under refinement", (
        "Absolute signed mirror or fixed-even profile-pair contrasts at +50 mV pore bias and fraction magnitude 0.60. "
        "All plotted meshes request the same tolerance. Open markers indicate negative contrast. The 1,000 mM fixed-even endpoint failed the observed refinement screen."
    ), {"points": table(records, ["salt_mM", "mode", "nr", "nz", "signed_contrast_fA", "nominal_tolerance"]),
        "resolution_screen": [r for r in refinement["resolution_summary"] if r["bias_mV"] == 50]}


def voltage_division(ax, curves, terminal):
    rows = []
    for salt in SALT_COLORS:
        resistance = terminal["nominal_hall_series_ohm"][str(salt)]
        for voltage in np.linspace(-50, 50, 11):
            point = curves[salt, 5.0, 0.0].terminal(voltage/1000, resistance)
            pore = point["pore_bias_V"] * 1000
            access = point["ionic_current_A"] * resistance * 1000
            np.testing.assert_allclose(pore + access, voltage, atol=1e-11, rtol=0)
            rows.append({"salt_mM": salt, "command_mV": voltage, "pore_mV": pore, "access_mV": access,
                         "current_A": point["ionic_current_A"], "nominal_hall_ohm": resistance})
    center = [r for r in rows if r["salt_mM"] == 100]
    ax.plot([-50, 50], [-50, 50], color=GRAY, lw=.85, linestyle=":", label="Full command")
    ax.plot([r["command_mV"] for r in center], [r["pore_mV"] for r in center], "o-", color=NAVY, lw=1.55,
            markersize=3.1, label="Pore")
    ax.plot([r["command_mV"] for r in center], [r["access_mV"] for r in center], "s-", color=ORANGE, lw=1.55,
            markersize=3.1, label="Series access")
    grid(ax)
    ax.set(xlabel="Commanded voltage (mV)", ylabel="Signed voltage drop (mV)")
    ax.legend(loc="upper left", fontsize=8)
    return "Voltage divides across pore and access", (
        "Uniform wall at 100 mM and 5 nm radius, with zero offsets. Positive current is left to right. The gray diagonal is the imposed command. "
        r"The circuit uses $V_{\mathrm{cmd}}=V_p+IR_a$ and $R_a=(2R\kappa)^{-1}$ for the two equal Hall resistances in series. The access drop has the sign of $I$."
    ), table(rows, ["salt_mM", "command_mV", "pore_mV", "access_mV", "current_A", "nominal_hall_ohm"])


def access_response(ax, series):
    for salt, color in SALT_COLORS.items():
        rows = sorted((r for r in series if r["salt_mM"] == salt), key=lambda r:r["hall_multiplier"])
        ax.plot([r["hall_multiplier"] for r in rows], [r["odd_pair_contrast_fA"] for r in rows],
                color=color, marker="o", lw=1.45, ms=3.8)
    grid(ax)
    ax.axvline(1, color=GRAY, ls=":", lw=.95)
    ax.set(xlabel="Multiplier on ideal Hall resistance", ylabel="Odd mirror contrast at +50 mV (fA)")
    salt_legend(ax, loc="upper right")
    return "Access attenuates the wall signature", (
        "Compute I(f=+0.60)−I(f=−0.60) in fA at the same +50 mV terminal command, fixed physical wall mean and 5 nm radius. "
        "Markers show simulated contrasts for selected dimensionless multipliers m of the ideal symmetric two-sided Hall resistance m/(2Rκ). "
        "The vertical line is the ideal 1× reference."
    ), table(series, ["salt_mM", "hall_multiplier", "odd_pair_contrast_fA", "uniform_current_pA"])


def terminal_holdout(ax, terminal):
    checks = terminal["direct_terminal_holdouts"]
    for salt, color in SALT_COLORS.items():
        matched = [r for r in checks if r["salt_mM"] == salt]
        ax.plot([r["commanded_mV"] for r in matched], [1e6*r["relative_pair_error"] for r in matched],
                marker="o", color=color, lw=1.35, ms=4.5)
    grid(ax)
    ax.set_yscale("log")
    ax.set(xlabel="Commanded voltage (mV)", ylabel="Absolute relative contrast error (ppm)", xticks=[17, 37, 50])
    salt_legend(ax, loc="upper right")
    return "Terminal interpolation versus direct roots", (
        "Nine mirror-pair comparisons use 18 terminal roots, two for the signed f=±0.60 pair at each salt and command. "
        "The commands are 17, 37 and 50 mV at 5 nm radius and nominal Hall load. "
        "The interpolation and holdouts share salt, wall mode, 41 × 121 mesh, solver tolerance and zero offsets. Relative error divides absolute contrast error by the direct magnitude."
    ), {"records": checks, "terminal_roots": 2 * len(checks), "pnp_evaluations": sum(r["direct_solves"] for r in checks),
        "max_relative_error": terminal["maximum_relative_holdout_pair_error"],
        "pnp_solver_tolerance": terminal["solver_tolerance"], "solver_grid": terminal["grid"],
        "max_direct_balance_residual_V": terminal["maximum_direct_voltage_balance_residual_V"]}


def offset_competition(ax, sensitivity):
    rows = sensitivity["terminal_pair_summaries"]
    positions = np.arange(len(rows))
    wall = [r["half_pair_signal_fA"] for r in rows]
    offset = [abs(r["induced_even_signal_from_0p1mV_voltage_offset_fA"]) for r in rows]
    ax.vlines(positions, wall, offset, color="#C5CED8", lw=1.6)
    ax.scatter(positions, wall, color=NAVY, s=38, label="Wall mirror half-contrast", zorder=3)
    ax.scatter(positions, offset, color=ORANGE, marker="s", s=43, label="Illustrative +0.1 mV offset", zorder=3)
    grid(ax)
    ax.set_yscale("log")
    ax.set_xticks(positions, [f"{r['salt_mM']:g}" for r in rows])
    ax.set(xlim=(-.42, len(rows)-.58), xlabel="Salt (mM), ±50 mV commands", ylabel="Absolute even-current contribution (fA)")
    ax.legend(loc="upper left", fontsize=8)
    return "Electrode offset can imitate even signal", (
        r"At ±50 mV compare the magnitude of half the $f=\pm0.60$ terminal mirror contrast with the magnitude of the change in $[I(+50)+I(-50)]/2$ for the uniform wall. "
        "The illustrative +0.1 mV offset adds to each nominal command. Both use 5 nm radius and nominal two-sided access."
    ), rows


def projected_response(ax, sensitivity):
    rows = [r for r in sensitivity["conditional_projections"] if len(r["salt_mM"]) == 3]
    positions = np.arange(len(rows))
    groups = (("geometry_only", "Radius and access", GRAY, "D"),
              ("geometry_and_readout_offsets", "+ Current intercepts", NAVY, "o"),
              ("geometry_readout_and_electrode_offsets", "+ Electrode offsets", ORANGE, "s"))
    fields = []
    for i, (key, label, color, marker) in enumerate(groups):
        values = [r[key]["fraction_information_retained_iid"] for r in rows]
        ax.scatter(positions + (i-1)*.17, values, s=25, color=color, marker=marker, label=label, zorder=3)
        fields.append(key)
    rank_rows = [[r[key]["nuisance_rank"] for key in fields] for r in rows]
    if rank_rows != [[2, 5, 5], *([[2, 5, 6]] * 4)] or {r[key]["relative_svd_threshold"] for r in rows for key in fields} != {1e-8}:
        raise ValueError("The 2E caption no longer matches the source projection ranks or cutoff.")
    grid(ax)
    ax.set_xticks(positions, ["±50", "±50, 0", "±50, ±25", "±50, ±25, 0", "±50, ±25, ±10, 0"], fontsize=7.7)
    ax.set(xlabel="Commands per salt (mV), three salts", ylabel="Squared local response retained", ylim=(-.05, 1.17))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="upper center", ncol=3, fontsize=7.4)
    return "Nuisance columns consume local response", (
        "The plotted ratio divides the squared norm of the projected local odd-wall derivative by its unprojected squared norm under identity weighting. "
        "At relative SVD cutoff 10⁻⁸, nuisance rank is 2 for radius and access, "
        "5 after adding salt-specific current intercepts, and 6 with the electrode offsets. The ±50 mV-only pair remains at rank 5 when electrode offsets are added. "
        "Its nearly zero response reflects alignment with the current intercepts."
    ), {"scenarios": [{key:r[key] for key in ["plan", "salt_mM", "commands_mV", *fields]} for r in rows],
        "nuisance_ranks_by_schedule": rank_rows,
        "assumed_error_model": sensitivity["error_model"]}


ARM_LABELS = {
    "single_magnitude_pair": "±50",
    "single_magnitude_zero": "±50, 0",
    "two_magnitudes_zero": "±50, ±25, 0",
    "conventional_full_signed": "Full signed",
    "full_signed_independent_calibration": "Full signed + references",
}


def rank_response(ax, panel):
    rows = panel["data"]
    positions = np.arange(len(rows))
    primary = [r["endpoints"][0]["minimum_lower95"] for r in rows]
    sensitivity = [r["endpoints"][1]["minimum_lower95"] for r in rows]
    ax.hlines(positions, np.minimum(primary, sensitivity), np.maximum(primary, sensitivity), color="#C2CDD8", lw=1.5)
    ax.scatter(primary, positions-.055, s=36, color=NAVY, zorder=3, label="Relative SVD cutoff 10⁻⁸")
    ax.scatter(sensitivity, positions+.055, s=34, color=ORANGE, zorder=3, marker="s", label="Relative SVD cutoff 10⁻¹¹")
    ax.axvline(.8, ls=":", color=GRAY, lw=.9)
    ax.set_yticks(positions, [ARM_LABELS[r["arm"]] for r in rows])
    ax.set(xlim=(-.04, 1.06), ylim=(len(rows)-.5, -.5), xlabel="Worst one-sided 95% detection lower bound",
           ylabel="100 mM schedule (mV)")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="upper center", bbox_to_anchor=(.51,-.20), ncol=2, fontsize=7.6)
    return "Power depends on retained electrode rank", (
        "Held-out simulations of the 43.50 s Step 3 design use matched truth at 100 mM, independent 5 fA noise and the tested |A|=21.43 µC/m² endpoint. "
        "For each rank setting take the minimum one-sided 95% detection lower bound over two signs and three offsets. "
        "Power requires this value ≥80% (dotted line) and size requires the worst null upper bound ≤5%. "
        "The 10⁻¹¹ rank threshold retains the weak electrode direction with an unconstrained coefficient."
    ), rows


def gauss_check(ax, unit):
    rows = unit["checks"]
    for sign, color in ((-1, NAVY), (1, ORANGE)):
        points = sorted((r for r in rows if np.sign(r["sigma_prescribed_C_m2"]) == sign), key=lambda r:r["radius_nm"])
        ax.plot([r["radius_nm"] for r in points], [r["wall_q_dimensionless"] for r in points], marker="o", color=color,
                lw=1.45, label=f"{points[0]['sigma_prescribed_C_m2']*1e6:+.2f} µC/m²")
    grid(ax)
    ax.axhline(0, color=GRAY, lw=.7)
    ax.set(xlabel="Pore radius (nm)", ylabel="Dimensionless wall load, q", xticks=[3,5,8])
    ax.legend(loc="upper left", fontsize=8)
    ax.text(.97, .08, f"Max relative Gauss error {unit['maxima']['gauss_relative_error']:.1e}",
            transform=ax.transAxes, ha="right", fontsize=8)
    return "Gauss balance verifies the wall-load sign", (
        r"The interface normal points from liquid into solid. With zero normal displacement flux on the solid side, $q=\sigma R/(\epsilon_{\mathrm{liq}}V_T)$. "
        "Charge recovered by the finite-volume Gauss identity has the prescribed sign for all six cases."
    ), {"signed_checks": rows, "maximum_relative_gauss_error": unit["maxima"]["gauss_relative_error"],
        "convention": unit["wall_convention"]}


def conservation(ax, cases, report):
    shown = [r for r in cases if r["voltage_mV"] and r["axial_current_range_rel"] > 0]
    for salt, color in SALT_COLORS.items():
        points = [r for r in shown if r["salt_mM"] == salt]
        ax.scatter([abs(r["current_pA"]) for r in points], [r["axial_current_range_rel"] for r in points],
                   s=18, color=color, alpha=.73, linewidths=.3, edgecolors="white")
    tolerance = report["design"]["current_relative_tolerance"]
    absolute = report["design"]["current_absolute_tolerance_A"]
    if (tolerance, absolute) != (1e-9, 5e-21):
        raise ValueError("The S1B caption no longer matches the source conservation tolerances.")
    ax.axhline(tolerance, ls=":", lw=1.0, color=GRAY, label="Relative acceptance term")
    grid(ax)
    ax.set(xscale="log", yscale="log", xlabel="Absolute mean pore current (pA)", ylabel="Relative axial current span",
           ylim=(0.3*min(r["axial_current_range_rel"] for r in shown), 4*tolerance))
    handles = [Line2D([], [], color=color, marker="o", linestyle="", ms=4, label=f"{salt:g} mM")
               for salt,color in SALT_COLORS.items()]
    handles.append(Line2D([], [], color=GRAY, ls=":", label="Relative acceptance term"))
    ax.legend(handles=handles, loc="upper center", ncol=4, fontsize=7.5)
    return "Axial current is conserved across faces", (
        "For nonzero-bias, 41 × 121 direct Step 1 cases plot [max_axial I−min_axial I]/max_axial |I|. Positive current is left to right. "
        "With I in amperes the full acceptance rule is max_axial I−min_axial I ≤ max(10⁻⁹ max_axial |I|, 5×10⁻²¹ A). "
        "The dotted line shows the relative term."
    ), {"points": table(shown, ["salt_mM", "voltage_mV", "profile", "current_pA", "axial_current_range_rel"]),
        "relative_acceptance_term": tolerance, "absolute_acceptance_A": absolute}


def reflection(ax, report):
    shown = [r for r in report["reflection"] if (r["nr"],r["nz"]) == GRID and r["study"] == "main"
             and r["absolute_current_reflection_residual_fA"] > 0 and r["relative_reflection_field_error"] > 0]
    for salt, color in SALT_COLORS.items():
        points = [r for r in shown if r["salt_mM"] == salt]
        ax.scatter([r["relative_reflection_field_error"] for r in points], [r["absolute_current_reflection_residual_fA"] for r in points],
                   color=color, s=20, alpha=.78, linewidths=.4, edgecolors="white")
    grid(ax)
    ax.set(xscale="log", yscale="log", xlabel="Relative mobile-field reflection residual",
           ylabel="Absolute current reflection residual (fA)")
    salt_legend(ax, loc="lower right")
    return "Field and current satisfy axial reflection", (
        "On the 41 × 121 grid, pair each positive-bias solution with its spatially reflected wall and reversed voltage. "
        "The current residual is |I(V,σ)+I(−V,σ_reflected)| with the same left-to-right orientation in both terms. "
        "Logarithmic axes omit exact zero residuals."
    ), {"points": table(shown, ["salt_mM", "bias_mV", "profile", "mirror_profile", "relative_reflection_field_error",
                                  "absolute_current_reflection_residual_fA"]), "source_reflection_rule": report["design"]["reflection"]}


def stock_overlap(ax, refinement):
    rows = refinement["stock_overlap_checks"]
    positions = np.arange(len(rows))
    absolute = [r["absolute_contrast_change_fA"] for r in rows]
    current = [r["max_individual_current_shift_fA"] for r in rows]
    ax.scatter(positions - .13, absolute, marker="o", s=43, color=NAVY, label="Profile-pair contrast")
    ax.scatter(positions + .13, current, marker="s", s=43, color=ORANGE, label="Largest individual current")
    grid(ax)
    ax.set_yscale("log")
    ax.set_xticks(positions, [MODE_LABEL[r["mode"]] for r in rows])
    ax.set(xlim=(-.5, len(rows)-.5), ylim=(2e-9, 4e-7), ylabel="Absolute stock–split discrepancy (fA)",
           xlabel="1,000 mM and +50 mV, 41×121")
    ax.legend(loc="lower center", fontsize=8, ncol=2)
    return "Stock and neutral-split solvers agree", (
        "Four new PNP solves use the stock overlap condition of 1,000 mM, +50 mV, 41 × 121, f=±0.60 for each fixed odd/even mode, and tolerance 1e−10. "
        "Plot |ΔI_split−ΔI_stock| for each contrast and the largest |I_split−I_stock| among its two profiles. This is an observed solver overlap check."
    ), rows


def directional_refinement(ax, refinement):
    kinds = ("radial_only_from_base", "axial_only_from_base", "joint_from_base")
    rows = [r for r in refinement["comparisons"] if r["kind"] in kinds and r["bias_mV"] == 50]
    points = [(100.0, "odd"), (100.0, "fixed_even"), (1000.0, "odd"), (1000.0, "fixed_even")]
    for i, (salt, mode) in enumerate(points):
        match = [next(r for r in rows if r["kind"] == key and r["salt_mM"] == salt and r["mode"] == mode) for key in kinds]
        y = [100*r["absolute_contrast_change_fA"]/abs(r["old_contrast_fA"]) for r in match]
        marker = "o" if mode == "odd" else "s"
        ax.scatter(np.arange(len(kinds)) + (i-1.5)*.14, y, color=SALT_COLORS[salt], marker=marker, s=28,
                   label=f"{MODE_LABEL[mode]}, {salt:g} mM")
    grid(ax)
    ax.set_yscale("log")
    ax.set_xticks(range(len(kinds)), ["Radial only", "Axial only", "Joint"])
    ax.set(xlabel="Refinement from 41×121 nodes", ylabel="Absolute contrast change / |baseline contrast| (%)", ylim=(3.0e-8, 100))
    ax.legend(loc="lower right", fontsize=7.5, ncol=2)
    return "Axial and radial changes are separated", (
        "At +50 mV pore bias, refine the same analyte-free fixed wall family from 41 × 121 nodes to 81 × 121 radially, "
        "41 × 241 axially, or 81 × 241 jointly. Doubling subdivisions halves the step in each refined direction. "
        "The plotted percent divides the absolute change in signed pair contrast by the magnitude of its 41 × 121 baseline."
    ), table(rows, ["salt_mM", "mode", "kind", "old_grid", "new_grid", "old_contrast_fA", "absolute_contrast_change_fA"])


def solver_tolerance(ax, refinement):
    rows = [r for r in refinement["rows"] if r["amplitude_fraction"] == .6 and r["bias_mV"] == 50
            and (r["nr"],r["nz"]) in ((81,241),(121,361))]
    keys = sorted({(r["salt_mM"],r["nr"],r["mode"]) for r in rows}, key=lambda x:(x[0],x[1],x[2] == "fixed_even"))
    for i, (salt, radial, mode) in enumerate(keys):
        points = sorted((r for r in rows if (r["salt_mM"],r["nr"],r["mode"]) == (salt, radial, mode)),
                        key=lambda r:r["nominal_tolerance"], reverse=True)
        lo, hi = points
        ax.plot([i-.13,i+.13], [lo["max_solver_residual"],hi["max_solver_residual"]], color="#C2CDD8", lw=1.15)
        ax.scatter(i-.13, lo["max_solver_residual"], s=31, marker="o", color=NAVY, zorder=4)
        ax.scatter(i+.13, hi["max_solver_residual"], s=31, marker="s", color=ORANGE if hi["nominal_tolerance_met"] else "white",
                   edgecolors=ORANGE, zorder=4)
    grid(ax)
    ax.axhline(2.5e-12, color=GRAY, lw=.85, ls=":")
    ax.set_yscale("log")
    ax.set_xticks(range(len(keys)), [f"{salt:g}·{radial}\n{MODE_LABEL[mode]}" for salt,radial,mode in keys], fontsize=7.5)
    ax.set(xlabel="Salt (mM) · radial nodes, +50 mV", ylabel="Max potential correction (dimensionless)", ylim=(1.5e-13, 2.3e-11))
    handles = [Line2D([],[], marker="o", ls="", color=NAVY, label="Standard request"),
               Line2D([],[], marker="s", ls="", color=ORANGE, label="Tighter request"),
               Line2D([],[], marker="s", ls="", color=ORANGE, markerfacecolor="white", label="Fallback")]
    ax.legend(handles=handles, ncol=3, fontsize=7.5, loc="upper left")
    return "Tolerance requests and achieved residual", (
        "The standard requested tolerance is 1e−10 and the tighter request is 2.5e−12 (dotted line). "
        "The plotted diagnostic is the infinity norm of the dimensionless preconditioned potential fixed-point correction. "
        "The open marker identifies the finest odd solve that accepted the 2.5e−11 fallback. Pair-current changes are in the panel data."
    ), {"runs": table(rows, ["salt_mM", "nr", "nz", "mode", "nominal_tolerance", "accepted_tolerance",
                              "nominal_tolerance_met", "max_solver_residual", "signed_contrast_fA"]),
        "contrast_readback": [r for r in refinement["comparisons"] if r["kind"] in ("joint_tolerance", "finer_tolerance")]}


def verify_readbacks(cases, pairs, rank_panel):
    signed = {(r["salt_mM"],r["voltage_mV"],r["profile"]): float(r["current_A"]) for r in cases}
    if len(signed) != len(cases):
        raise ValueError("Duplicate forward curve case.")
    mirror_closure = 0.0
    for row in pairs:
        family, key = row["pair"].split("_")[0], (row["salt_mM"], row["voltage_mV"])
        difference = (signed[(*key, family+"_plus")] - signed[(*key, family+"_minus")]) * 1e15
        np.testing.assert_allclose(difference, row["current_difference_fA"], rtol=0, atol=1e-9)
        if family == "odd":
            reflected_plus = signed[(key[0], -key[1], "odd_plus")]
            mirror = (signed[(*key, "odd_plus")] + reflected_plus) * 1e15
            mirror_closure = max(mirror_closure, abs(difference - mirror))
    if mirror_closure > 2e-7:
        raise ValueError("The odd wall pair no longer closes under current reflection.")

    for endpoint, path in enumerate((RANK_CELLS, TIGHT_RANK_CELLS)):
        cells = [r for r in read_csv(path) if r["truth"] == "matched_nominal" and float(r["noise_fA"]) == 5
                 and float(r["rho"]) == 0 and abs(float(r["fraction"])) == .60]
        for row in rank_panel["data"]:
            matched = [float(cell["lower95"]) for cell in cells if cell["arm"] == row["arm"]]
            if len(matched) != row["endpoints"][endpoint]["sign_and_offset_cell_count"]:
                raise ValueError("Rank sensitivity readback lost a signed-offset cell.")
            np.testing.assert_allclose(min(matched), row["endpoints"][endpoint]["minimum_lower95"], rtol=0, atol=1e-14)
    return mirror_closure


def main():
    preflight, units, refinement, terminal, sensitivity, rank = map(
        read_json, (PREFLIGHT, WALL_UNITS, REFINEMENT, TERMINAL, SENSITIVITY, RANK))
    cases = [{**r, **{k:float(r[k]) if r[k] else None for k in ("salt_mM", "voltage_mV", "current_pA", "axial_current_range_rel")}}
             for r in read_csv(CURRENT_CASES) if r["study"] == "main" and (int(r["nr"]), int(r["nz"])) == GRID]
    pairs = [r for r in preflight["profile_pairs"] if r["study"] == "main" and (r["nr"], r["nz"]) == GRID]
    screening = {(r["salt_mM"],r["voltage_mV"],r["pair"]): r["passes_provisional_numerical_gate"]
                 for r in read_json(PILOT_SCREEN)["summary"]["three_grid_tolerance_gate"]}
    curves = group_curves(load_numeric(ROOT / PORE_CURVES))
    series = [{key: float(value) for key,value in row.items()} for row in read_csv(SERIES)]
    rank_panel = rank["panels"]["F"]
    mirror_closure = verify_readbacks(cases, pairs, rank_panel)
    render("1", "Wall-charge patterns and their pore-current signatures", [
        partial(wall_profiles, report=preflight, units=units), partial(mobile_map, report=preflight),
        partial(pore_iv, cases=cases, report=preflight), partial(signed_pair, pairs=pairs, screening=screening, mirror_closure=mirror_closure),
        partial(field_vs_current, pairs=pairs, screening=screening), partial(fixed_mesh, refinement=refinement),
    ], [PREFLIGHT, CURRENT_CASES, PILOT_SCREEN, WALL_UNITS, REFINEMENT])
    render("2", "Terminal current, offset sensitivity and nuisance alignment", [
        partial(voltage_division, curves=curves, terminal=terminal), partial(access_response, series=series),
        partial(terminal_holdout, terminal=terminal), partial(offset_competition, sensitivity=sensitivity),
        partial(projected_response, sensitivity=sensitivity), partial(rank_response, panel=rank_panel),
    ], [TERMINAL, PORE_CURVES, SERIES, SENSITIVITY, RANK, RANK_CELLS, TIGHT_RANK_CELLS])
    render("S1", "Numerical verification of the signed forward model", [
        partial(gauss_check, unit=units), partial(conservation, cases=cases, report=preflight),
        partial(reflection, report=preflight), partial(stock_overlap, refinement=refinement),
        partial(directional_refinement, refinement=refinement), partial(solver_tolerance, refinement=refinement),
    ], [PREFLIGHT, CURRENT_CASES, WALL_UNITS, REFINEMENT])


if __name__ == "__main__":
    main()
