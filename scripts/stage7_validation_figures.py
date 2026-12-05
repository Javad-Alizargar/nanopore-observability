"""Assemble the Step 7 figures on transport validation and attribution limits."""

import csv
import json
from collections import Counter
from functools import partial
from pathlib import Path

from stage6_reduced_transport import POISSON_TOLERANCE, TERMINAL_TOLERANCE_V
from stage7_figure_io import ROOT, render

import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
from scipy.stats import norm


BLUE = "#2e7298"
TEAL = "#218577"
PURPLE = "#8559a0"
ORANGE = "#b66b33"
RED = "#aa4b56"
GRAY = "#546171"
PALE = "#dce6ec"
GRID = "#e5e9ef"
SALTS = {10.0: BLUE, 100.0: TEAL, 1000.0: PURPLE}
ARMS = {
    "baseline_100mM_pm50_pair": "100 mM ±50",
    "baseline_three_salt_full_signed": "Three-salt sweep",
    "baseline_100mM_full_signed_rectification_control": "100 mM sweep + control",
    "candidate_0484": "Selected terminal",
    "candidate_0033": "Selected + control",
}
FIT_METHODS = {"calibrated": "Calibrated", "alias_admitting": "Admits alias"}
FIT_COLORS = {"calibrated": BLUE, "alias_admitting": ORANGE}
CONDITIONS = [(1.0, 0.0), (5.0, 0.0), (20.0, 0.0), (5.0, .3)]
SOLVERS = [
    ("cpc", "Fine 2D", "o", "-"),
    ("reduced", "Reduced 1D", "s", "--"),
]
SOURCE_PATHS = {
    "summary": Path("results/step06/validation_summary.json"),
    "odd": Path("results/step06/odd_numerical_check.json"),
    "pairs": Path("results/step06/paired_transport_cells.csv"),
    "pair_summary": Path("results/step06/paired_transport_summary.json"),
    "prior": Path("results/step05/inference_summary.json"),
    "reduced_csv": Path("results/step06/reduced_transport.csv"),
    "reduced_meta": Path("results/step06/reduced_transport.json"),
    "reduced_bank": Path("results/step06/reduced_transport.npz"),
    "fine_meta": Path("results/step05/forward_truth.json"),
    "fine_bank": Path("results/step05/forward_truth.npz"),
    "validation_csv": Path("results/step06/validation_cells.csv"),
    "protocol": Path("protocol/step06_independent_validation.json"),
}


def load(name):
    path = ROOT / SOURCE_PATHS[name]
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=.65)


def legend(ax, **kwargs):
    ax.legend(fontsize=8, handlelength=1.55, columnspacing=1.1, **kwargs)


def log_ticks(ax, values):
    ax.set_xscale("log")
    ax.set_xticks(values, [f"{x:g}" for x in values])
    ax.minorticks_off()


def salt_solver_legends(ax):
    from matplotlib.lines import Line2D

    salt_keys = [Line2D([], [], color=color, label=f"{salt:g} mM")
                 for salt, color in SALTS.items()]
    model_keys = [Line2D([], [], color=GRAY, marker=mark, ls=ls,
                         mfc="white" if source == "cpc" else GRAY,
                         ms=6 if source == "cpc" else 4, label=label)
                  for source, label, mark, ls in SOLVERS]
    return legend(ax, handles=salt_keys + model_keys, ncols=2, loc="best")


def model_curves(ax, rows, field, x, scale=1.0):
    for salt, color in SALTS.items():
        group = sorted((row for row in rows if row["salt_mM"] == salt), key=lambda row: row[x])
        for source, _, marker, line_style in SOLVERS:
            ax.plot([r[x] for r in group], [r[f"{source}_{field}"] / scale for r in group],
                    color=color, marker=marker, lw=1.35, ms=6 if source == "cpc" else 3.5, ls=line_style,
                    mfc="white" if source == "cpc" else color)
    salt_solver_legends(ax)


def uniform_current(ax, context):
    rows = [r for r in context["summary"]["cross_model_rows"] if r["geometry_index"] == 0 and r["fraction"] == 0]
    if len(rows) != 21:
        raise ValueError("The nominal uniform-wall comparison needs all 21 I–V conditions.")
    model_curves(ax, rows, "current_fA", "command_mV", scale=1000)
    ax.set_yscale("symlog", linthresh=1)
    ax.axhline(0, lw=.7, color=GRAY)
    ax.set_xticks([-50, -25, -10, 0, 10, 25, 50])
    ax.set(xlabel="Command voltage (mV)", ylabel="Signed terminal current (pA, symlog)")
    grid(ax)
    return (
        "Uniform-wall currents agree closely",
        "Nominal geometry at zero axial amplitude in both solvers. Convert fA to pA. The signed axis is linear within ±1 pA. "
        "These curves share the physical inputs and lumped access term. Agreement at the total-current scale does not test the smaller axial signature.",
        rows,
    )


def wall_response(ax, context):
    rows = [r for r in context["summary"]["cross_model_rows"] if r["geometry_index"] == 0 and r["command_mV"] == 50]
    if len(rows) != 21:
        raise ValueError("The even response needs every signed amplitude and salt.")
    model_curves(ax, rows, "even_contrast_fA", "amplitude_uC_m2")
    ax.axhline(0, lw=.75, color=GRAY)
    ax.set(xlabel="Signed wall coefficient (µC/m²)", ylabel="Even wall-current change (fA)")
    grid(ax)
    nr, nz = context["fine_meta"]["grid_cell_nodes_nr_nz"]
    axial = max(context["reduced_meta"]["coordinates"]["axial_cell_count"])
    return (
        "Axial charge changes the even current",
        "At nominal geometry subtract uniform-wall current in each solver and average the changes at ±50 mV. "
        "All seven physically signed amplitudes are retained, with A = σ₀f and negative σ₀. "
        f"The fine 2D CPC mesh is {nr} radial × {nz} axial finite-volume nodes. The reduced 1D model uses "
        f"{axial} axial cells and cross-section averaging, representing wall charge σ by volume charge 2σ/R. "
        "Lines connect sampled amplitudes.",
        {"fine_radial_axial_nodes": [nr, nz], "reduced_axial_cells": axial, "rows": rows},
    )


def terminal_error(ax, context):
    selected = [r for r in context["summary"]["cross_model_rows"] if r["command_mV"] != 0]
    rows = [{**r, "absolute_terminal_difference_fA": abs(r["reduced_current_fA"] - r["cpc_current_fA"])}
            for r in selected]
    amplitudes = sorted({r["amplitude_uC_m2"] for r in rows})
    for i, (salt, color) in enumerate(SALTS.items()):
        for geometry, marker in [(0, "o"), (1, "s")]:
            group = [r for r in rows if r["salt_mM"] == salt and r["geometry_index"] == geometry]
            ax.scatter([r["amplitude_uC_m2"] + .42 * (i - 1) for r in group],
                       [r["absolute_terminal_difference_fA"] for r in group], c=color,
                       marker=marker, s=14, alpha=.55)
        ax.scatter([], [], c=color, label=f"{salt:g} mM", s=15)
    ax.scatter([], [], c=GRAY, label="Nominal", marker="o", s=18)
    ax.scatter([], [], c=GRAY, label="Off-grid", marker="s", s=18)
    for size in [1.0, 5.0, 20.0]:
        ax.axhline(size, c=GRAY, ls=":", lw=.8)
        ax.text(.98, size, f"{size:g} fA SD", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=7.7, color=GRAY)
    ax.set_yscale("log")
    ax.set(xlabel="Signed wall coefficient (µC/m²)", ylabel="Absolute terminal-model difference (fA)")
    legend(ax, ncols=2, loc="upper left", bbox_to_anchor=(0, .72))
    grid(ax)
    return (
        "Absolute current differences stay small",
        "Each point is the absolute difference of total terminal current between models at equal signed amplitude, "
        "salt, nonzero command and geometry. Salt series are shifted by ±0.42 µC/m² for legibility. Dotted lines "
        "are assumed Step 6 plateau-mean noise levels, not numerical tolerances or hardware measurements.",
        {"amplitudes_uC_m2": amplitudes, "assumed_noise_fA": [1.0, 5.0, 20.0], "rows": rows},
    )


def odd_check(ax, context):
    checks = context["odd"]
    datasets = [
        ("2D direct vs interpolated", BLUE, "o", checks["cpc_direct"],
         lambda row: abs(row["direct_odd_change_fA"]), "absolute_error_fA"),
        ("1D 121 vs 241 cells", ORANGE, "s", checks["axial_mesh"],
         lambda row: abs(row["odd_change_fA_by_61_121_241_cells"][-1]), "absolute_finest_mesh_change_fA"),
    ]
    data = []
    for name, color, symbol, rows, current, error_key in datasets:
        positive = [row for row in rows if current(row) > 0 and row[error_key] > 0]
        ax.scatter([current(row) for row in positive], [row[error_key] for row in positive],
                   c=color, marker=symbol, s=31, alpha=.75, label=name)
        data.append({"comparison": name, "zero_values_not_on_log_axes": len(rows) - len(positive), "rows": rows})
    ax.set(xscale="log", yscale="log", xlabel="Absolute odd wall-current change (fA)",
           ylabel="Observed numerical change (fA)")
    legend(ax, loc="lower right")
    grid(ax, "both")
    return (
        "Small odd effects survive numerical checks",
        "At nominal and off-grid geometry and ±50 mV, odd wall responses from direct fine-2D terminal solutions are compared with the interpolated odd "
        "difference, using both endpoint signs. The independent axial series compares the two finest grids at "
        "10, 25 and 50 mV across both geometries, both endpoint signs and all salts. These are observed differences.",
        data,
    )


def locked_coverage(ax, context):
    summary = context["summary"]
    data = []
    matrix = np.zeros((len(ARMS), len(CONDITIONS)))
    for i, arm in enumerate(ARMS):
        for j, (noise, rho) in enumerate(CONDITIONS):
            rows = [r for r in summary["validation_rows"] if r["arm"] == arm and r["method"] == "calibrated"
                    and (r["noise_fA"], r["rho"]) == (noise, rho)]
            if len(rows) != 2:
                raise ValueError("The minimum requires both independent geometry cases.")
            matrix[i, j] = min(r["min_coverage_lower95"] for r in rows)
            data.append({"arm": arm, "noise_fA": noise, "rho": rho,
                         "minimum_lower95": matrix[i, j], "geometry_rows": rows})
    target = context["protocol"]["coverage_target"]
    color_norm = TwoSlopeNorm(vmin=min(float(matrix.min()), .94), vcenter=target, vmax=1)
    image = ax.imshow(matrix, interpolation="none", aspect="auto", cmap="RdBu", norm=color_norm)
    for (i, j), value in np.ndenumerate(matrix):
        rgb = image.cmap(color_norm(value))[:3]
        text_color = "#252844" if np.mean(rgb) > .6 else "white"
        ax.text(j, i, f"{100 * value:.3f}" + ("*" if value < target else ""), ha="center", va="center",
                color=text_color, fontsize=9)
    ax.set_yticks(range(len(ARMS)), list(ARMS.values()), fontsize=8)
    ax.set_xticks(range(len(CONDITIONS)), [f"{sd:g} fA\nρ = {rho:g}" for sd, rho in CONDITIONS])
    ax.set_xlabel("Minimum one-sided coverage lower bound (%)  ·  * Below 95%")
    ax.tick_params(length=0)
    return (
        "Frozen coverage transfers across solvers",
        "Each square is the minimum cellwise exact one-sided 95% lower bound over 84 independent-model cases "
        "per arm and covariance scenario. Each truth case uses 2,048 draws and the archived Step 5 cutoffs. "
        "Asterisk denotes a value below the 95% gate. This is not a simultaneous confidence rectangle or laboratory coverage.",
        {"cutoffs_frozen": summary["frozen_cutoffs_unchanged"], "target_coverage": target, "rows": data},
    )


def paired_stability(ax, context):
    rows = []
    for row in context["pairs"]:
        n = int(row["n"])
        both, fine, reduced, neither = [int(row[f"paired_{key}"]) for key in
                                      ("both_covered", "fine_only", "reduced_only", "neither_covered")]
        assert both + fine + reduced + neither == n
        assert both + fine == int(row["fine_cpc_covered"]) and both + reduced == int(row["reduced_covered"])
        rows.append({
            "arm": row["arm"], "truth": row["truth"], "noise_fA": float(row["noise_fA"]),
            "rho": float(row["rho"]), "amplitude_uC_m2": float(row["amplitude_uC_m2"]),
            "offset_mV": float(row["offset_mV"]), "rectification_scale_fA": float(row["rectification_scale_fA"]),
            "n": n, "fine_only": fine, "reduced_only": reduced, "both": both, "neither": neither,
            "center_separation_whitened": float(row["center_separation_whitened"]),
            "coverage_change_percentage_points": 100 * (reduced - fine) / n,
        })
    ax.axhline(0, c=GRAY, lw=.8, ls=":")
    for rho, color, marker, label in [(0, BLUE, "o", "IID"), (.3, ORANGE, "s", "AR(1)")]:
        group = [r for r in rows if r["rho"] == rho]
        ax.scatter([r["center_separation_whitened"] for r in group],
                   [r["coverage_change_percentage_points"] for r in group], c=color, s=13, marker=marker,
                   alpha=.4, linewidth=0, label=label)
    ax.set(xlabel="Separation of projected means (whitened units)",
           ylabel="Coverage change, 1D minus 2D (pp)")
    legend(ax, loc="upper right")
    grid(ax)
    return (
        "Paired coverage changes are small",
        "Fine and reduced solvers share the 2,048 standard Gaussian innovations in each of 1,680 cells. "
        "Each point is 100×(reduced-only minus fine-only coverage count)/2,048. Overlapping points are retained "
        "in the evidence. The projected center separation is measured at the identical shifted electrode state.",
        {"paired_source_summary": context["pair_summary"], "rows": rows},
    )


def alias_residual(ax, context):
    rows = [r for r in context["summary"]["cross_model_rows"] if r["geometry_index"] == 0 and r["fraction"] == -.6]
    commands = [-50, -25, -10, 0, 10, 25, 50]
    model_curves(ax, rows, "odd_contrast_fA", "command_mV")
    ax.axhline(0, c=GRAY, lw=1.0, ls=":")
    ax.set_xscale("linear")
    ax.set_xticks(commands)
    ax.set(xlim=(-55, 55), xlabel="Command voltage (mV, linear)", ylabel="Unshared signed current (fA)")
    grid(ax)
    return (
        "The counterpart matches the even current",
        "At zero electrode offset and the nominal positive physical wall coefficient (+21.43 µC/m²), the zero-contrast counterpart adds "
        "exactly the even part of the wall-minus-uniform response. The even residual is zero at every command "
        "by construction. Curves show the odd residual available only in the full signed vector. "
        "The constructed pair assigns identical reference means and covariance. Horizontal spacing follows numerical command voltage.",
        {"command_tick_positions_mV": commands, "x_scale": ax.get_xscale(), "rows": rows},
    )


def alias_labels(ax, context):
    alias = context["prior"]["alias_rows"]
    groups = [("candidate_0484", method) for method in FIT_METHODS]
    groups.extend(("candidate_0033", method) for method in FIT_METHODS)
    states = [
        ("both", "Both retained", TEAL),
        ("zero_only", "Zero only", "#acd9d0"),
        ("endpoint_only", "Endpoint only", RED),
        ("neither", "Neither", "#b6bdca"),
    ]
    packed = []
    for i, (arm, method) in enumerate(groups):
        lines = [r for r in alias if r["arm"] == arm and r["method"] == method and r["noise_fA"] == 5 and r["rho"] == 0]
        if len(lines) != 4:
            raise ValueError("The alias comparison needs both signs at both geometries.")
        n = sum(r["n"] for r in lines)
        b = sum(r["contains_both"] for r in lines)
        z = sum(r["contains_zero"] for r in lines) - b
        e = sum(r["contains_endpoint"] for r in lines) - b
        counts = dict(zip((k for k, _, _ in states), [b, z, e, n - b - z - e]))
        assert e == sum(r["unsupported_endpoint_attribution"] for r in lines)
        start = 0.0
        for key, label, color in states:
            width = counts[key] / n
            ax.barh(i, width, left=start, height=.62, color=color, label=label if i == 0 else None)
            start += width
        packed.append({"arm": arm, "method": method, "n": n, "counts": counts, "paired_cases": lines})
    labels = [f"{ARMS[arm]}\n{FIT_METHODS[method]}" for arm, method in groups]
    ax.set_yticks(range(len(labels)), labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("Fraction of coupled observations")
    legend(ax, ncols=2, loc="lower center", bbox_to_anchor=(.5, -.36))
    return (
        "Admitting the alias retains both labels",
        "Each row pools both signed endpoint amplitudes and the two fresh 2D geometries at 5 fA independent noise and zero electrode offset. "
        "For each tested zero–endpoint pair, the parity-even and blind-reference channels share the same simulated "
        "joint law and coupled draws. Endpoint-only retention vanishes after admitting this alias. Attribution "
        "remains unresolved when both labels survive. Some draws retain zero alone or neither of these two labels, "
        "and other amplitudes may remain.",
        packed,
    )


def signed_oracle(ax, context):
    rows = context["summary"]["signed_oracle_rows"]
    noises = [1.0, 5.0, 20.0]
    alpha = context["protocol"]["simple_pair"]["target_size"]
    data = []
    for model, color, label in [("fine_cpc", BLUE, "Fine 2D"), ("reduced", ORANGE, "Reduced 1D")]:
        raw, adjusted = [], []
        for sd in noises:
            cell = [r for r in rows if r["model"] == model and r["noise_fA"] == sd and r["rho"] == 0]
            if len(cell) != 20 or any(abs(r["even_power"] - alpha) > 1e-12 for r in cell):
                raise ValueError("Incomplete simple-pair or exact even comparison.")
            greatest_raw = max(cell, key=lambda r: r["raw_power"])
            greatest_gls = max(cell, key=lambda r: r["detrended_power"])
            data.append({"model": model, "noise_fA": sd, "max_raw": greatest_raw, "max_gls": greatest_gls,
                         "paired_rows": cell})
            raw.append(100 * (greatest_raw["raw_power"] - alpha))
            adjusted.append(100 * (greatest_gls["detrended_power"] - alpha))
        ax.plot(noises, raw, c=color, marker="o", ms=4.8, lw=1.45, label=f"{label}, raw")
        ax.plot(noises, adjusted, c=color, marker="s", mfc="white", ms=4.6, ls="--", lw=1.45,
                label=f"{label}, GLS residual")
    ax.axhline(0, c=GRAY, ls=":", lw=1, label="Even-only alias")
    log_ticks(ax, noises)
    ax.set(xlabel="Terminal plateau-mean noise SD (fA, IID)", ylabel="Maximum oracle power above 5% (pp)")
    legend(ax, loc="upper right")
    grid(ax)
    return (
        "Full signed current adds little separation",
        "At each solver and independent terminal-noise level, separately maximize the size-5% known-pair oracle "
        "power over 20 cases at zero electrode offset (five schedules, two geometries, both endpoint signs). All five schedules "
        "share a 153.50 s charged acquisition budget. GLS removes one unconstrained "
        "linear odd conductance direction per salt. The even-only counterpart is exactly at 5% for these pairs.",
        data,
    )


def species_cases(context):
    return [row for row in context["summary"]["species_rows"]
            if row["partition"] == "least_separation" and row["reference_noise_fA"] == 5]


def species_split(ax, context):
    rows = species_cases(context)
    if len(rows) != 4:
        raise ValueError("Expected four oriented species-reference cases.")
    x = np.arange(len(rows))
    ax.bar(x - .18, [r["counterfeit_total_even_fA"] for r in rows], width=.34,
           color=BLUE, label="Counterpart total even shift")
    ax.bar(x + .18, [r["wall_cation_change_fA"] for r in rows], width=.34,
           color=ORANGE, label="Wall cation shift")
    ax.axhline(0, c=GRAY, lw=.75)
    labels = []
    for row in rows:
        geometry = "Nominal" if row["geometry_index"] == 0 else "Off-grid"
        sign = "+" if row["amplitude_uC_m2"] > 0 else "−"
        labels.append(f"{geometry}, {sign}\nη* = {row['optimal_eta']:.4f}")
    ax.set_xticks(x, labels, fontsize=8.2)
    ax.set_xlabel("Geometry and physical wall-coefficient sign")
    ax.set_ylabel("Signed current shift at +50 mV (fA)")
    ax.set_ylim(-16, 20)
    legend(ax, loc="upper left")
    grid(ax)
    return (
        "Cation share can reproduce the added readout",
        "The nominal added readout is the change in cation electrical current at +50 mV and 100 mM, with zero electrode offset. A counterfeit "
        "can place fraction η of its prescribed total even current into that channel. For all four cases the "
        "least-separating η* lies inside [0,1] and cancels the signed cation difference exactly.",
        rows,
    )


def species_noise(ax, context):
    rows = context["summary"]["species_rows"]
    noises = sorted({r["reference_noise_fA"] for r in rows})
    partitions = [("eta_0.0", "η = 0", BLUE), ("eta_0.5", "η = 0.5", ORANGE),
                  ("eta_1.0", "η = 1", TEAL), ("least_separation", "Least favorable η", PURPLE)]
    summary = []
    for (identifier, label, color), symbol, line_style in zip(partitions, ["o", "s", "^", "D"], ["-", "--", "-.", ":"]):
        values = []
        for sd in noises:
            group = [r for r in rows if r["reference_noise_fA"] == sd and r["partition"] == identifier]
            assert len(group) == 4
            worst = min(group, key=lambda r: r["oracle_power"])
            values.append(worst["oracle_power"])
            summary.append({"partition": identifier, "reference_noise_fA": sd, "worst_pair": worst, "rows": group})
        ax.plot(noises, values, c=color, marker=symbol, ls=line_style, ms=4.6, lw=1.4, label=label)
    target_power = .8
    ax.axhline(target_power, ls=":", lw=1, c=GRAY)
    ax.text(.98, target_power, "80% power target", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=8, color=GRAY)
    log_ticks(ax, noises)
    ax.set(xlabel="Independent cation-reference SD (fA)", ylabel="Least pairwise oracle power")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylim(0, 1.04)
    legend(ax, loc="center left")
    grid(ax)
    return (
        "Species precision helps only for some splits",
        "Each point is the lowest size-5% known-pair oracle power across both orientations and geometries. "
        "The assumed 6 s cation reading replaces the paid reference slot on the 153.5 s schedule at zero electrode offset. The terminal "
        "SD is 5 fA IID. The least-favorable split is chosen separately for each pair.",
        summary,
    )


def species_partition_scan(ax, context):
    cases = species_cases(context)
    anchor_values = [r["optimal_eta"] for r in cases]
    eta = np.unique(np.r_[np.linspace(.45, .53, 401), anchor_values])
    sigma = [.01, .1, 1.]
    alpha, power = .05, .8
    data = []
    for sd, color in zip(sigma, [BLUE, ORANGE, PURPLE]):
        distance = np.array([
            np.hypot(row["raw_distance"], (row["wall_cation_change_fA"] - eta * row["counterfeit_total_even_fA"]) / sd)
            for row in cases
        ])
        probability = norm.cdf(norm.ppf(alpha) + distance).min(axis=0)
        ax.plot(eta, probability, c=color, lw=1.6, label=f"{sd:g}")
        data.append({"reference_noise_fA": sd, "minimum_oracle_power": probability})
    ax.axvspan(min(anchor_values), max(anchor_values), color="#ebdae1", zorder=0)
    ax.axhline(power, c=GRAY, lw=1, ls=":")
    ax.text(.98, power, "80% target", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=8, color=GRAY)
    ax.set(xlabel="Counterfeit cation fraction η", ylabel="Least pairwise oracle power")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylim(0, 1.04)
    legend(ax, loc="center left", bbox_to_anchor=(.02, .46), ncols=1,
           title="Assumed readout SD (fA)", title_fontsize=8)
    grid(ax)
    return (
        "A narrow partition range defeats the proxy",
        "Varying η recombines the stored zero-electrode-offset simulated means in a deterministic sensitivity scan. The grid has no probability "
        "weights. For each η and assumed independent readout standard deviation (SD), evaluate "
        r"$\Phi\bigl(\Phi^{-1}(0.05)+\sqrt{d_G^2+[(G_c-\eta G_e)/s_c]^2}\bigr)$ and take the minimum across the four pairs. "
        r"Here $d_G$ is the signed-terminal distance, $G_c$ and $G_e$ are the cation and total even-current shifts, and $s_c$ is the proxy SD. "
        "The narrow shaded interval contains their individual exact cation nulls.",
        {"eta": eta, "anchor_cases": cases, "curves": data},
    )


def runtime(ax, context):
    rows = context["summary"]["runtime_rows"]
    xs = np.arange(len(rows))
    for j, (key, title, color) in enumerate([
        ("setup", "Assay setup", BLUE), ("profile", "Profile 2,048 draws", ORANGE), ("sets", "Construct sets", TEAL)
    ]):
        median = np.array([r[f"{key}_ms_median"] for r in rows])
        lower = median - [r[f"{key}_ms_min"] for r in rows]
        upper = [r[f"{key}_ms_max"] for r in rows] - median
        ax.errorbar(xs + .22 * (j - 1), median, yerr=[lower, upper], fmt="o", capsize=2.5, ms=4.3,
                    color=color, label=title)
    ax.set_xticks(xs, [ARMS[r["arm"]].replace(" + ", "\n+ ") for r in rows], rotation=22, ha="right", fontsize=7.9)
    ax.set(yscale="log", ylabel="Wall time per operation (ms)")
    legend(ax, loc="lower center", bbox_to_anchor=(.5, 1), ncols=3)
    grid(ax)
    return (
        "Bank inference is timed separately",
        "Seven timed repetitions after warmup on the recorded local software platform. Dots are medians and "
        "whiskers span observed minima and maxima. Profile and set operations cover 2,048 simulated observations. "
        "These timings exclude forward solves and instrument acquisitions.",
        {"runtime_scope": context["summary"]["runtime_scope"], "rows": rows},
    )


def refinement_rate(ax, context):
    rows = []
    for row in context["odd"]["axial_mesh"]:
        first, middle, finest = row["odd_change_fA_by_61_121_241_cells"]
        rows.append({**row, "coarse_error_fA": abs(middle - first), "finer_error_fA": abs(finest - middle)})
    for salt, color in SALTS.items():
        selected = [r for r in rows if r["salt_mM"] == salt and r["coarse_error_fA"] > 0 and r["finer_error_fA"] > 0]
        ax.scatter([r["coarse_error_fA"] for r in selected], [r["finer_error_fA"] for r in selected],
                   c=color, s=27, alpha=.7, label=f"{salt:g} mM")
    low = min(x for r in rows for x in (r["coarse_error_fA"], r["finer_error_fA"]) if x > 0)
    high = max(x for r in rows for x in (r["coarse_error_fA"], r["finer_error_fA"]))
    ax.plot([low, high], [low, high], ls=":", lw=.8, color=GRAY, label="Equal changes")
    ax.set(xscale="log", yscale="log", xlabel="Absolute change, 61→121 cells (fA)",
           ylabel="Absolute change, 121→241 cells (fA)")
    legend(ax, loc="upper left")
    grid(ax, "both")
    return (
        "Odd current stabilizes under axial refinement",
        "Three nested axial-resolution calculations share the physical inputs and terminal operator. "
        "Compare consecutive absolute changes in the odd wall-mode current at each geometry, amplitude, "
        "salt and voltage. A smaller finer-grid change supports local stabilization without implying a certified bound.",
        rows,
    )


def solver_residuals(ax, context):
    from matplotlib.lines import Line2D

    raw = context["reduced_csv"]
    rows = [
        {"axial_cells": int(r["axial_cell_count"]), "salt_mM": float(r["salt_mM"]),
         "max_dimensionless_poisson_residual": abs(float(r["poisson_max_residual_dimensionless"])),
         "absolute_terminal_balance_residual_V": abs(float(r["terminal_balance_residual_V"]))}
        for r in raw
    ]
    metrics = [
        ("max_dimensionless_poisson_residual", "Poisson (dimensionless)", POISSON_TOLERANCE, "o", -.051),
        ("absolute_terminal_balance_residual_V", "Terminal balance (V)", TERMINAL_TOLERANCE_V, "s", .051),
    ]
    by_grid = sorted({r["axial_cells"] for r in rows})
    groups = []
    for salt_index, (salt, color) in enumerate(SALTS.items()):
        for i, cells in enumerate(by_grid):
            selected = [r for r in rows if r["axial_cells"] == cells and r["salt_mM"] == salt]
            assert len(selected) == 294
            for key, _, tolerance, marker, offset in metrics:
                values = np.array([r[key] for r in selected])
                low, med, high = np.quantile(values, [.05, .5, .95])
                x = i + (salt_index - 1) * .23 + offset
                ax.errorbar(x, med / tolerance, yerr=[[(med - low) / tolerance], [(high - med) / tolerance]],
                            color=color, fmt=marker, capsize=2.4, ms=4.4,
                            mfc=color if marker == "o" else "white", zorder=3)
                groups.append({
                    "salt_mM": salt, "axial_cells": cells, "n": len(values), "metric": key, "tolerance": tolerance,
                    "p05": low, "median": med, "p95": high, "maximum": values.max(),
                    "normalized_p05": low / tolerance, "normalized_median": med / tolerance,
                    "normalized_p95": high / tolerance, "exact_zero_count": np.count_nonzero(values == 0),
                })
    ax.axhline(1, c=GRAY, ls=":", lw=.8)
    ax.set_xticks(range(len(by_grid)), by_grid)
    ax.set_yscale("symlog", linthresh=1e-5)
    ax.set_yticks([0, 1e-5, 1e-4, 1e-3, 1e-2, .1, 1], ["0", "10⁻⁵", "10⁻⁴", "10⁻³", "10⁻²", "10⁻¹", "1"])
    ax.set_ylim(-2.5e-6, 2.6)
    ax.set(xlabel="Number of axial cells", ylabel="Absolute residual / solver tolerance")
    salt_keys = [Line2D([], [], color=color, label=f"{salt:g} mM") for salt, color in SALTS.items()]
    metric_keys = [Line2D([], [], color=GRAY, marker=marker, ls="none", label=label,
                          mfc=GRAY if marker == "o" else "white")
                   for _, label, _, marker, _ in metrics]
    legend(ax, handles=salt_keys + metric_keys, loc="lower center", bbox_to_anchor=(.5, 1), ncols=5)
    grid(ax)
    return (
        "Poisson and terminal balance residuals",
        "Circles divide each largest absolute dimensionless Poisson residual by 3×10⁻⁹. Hollow squares divide "
        "each absolute terminal voltage-balance residual in volts by 3×10⁻¹⁵ V. Dots and whiskers show median "
        "and 5th–95th percentiles over 294 terminal targets per grid and salt, including exact zeros. The symmetric-log axis "
        "is linear below 10⁻⁵ of tolerance and places zeros at zero. These are solver diagnostics.",
        {"quantiles": groups, "solver_rows": rows, "symlog_linear_fraction": 1e-5},
    )


def electrode_curvature(ax, context):
    rows = []
    systems = [("fine_bank", "Fine 2D", BLUE, "o"), ("reduced_bank", "Reduced 1D", ORANGE, "s")]
    for key, label, color, marker in systems:
        bank = context[key]
        offsets = bank["electrode_offset_mV"]
        z = np.flatnonzero(offsets == 0).item()
        for geometry, a, salt, v, oi in np.ndindex(bank["truth_shifted_mean_fA"].shape):
            if oi == z or bank["voltage_mV"][v] < 0:
                continue
            e = offsets[oi]
            signal = bank["truth_shifted_mean_fA"][geometry, a, salt]
            slopes = bank["truth_voltage_offset_fA_per_mV"][geometry, a, salt]
            delta = signal[:, oi] - signal[:, z] - e * slopes
            even_residual = .5 * (delta[v] + delta[len(delta) - 1 - v])
            rows.append({"solver": label, "geometry_index": geometry, "amplitude_uC_m2": bank["amplitude_uC_m2"][a],
                         "salt_mM": bank["salt_mM"][salt], "abs_command_mV": bank["voltage_mV"][v],
                         "offset_mV": e, "even_linearity_error_fA": float(even_residual)})
        selected = [r for r in rows if r["solver"] == label]
        salt_positions = {s: i for i, s in enumerate(SALTS)}
        x = [salt_positions[r["salt_mM"]] + (.08 if key == "reduced_bank" else -.08)
             + r["abs_command_mV"] * .0008 for r in selected]
        ax.scatter(x, [r["even_linearity_error_fA"] for r in selected], c=color, s=12,
                   marker=marker, alpha=.38, label=label)
    ax.axhline(0, lw=.7, c=GRAY)
    ax.set_xticks(range(len(SALTS)), [f"{salt:g}" for salt in SALTS])
    ax.set(xlabel="Salt concentration (mM)", ylabel="Even exact-offset minus linear change (fA)")
    legend(ax, loc="upper left")
    grid(ax)
    return (
        "Electrode-shift linearity is checked directly",
        "Subtract the zero-junction-shift current and the local linear response from each explicitly shifted "
        "terminal solution at ±0.075 mV. Then average the two bias polarities. Each point is one model, geometry, "
        "signed amplitude, salt, bias magnitude, and signed electrode offset. Horizontal displacements within a "
        "salt group separate solvers and bias magnitudes in categorical display coordinates. The local derivative "
        "comes from the same solver.",
        rows,
    )


def set_size(ax, context):
    summary = context["summary"]
    rows = []
    for i, (noise, rho) in enumerate(CONDITIONS):
        grouped = []
        for arm in ARMS:
            selected = [r for r in summary["validation_rows"] if r["arm"] == arm and r["method"] == "calibrated"
                        and (r["noise_fA"], r["rho"]) == (noise, rho)]
            mean = float(np.mean([r["mean_cardinality"] for r in selected]))
            grouped.append(mean)
            rows.append({"arm": arm, "noise_fA": noise, "rho": rho, "mean_cardinality": mean,
                         "off_geometry_and_nominal": selected})
        x = np.arange(len(ARMS)) + .13 * (i - 1.5)
        ax.scatter(x, grouped, s=30, c=[BLUE, TEAL, ORANGE, PURPLE][i], label=f"{noise:g} fA, ρ={rho:g}")
    labels = ["100 mM, ±50 mV" if arm == "baseline_100mM_pm50_pair" else name.replace(" + ", "\n+ ")
              for arm, name in ARMS.items()]
    ax.set_xticks(range(len(ARMS)), labels, rotation=22, ha="right", fontsize=8)
    ax.set(ylabel="Mean number of retained signed grid levels", ylim=(.9, 7.25))
    ax.set_yticks(np.arange(1, 8))
    legend(ax, ncols=4, loc="lower center", bbox_to_anchor=(.5, 1))
    grid(ax)
    return (
        "Calibrated sets can retain many charge levels",
        "Average number of retained signed grid levels in the locked calibrated confidence sets for each independent-model "
        "schedule/noise cell, averaging both geometries. The absolute-fit fallback retains all seven levels; "
        "the 100 mM ±50 mV pair is the rank-zero control and retains all seven levels, leaving charge unresolved. "
        "The plotted quantity is the count of discrete values.",
        rows,
    )


def absolute_fit_fallback(ax, context):
    rows = []
    for r in context["validation_csv"]:
        if r["method"] != "calibrated":
            continue
        n = int(r["n"])
        assert n == 2048
        flags = int(r["model_inadequate"])
        gain = int(r["covered"]) - int(r["raw_covered"])
        assert 0 <= gain <= flags
        rows.append({"arm": r["arm"], "truth": r["truth"], "noise_fA": float(r["noise_fA"]), "rho": float(r["rho"]),
                     "amplitude_uC_m2": float(r["amplitude_uC_m2"]), "offset_mV": float(r["offset_mV"]),
                     "rectification_scale_fA": float(r["rectification_scale_fA"]), "n": n,
                     "flag_count": flags, "coverage_gain_count": gain})
    colors = [GRAY, BLUE, TEAL, PURPLE, ORANGE]
    for (arm, label), color in zip(ARMS.items(), colors):
        frequencies = Counter((r["flag_count"], r["coverage_gain_count"]) for r in rows if r["arm"] == arm)
        counts = list(frequencies)
        ax.scatter([100 * a / 2048 for a, _ in counts], [100 * b / 2048 for _, b in counts],
                   c=color, s=[8 + 9 * np.sqrt(frequencies[key]) for key in counts], alpha=.55, label=label)
    high = max(r["flag_count"] * 100 / r["n"] for r in rows)
    ax.plot([0, high], [0, high], c=GRAY, lw=.85, ls=":")
    ax.set(xlabel="Absolute-fit flags per cell (%)", ylabel="Coverage added by fallback (pp)")
    legend(ax, ncols=2, loc="upper left")
    grid(ax)
    return (
        "Fit flags preserve coverage by abstaining",
        "For every independent-model calibrated cell, compare its absolute-fit flag rate with the increase in "
        "coverage from returning the full grid. Coverage increases by at most the flag rate (dotted identity). "
        "Marker size scales with the square root of the number of cells sharing the same two counts.",
        rows,
    )


def panel_functions(functions, context):
    return [partial(function, context=context) for function in functions]


def main():
    context = {key: load(key) for key in SOURCE_PATHS}
    script = Path(__file__).resolve().relative_to(ROOT)
    common = [script, Path("scripts/stage7_figure_io.py")]
    render("5", "Independent transport and numerical validation",
           panel_functions([uniform_current, wall_response, terminal_error, odd_check, locked_coverage, paired_stability], context),
           common + [SOURCE_PATHS[key] for key in
                     ("summary", "odd", "pairs", "pair_summary", "protocol", "fine_meta", "reduced_meta")])
    render("6", "Observational equivalence and measurement limits",
           panel_functions([alias_residual, alias_labels, signed_oracle, species_split, species_noise, species_partition_scan], context),
           common + [SOURCE_PATHS[key] for key in ("summary", "prior", "protocol")])
    render("S3", "Numerical precision, uncertainty, and runtime",
           panel_functions([runtime, refinement_rate, solver_residuals, electrode_curvature, set_size, absolute_fit_fallback], context),
           common + [Path("scripts/stage6_reduced_transport.py")] + [SOURCE_PATHS[key] for key in
                     ("summary", "odd", "reduced_csv", "reduced_bank", "fine_bank", "validation_csv")])


if __name__ == "__main__":
    main()
