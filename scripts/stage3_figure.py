"""Render the prespecified Step 3 benchmark and its per-panel evidence."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
FULL = "conventional_full_signed"
MATCHED = "matched_nominal"
SYMMETRIC = "symmetric_pore_discrepancy"
RECTIFYING = "rectifying_pore_discrepancy"
C_NOISE_FA = 5.0
STYLES = {
    "single_magnitude_pair": ("±50", "#666b78", "s", ":"),
    "single_magnitude_zero": ("±50, 0", "#a34c15", "h", (0, (4, 2))),
    "two_magnitudes_zero": ("±50, ±25, 0", "#00765b", "^", "-"),
    FULL: ("Full signed sweep", "#1a5791", "o", "-"),
    "full_signed_independent_calibration": ("Full + paid references", "#754293", "D", "-"),
}
GRID = "#dce1e7"
INK = "#222633"
NEUTRAL = "#677384"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_cells(path):
    float_columns = ("noise_fA", "rho", "offset_mV", "fraction", "amplitude_uC_m2", "rate", "lower95", "upper95")
    integer_columns = ("n", "rejected", "sign_correct", "reference_membership")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for field in float_columns:
            row[field] = float(row[field])
        for field in integer_columns:
            row[field] = int(row[field]) if row[field] else None
    return rows


def select(rows, **fields):
    return [row for row in rows if all(row[field] == value for field, value in fields.items())]


def single(rows, **fields):
    found = select(rows, **fields)
    if len(found) != 1:
        raise ValueError(f"Expected one summary row for {fields!r}; got {len(found)}.")
    return found[0]


def require_offsets(rows, offsets):
    actual = sorted(row["offset_mV"] for row in rows)
    if actual != sorted(offsets):
        raise ValueError(f"Missing or repeated voltage offset cells: {actual!r}; expected {offsets!r}.")


def heading(ax, panel, title, scope):
    ax.set_title(f"{panel}   {title}", loc="left", pad=23, fontsize=13, fontweight="semibold")
    ax.text(0, 1.018, scope, transform=ax.transAxes, ha="left", va="bottom", color=NEUTRAL, fontsize=8.5)


def line(ax, arm, x, y, **kwargs):
    label, color, marker, style = STYLES[arm]
    if label.startswith("±"):
        label += " mV"
    return ax.plot(x, y, label=label, color=color, marker=marker, ls=style, lw=1.65, ms=5, **kwargs)


def noise_axis(ax, noise):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(noise))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.minorticks_off()
    ax.set_xlim(min(noise) / 1.35, max(noise) * 1.35)
    ax.set_xlabel("Plateau-mean current SD (fA)")


def probability_axis(ax, upper):
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylim(0, upper)
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)


def plot_a(ax, context):
    title = "Equal charged acquisition time"
    heading(ax, "A", title, "100 mM · assumed middle timing scenario")
    schedules = context["schedules"]
    family = schedules["families"][schedules["primary_family"]]
    scenario = family["timing_scenarios"][schedules["reference_timing_scenario"]]
    budget = scenario["fixed_budget_seconds"]
    data = []
    for row, (arm, (name, color, _, _)) in enumerate(STYLES.items()):
        design = family["arms"][arm]
        timing = scenario["arms"][arm]
        terminal = timing["terminal_cost"]["total_seconds"]
        reference, idle = timing["independent_reference_cost_s"], timing["idle_padding_seconds"]
        ax.barh(row, terminal, color=color, height=0.58, alpha=0.92)
        if reference:
            ax.barh(row, reference, left=terminal, color="#a699b7", edgecolor="white", hatch="////", height=0.58)
        if idle:
            ax.barh(row, idle, left=terminal + reference, color="#dbe0e7", height=0.58)
        count = f"{design['terminal_count']} terminal"
        if design["independent_calibration_count"]:
            count += f" + {design['independent_calibration_count']} ref."
        ax.text(2.3, row, count, ha="left", va="center", color="white", fontsize=9, fontweight="medium")
        data.append({"arm": arm, "label": name, "terminal_count": design["terminal_count"],
                     "independent_reference_count": design["independent_calibration_count"],
                     "command_levels_mV": sorted({reading["command_mV"] for reading in design["terminal_sequence"]}),
                     "terminal_seconds": round(terminal, 9), "independent_reference_seconds": reference,
                     "idle_seconds": idle, "charged_seconds": timing["charged_seconds"],
                     "salt_exchange_count": timing["terminal_cost"]["salt_exchange_count"]})
    ax.axvline(budget, color=INK, lw=0.75, ls="--")
    ax.set_xlim(0, budget * 1.05)
    ax.set_yticks(range(len(STYLES)), [item[0] for item in STYLES.values()])
    ax.set_ylim(4.92, -.52)
    ax.set_xlabel("Charged time per 100 mM sweep (s)")
    ax.set_ylabel("Voltage protocol (mV)")
    ax.legend(handles=[Patch(facecolor="#a699b7", edgecolor="white", hatch="////", label="Paid reference"),
                       Patch(facecolor="#dbe0e7", label="Idle")], loc="lower left", ncols=2, fontsize=8)
    ax.text(budget * .985, .025, f"{budget:.1f} s", fontweight="semibold",
            transform=ax.get_xaxis_transform(), ha="right", va="bottom", color=NEUTRAL, fontsize=8)
    return title, "Assumed middle timing at prefilled 100 mM. The 43.5 s bars stack terminal acquisition, separately paid references and idle. The paid-reference schedule has 0.4 s idle. No salt is exchanged.", data


def plot_b(ax, context):
    title = "Held-out false-positive control"
    heading(ax, "B", title, "Matched truth · 100 mM · middle timing · independent noise")
    noise = context["noise"]
    target = context["protocol"]["target_size"]
    data = []
    for arm in STYLES:
        rows = [single(context["summary"], arm=arm, noise_fA=level, rho=0, truth=MATCHED) for level in noise]
        upper = [row["max_null_upper95"] for row in rows]
        line(ax, arm, noise, upper)
        for row in rows:
            nulls = select(context["cells"], arm=arm, noise_fA=row["noise_fA"], rho=0, truth=MATCHED,
                           amplitude_uC_m2=0)
            require_offsets(nulls, context["offsets"])
            worst = max(nulls, key=lambda cell: cell["upper95"])
            if (abs(worst["upper95"] - row["max_null_upper95"]) > 1e-12
                    or (worst["upper95"] <= target) != row["size_pass"]):
                raise ValueError("Panel B summary and held-out cells disagree on the worst null bound.")
            data.append({"arm": arm, "noise_fA": row["noise_fA"], "worst_offset_upper95": row["max_null_upper95"],
                         "worst_offset_mV": worst["offset_mV"], "worst_offset_rejections": worst["rejected"],
                         "n_per_offset": worst["n"], "size_pass": row["size_pass"],
                         "residual_dimension": row["residual_dimension"]})
    ax.axhline(target, color=NEUTRAL, lw=1, ls="--", label="5% gate")
    noise_axis(ax, noise)
    probability_axis(ax, max(target * 1.23, 1.13 * max(row["worst_offset_upper95"] for row in data)))
    ax.set_ylabel("Largest one-sided 95% upper bound\non null rejection")
    ax.legend(loc="upper right", fontsize=8, ncols=2, labelspacing=0.33, columnspacing=1.05)
    ax.text(.98, .044, "±50 mV pair: rank 0, cannot reject", transform=ax.transAxes,
            ha="right", color=NEUTRAL, fontsize=8.5)
    return title, "Matched truth, independent noise, 100 mM and middle timing. Markers are maxima of cellwise one-sided 95% Clopper–Pearson null-rejection bounds across three held-out electrode offsets. The null gate requires every bound ≤0.05. The rank-zero ±50 mV pair structurally cannot reject.", data


def plot_c(ax, context):
    title = "Detection across tested amplitudes"
    heading(ax, "C", title, "Full sweep · matched truth · 100 mM · middle timing · independent 5 fA noise")
    rows = select(context["cells"], arm=FULL, noise_fA=C_NOISE_FA, rho=0, truth=MATCHED)
    groups = defaultdict(list)
    for row in rows:
        if row["amplitude_uC_m2"]:
            groups[row["amplitude_uC_m2"]].append(row)
    if len(groups) != 2 * len(context["amplitudes"]):
        raise ValueError("Panel C requires all tested signed nonzero amplitudes at 5 fA.")
    data = []
    for amplitude, group in sorted(groups.items(), key=lambda item: abs(item[0])):
        require_offsets(group, context["offsets"])
        rate_row = min(group, key=lambda row: row["rate"])
        lower_row = min(group, key=lambda row: row["lower95"])
        data.append({"signed_amplitude_uC_m2": amplitude, "worst_offset_detection_rate": rate_row["rate"],
                     "minimum_one_sided_lower95": lower_row["lower95"], "worst_offset_mV": rate_row["offset_mV"],
                     "minimum_lower95_offset_mV": lower_row["offset_mV"], "n_per_offset": rate_row["n"],
                     "noise_fA": C_NOISE_FA, "arm": FULL})
    for sign, label, color, marker, pos in ((-1, "Negative coefficient", "#a34c15", "v", -0.19),
                                            (1, "Positive coefficient", "#1a5791", "^", 0.19)):
        series = [row for row in data if row["signed_amplitude_uC_m2"] * sign > 0]
        x = [abs(row["signed_amplitude_uC_m2"]) + pos for row in series]
        y = [row["worst_offset_detection_rate"] for row in series]
        lower = [rate - row["minimum_one_sided_lower95"] for rate, row in zip(y, series)]
        ax.errorbar(x, y, yerr=[lower, [0] * len(series)], label=label, color=color, marker=marker, ls="none",
                    ms=6, elinewidth=1.25, capsize=3)
    target = context["protocol"]["target_power"]
    ax.axhline(target, color=NEUTRAL, lw=1, ls="--", label="80% gate for lower bounds")
    probability_axis(ax, 1.045)
    ax.set_xticks(context["amplitudes"], [f"{value:.2f}" for value in context["amplitudes"]])
    ax.set_xlabel("Absolute wall-mode coefficient (µC/m²)")
    ax.set_ylabel("Worst-offset rejection rate")
    ax.legend(fontsize=8, loc="best", labelspacing=0.33)
    return title, "Full signed sweep, matched truth, 100 mM, middle timing and independent 5 fA noise. Markers give the worst-offset rejection rate for each physical sign. Whiskers reach the smallest cellwise one-sided 95% lower bounds over offsets. Both signs' whiskers must reach 80% for the tested amplitude to pass the power gate. Marks are shifted horizontally by ±0.19 µC/m² for legibility.", data


def gate_evidence(context, arm, level):
    cells = select(context["cells"], arm=arm, noise_fA=level, rho=0, truth=MATCHED)
    offsets = sorted(context["offsets"])
    null_cells = select(cells, amplitude_uC_m2=0)
    require_offsets(null_cells, offsets)
    null_upper = [row["upper95"] for row in sorted(null_cells, key=lambda row: row["offset_mV"])]
    size_pass = max(null_upper) <= context["protocol"]["target_size"]
    power_rows = []
    for amplitude in context["amplitudes"]:
        bounds = []
        for sign in (-1, 1):
            sign_cells = select(cells, amplitude_uC_m2=sign * amplitude)
            require_offsets(sign_cells, offsets)
            bounds.extend(row["lower95"] for row in sorted(sign_cells, key=lambda row: row["offset_mV"]))
        power_rows.append([amplitude, *bounds, min(bounds)])
    power_target = context["protocol"]["target_power"]
    passing = next((row[0] for i, row in enumerate(power_rows)
                    if size_pass and all(larger[-1] >= power_target for larger in power_rows[i:])), None)
    return null_upper, power_rows, size_pass, passing


def plot_d(ax, context):
    title = "Smallest tested coefficient passing gates"
    heading(ax, "D", title, "Matched truth · 100 mM · middle timing · independent noise")
    noise, amplitudes = context["noise"], context["amplitudes"]
    no_threshold_level = max(amplitudes) * 1.24
    data = []
    handles = []
    for index, (arm, (_, color, _, _)) in enumerate(STYLES.items()):
        rows = [single(context["summary"], arm=arm, noise_fA=level, rho=0, truth=MATCHED) for level in noise]
        x = [level * 10 ** ((index - 2) * 0.04) for level in noise]
        thresholds = [row["min_passing_amplitude_uC_m2"] for row in rows]
        label, _, marker, _ = STYLES[arm]
        handles.extend(ax.plot(x, thresholds, label=label, color=color, marker=marker, ls="", ms=5.5))
        for row, x_value, threshold in zip(rows, x, thresholds):
            null_upper, power_rows, size_pass, passing = gate_evidence(context, arm, row["noise_fA"])
            if size_pass != row["size_pass"] or passing != threshold:
                raise ValueError("Panel D size or discrete-power gate disagrees with the cellwise benchmark.")
            status = "passes"
            if threshold is None:
                status = "no_tested_level_passes" if size_pass else "null_gate_fails"
                mark = "^" if size_pass else "x"
                ax.scatter(x_value, no_threshold_level, marker=mark,
                           facecolors="none" if mark == "^" else color, edgecolors=color if mark == "^" else None,
                           s=30, lw=1.35, zorder=4)
            data.append({"arm": arm, "noise_fA": row["noise_fA"], "status": status,
                         "min_passing_amplitude_uC_m2": passing, "null_upper95_by_offset": null_upper,
                         "alt_lower95_by_amplitude": power_rows})
    ax.axhspan(max(amplitudes) * 1.12, no_threshold_level * 1.09, color="#eef1f5", zorder=0)
    ax.set_ylim(0, no_threshold_level * 1.10)
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)
    ax.set_yticks(amplitudes + [no_threshold_level], [f"{value:.2f}" for value in amplitudes] + ["No tested\nlevel passes"])
    noise_axis(ax, noise)
    ax.set_ylabel("Minimum tested |A| (µC/m²)")
    no_power = Line2D([], [], ls="", marker="^", mfc="none", color=NEUTRAL, label="No tested level passes")
    no_size = Line2D([], [], ls="", marker="x", color=NEUTRAL, label="Null gate fails")
    ax.add_artist(ax.legend(handles=handles, loc="center right", fontsize=8, ncols=2,
                            title="Voltage settings (mV)", title_fontsize=8,
                            labelspacing=0.4, columnspacing=1.05, handletextpad=0.55))
    statuses = [no_power]
    if any(row["status"] == "null_gate_fails" for row in data):
        statuses.append(no_size)
    ax.legend(handles=statuses, loc="lower right", fontsize=8, ncols=2, columnspacing=1.0)
    ax.text(.02, .05, r"Projection tolerance: $10^{-8}$", transform=ax.transAxes, color=NEUTRAL, fontsize=8)
    return title, "Matched truth, 100 mM, middle timing, independent noise and rank tolerance 10⁻⁸. Every null upper bound must be ≤0.05 and every alternative lower bound ≥0.80 at the reported and larger tested amplitudes. Bounds are one-sided 95% Clopper–Pearson, from benchmark_cells.csv. Null bounds follow offset order −0.1, 0, +0.1 mV. Alternative rows list |A| (µC/m²), three negative-sign bounds in that offset order, three positive-sign bounds, and the minimum of all six. Triangles indicate no passing tested level and crosses indicate null-gate failure. Horizontal offsets only separate protocols for display.", data


def plot_e(ax, context):
    title = "Rectification can trigger null rejection"
    heading(ax, "E", title, "Full signed sweep · 100 mM · middle timing · independent noise")
    definitions = ((MATCHED, "Matched null", "#1a5791", "o", "-"),
                   (SYMMETRIC, "Symmetric discrepancy", "#00765b", "^", "--"),
                   (RECTIFYING, "Rectifying discrepancy", "#a34c15", "D", "-"))
    noise = context["noise"]
    data = []
    for truth, label, color, marker, ls in definitions:
        maxima = []
        for level in noise:
            cells = select(context["cells"], arm=FULL, rho=0, noise_fA=level, truth=truth, amplitude_uC_m2=0)
            require_offsets(cells, context["offsets"])
            worst = max(cells, key=lambda row: row["rate"])
            maxima.append(worst["rate"])
            data.append({"truth": truth, "arm": FULL, "noise_fA": level, "max_null_rejection_rate": worst["rate"],
                         "worst_offset_mV": worst["offset_mV"], "maximum_upper95": max(row["upper95"] for row in cells),
                         "n_per_offset": worst["n"]})
        ax.plot(noise, maxima, color=color, label=label, marker=marker, ls=ls, lw=1.65, ms=5)
    ax.axhline(context["protocol"]["target_size"], color=NEUTRAL, lw=1, ls="--", label="5% reference")
    noise_axis(ax, noise)
    probability_axis(ax, 1.045)
    ax.set_ylabel("Worst-offset null rejection rate")
    ax.legend(fontsize=8, loc="best", ncols=2, columnspacing=1.0, labelspacing=0.33)
    ax.text(.98, .46, "Uniform wall in all three cases\nSimulated even pore-current term\n10 fA at |pore bias| = 50 mV, before terminal balance",
            transform=ax.transAxes, ha="right", color=NEUTRAL, fontsize=8.5)
    return title, "Full signed sweep, 100 mM, middle timing and independent noise. With matched-calibrated cutoffs, worst-offset means the largest observed rejection rate across the three held-out electrode offsets. All walls are uniform. The rectifying truth includes a simulated even pore-current term of 10 fA at |pore bias| = 50 mV, added before terminal balance.", data


def plot_f(ax, context):
    title = "Sensitivity to electrode nuisance rank"
    largest = max(context["amplitudes"])
    heading(ax, "F", title, f"Matched · 100 mM · middle timing · 5 fA independent · |A| = {largest:.2f} µC/m²")
    primary = context["primary_cutoff"]
    sensitivity = context["rank_cutoff"]
    primary_label = f"Primary (rel. {primary:.0e})"
    sensitivity_label = f"Rank sensitivity (rel. {sensitivity:.0e})"
    gate = context["protocol"]["target_power"]
    data = []
    for index, arm in enumerate(STYLES):
        endpoints = []
        for name, cutoff, cells, summary in (
            ("primary", primary, context["cells"], context["summary"]),
            ("rank_sensitivity", sensitivity, context["rank_cells"], context["rank_summary"]),
        ):
            criteria = {"arm": arm, "noise_fA": C_NOISE_FA, "rho": 0, "truth": MATCHED}
            rows = [row for row in select(cells, **criteria) if abs(row["amplitude_uC_m2"]) == largest]
            for sign in (-1, 1):
                require_offsets([row for row in rows if row["amplitude_uC_m2"] * sign > 0], context["offsets"])
            worst = min(rows, key=lambda row: row["lower95"])
            report = single(summary, **criteria)
            endpoint = {"scenario": name, "rank_relative_cutoff": cutoff,
                        "minimum_lower95": worst["lower95"], "corresponding_rejections": worst["rejected"],
                        "corresponding_signed_amplitude_uC_m2": worst["amplitude_uC_m2"],
                        "corresponding_offset_mV": worst["offset_mV"], "n_per_cell": worst["n"],
                        "sign_and_offset_cell_count": len(rows), "size_pass": report["size_pass"],
                        "residual_dimension": report["residual_dimension"]}
            endpoints.append(endpoint)
        levels = [endpoint["minimum_lower95"] for endpoint in endpoints]
        centers = [index - .095, index + .095]
        ax.plot(levels, centers, color="#c6cbd3", linewidth=1.7, zorder=1)
        ax.plot(levels[0], centers[0], color="#1a5791", marker="o", ms=6, label=primary_label if not index else None)
        ax.plot(levels[1], centers[1], color="#a34c15", marker="D", ms=5.5,
                label=sensitivity_label if not index else None)
        data.append({"arm": arm, "noise_fA": C_NOISE_FA, "absolute_amplitude_uC_m2": largest, "endpoints": endpoints})
    ax.axvline(gate, color=NEUTRAL, lw=1, ls="--", label="80% lower-bound gate")
    ax.set_xlim(-.035, 1.045)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="x", color=GRID, linewidth=.65)
    ax.set_axisbelow(True)
    ax.set_ylim(4.92, -.52)
    ax.set_yticks(range(len(STYLES)), [f"{item[0]} mV" if item[0].startswith("±") else item[0]
                                     for item in STYLES.values()])
    ax.set_ylabel("Measurement protocol")
    ax.set_xlabel("Minimum cellwise one-sided 95% lower bound on detection probability")
    ax.legend(fontsize=7.5, loc="lower left", ncols=3, columnspacing=.85, frameon=True,
              facecolor="white", edgecolor="none", framealpha=1)
    return title, "Matched truth, 100 mM, middle timing, independent 5 fA noise and the largest tested |A|. Endpoints are minima of six cellwise one-sided 95% detection-probability bounds over two signs and three offsets. With shared raw innovations, three unpaid arms clear the 80% gate only at the primary cutoff. The smaller cutoff retains the weak local electrode derivative with unrestricted coefficients that can exceed the physical linearization range.", data


PANELS = {"A": plot_a, "B": plot_b, "C": plot_c, "D": plot_d, "E": plot_e, "F": plot_f}


def render(output, context, sources):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": NEUTRAL,
                         "xtick.color": INK, "ytick.color": INK, "legend.frameon": False, "svg.fonttype": "none"})
    panels_dir = output / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(13.8, 12.1), layout="constrained")
    fig.get_layout_engine().set(w_pad=.15, h_pad=.15, wspace=.075, hspace=.085)
    fig.suptitle("Nanopore wall-mode detection in the 100 mM synthetic benchmark", fontsize=17, fontweight="semibold")
    evidence = {"metadata": {"scope": "Step 3 synthetic benchmark, 100 mM and middle timing scenario",
                              "projection_relative_cutoff": context["protocol"]["projection_relative_cutoff"],
                              "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}},
                "panels": {}}
    for (label, plot), ax in zip(PANELS.items(), axes.flat):
        title, definition, data = plot(ax, context)
        panel_fig, panel_ax = plt.subplots(figsize=(7.2, 4.35), layout="constrained")
        panel_fig.get_layout_engine().set(w_pad=.14, h_pad=.14)
        plot(panel_ax, context)
        image = panels_dir / f"panel_{label}.png"
        panel_fig.savefig(image, dpi=170, facecolor="white")
        plt.close(panel_fig)
        evidence["panels"][label] = {"title": title, "definition": definition,
                                     "image": image.relative_to(output).as_posix(), "data": data}
    fig.savefig(output / "benchmark_diagnostic.png", dpi=190, facecolor="white")
    fig.savefig(output / "benchmark_diagnostic.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)
    (output / "panel_evidence.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/step03")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--protocol", type=Path, default=ROOT / "protocol/step03_benchmark.json")
    parser.add_argument("--rank-protocol", type=Path, default=ROOT / "protocol/step03_rank_sensitivity.json")
    args = parser.parse_args()
    schedules_path, cells_path, summary_path = (args.results / name for name in
                                                 ("schedules.json", "benchmark_cells.csv", "benchmark_summary.json"))
    protocol = read_json(args.protocol)
    rank_protocol = read_json(args.rank_protocol)
    cells = read_cells(cells_path)
    summary = read_json(summary_path)
    rank_cells_path = args.results / "rank_sensitivity_cells.csv"
    rank_summary_path = args.results / "rank_sensitivity_summary.json"
    rank_summary = read_json(rank_summary_path)
    if (rank_summary["projection_relative_cutoff"] != rank_protocol["overrides"]["projection_relative_cutoff"]
            or summary["projection_relative_cutoff"] != protocol["projection_relative_cutoff"]):
        raise ValueError("Projection cutoffs in the numerical outputs and protocols do not agree.")
    amplitudes = sorted({abs(row["amplitude_uC_m2"]) for row in cells if row["amplitude_uC_m2"]})
    context = {"protocol": protocol, "schedules": read_json(schedules_path), "cells": cells,
               "summary": summary["rows"], "primary_cutoff": summary["projection_relative_cutoff"],
               "rank_cells": read_cells(rank_cells_path), "rank_summary": rank_summary["rows"],
               "rank_cutoff": rank_summary["projection_relative_cutoff"], "noise": protocol["main_assumed_noise_fA"],
               "offsets": protocol["voltage_offset_stress_mV"], "amplitudes": amplitudes}
    sources = (schedules_path, cells_path, summary_path, args.protocol, rank_cells_path, rank_summary_path,
               args.rank_protocol)
    render(args.output or args.results, context, sources)


if __name__ == "__main__":
    main()
