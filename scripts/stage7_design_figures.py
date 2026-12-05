"""Assemble the audited manuscript design, inference and transfer figures."""

from argparse import ArgumentParser
import csv
from functools import partial
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

import stage3_figure as rank_plot
import stage4_figure as design_plot
import stage5_figure as inference_plot
from stage3_figure import INK, NEUTRAL, heading, probability_axis, read_json
from stage4_figure import BLUE, GRAY, GREEN, PAID_BASE, PURPLE, RED, THREE
from stage7_figure_io import ROOT, render

from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


STAGE4 = Path("results/step04")
STAGE5 = Path("results/step05")
STAGE3 = Path("results/step03")
DESIGN = Path("protocol/step04_design.json")
INFERENCE = Path("protocol/step05_inference.json")
TRANSFER = Path("protocol/step04_control_transfer.json")
UNION = Path("protocol/step05_transfer_union.json")
BENCHMARK = Path("protocol/step03_benchmark.json")
RANK = Path("protocol/step03_rank_sensitivity.json")
INFERENCE_RUNNER = Path("scripts/run_stage5_inference.py")
UNION_RUNNER = Path("scripts/stage5_transfer_union.py")
TRANSFER_SCOPE = "153.5 s · 100 mM ideal-fit control · terminal SD 5 fA · reference SD 2 fA"
UNION_TRUTHS = {
    "fine_grid_off_geometry": ("Ideal", BLUE, "o"),
    "offgrid_gain_error": ("Gain 0.75", GREEN, "s"),
    "offgrid_wall_leakage": ("Leakage 0.25", PURPLE, "^"),
    "offgrid_combined_transfer": ("Both defects", RED, "D"),
}


def load(path):
    return read_json(ROOT / path)


def keyed(rows, *fields):
    index = {tuple(row[field] for field in fields): row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"A plotted table has duplicate coordinates for {fields}.")
    return index


def adapted(plot, context, short_title):
    def draw(ax):
        _, definition, data = plot(ax, context)
        return short_title, definition, data
    return draw


def design_context():
    protocol = load(DESIGN)
    summary = load(STAGE4 / "design_summary.json")
    selection = load(STAGE4 / "selected_schedules.json")
    if summary["selection"]["selected"] != selection["selected"]:
        raise ValueError("Selected design IDs differ from the held-out summary.")
    with np.load(ROOT / STAGE4 / "mechanisms.npz", allow_pickle=False) as source:
        mechanisms = dict(source)
    amplitudes = sorted(set(abs(v) for v in mechanisms["amplitude_uC_m2"].tolist()) - {0})
    return {"protocol": protocol, "schedules": load(STAGE4 / "candidate_schedules.json"), "selection": selection,
            "summary": summary, "amplitudes": amplitudes, "mechanisms": mechanisms,
            "cells": design_plot.condition_rows(ROOT / STAGE4 / "design_cells.csv"),
            "rows": keyed(design_plot.plotted_condition(summary["rows"]), "arm", "truth")}


def clock_allocation(ax, context):
    title = "Time allocation at the same charged budget"
    heading(ax, "B", title, "Assumed middle timing · 100 mM prefilled · equal 153.50 s charged")
    unpaid, paid, labels = design_plot.named_arms(context)
    arms = (paid, PAID_BASE, unpaid, design_plot.ONE, THREE)
    phases = (("terminal_dwell", "Terminal dwell", BLUE), ("salt_exchange", "Salt exchange", GREEN),
              ("terminal_overhead", "Other terminal time", "#75849a"),
              ("paid_references", "Paid reference", PURPLE), ("idle", "Idle", "#dde2e8"))
    data = []
    for index, name in enumerate(arms):
        arm = context["schedules"]["arms"][name]
        timing = arm["timing"]
        cost = timing["terminal_cost"]["phase_seconds"]
        group = {"terminal_dwell": cost["collecting_current"], "salt_exchange": cost["salt_exchanges"],
                 "terminal_overhead": sum(cost[key] for key in ("shared_setup", "independent_salt_calibrations",
                                                               "bias_settling", "inter_read_overhead")),
                 "paid_references": timing["independent_reference_cost_s"], "idle": timing["idle_padding_seconds"]}
        if not np.isclose(sum(group.values()), timing["charged_seconds"], atol=1e-9, rtol=0):
            raise ValueError("Displayed clock phases do not sum to charged time.")
        start = 0
        for key, _, color in phases:
            ax.barh(index, group[key], left=start, color=color, height=.59)
            start += group[key]
        ax.text(2.3, index, f"{arm['terminal_count']} readings", color="white", fontsize=7.6, va="center")
        data.append({"arm": name, "label": labels[name], "terminal_count": arm["terminal_count"],
                     "charged_seconds": timing["charged_seconds"], "phases_seconds": group,
                     "terminal_phase_seconds": cost, "salt_order_mM": arm["salt_order_mM"],
                     "paid_reference_count": len(arm["calibration_observations"]),
                     "terminal_voltage_support_mV": arm["voltage_support_mV_by_block"],
                     "complete_repetitions": arm["complete_repetitions_by_block"]})
    end = context["schedules"]["fixed_budget_seconds"]
    ax.axvline(end, ls="--", lw=.85, color=NEUTRAL)
    ax.set_xlim(0, end * 1.045)
    ax.set_yticks(range(len(arms)), [labels[name] for name in arms], fontsize=8.0)
    ax.set_ylim(len(arms) - .38, -.55)
    ax.set_xlabel("Charged wall-clock time (s)")
    ax.legend(handles=[Patch(facecolor=color, label=label) for _, label, color in phases], loc="upper center",
              bbox_to_anchor=(.5, -.17), ncols=3, fontsize=7.6, columnspacing=.8, handletextpad=.4)
    return title, "Each schedule uses the same assumed 153.50 s acquisition budget and includes active acquisition and explicit idle. Other terminal time includes salt-block setup calibration, bias settling, inter-read overhead and shared setup. Paid references are separate observations, with six seconds for the rectification reference in these selected examples. The component schedules and charged seconds describe simulated planning, and reference availability requires separate evidence.", data


def reference_precision(ax, context):
    _, definition, data = design_plot.plot_e(ax, context)
    for annotation in ax.texts:
        if annotation.get_text().startswith("Gaussian simple-pair diagnostic"):
            annotation.remove()
    ax.set_ylabel("Size-5% simple-pair oracle power")
    return "Control precision and modeled power", definition, data


def heldout_detection(ax, context):
    _, definition, data = design_plot.plot_c(ax, context)
    arm_labels = {row["arm"]: row["label"] for row in data}
    gate_passes = sum(context["rows"][arm, design_plot.NOMINAL]["size_pass"] for arm in arm_labels)
    if gate_passes != len(arm_labels):
        raise ValueError("The plotted matched null gates must all pass for this caption.")
    for annotation in ax.texts:
        if annotation.get_text().startswith("Nominal interference"):
            annotation.set_text("Held-out simulations · matched interference · 153.5 s · 5 fA independent")
    for row in data:
        cells = context["cells"][row["arm"], design_plot.NOMINAL]
        null = [c for c in cells if c["amplitude_uC_m2"] == 0]
        alt = [c for c in cells if abs(c["amplitude_uC_m2"]) == row["absolute_amplitude_uC_m2"]]
        row["matched_null_worst_upper95"] = max(c["upper95"] for c in null)
        row["alternative_lower95_recomputed"] = min(c["lower95"] for c in alt)
        row["alternative_cells"] = len(alt)
    no_control, paid, _ = design_plot.named_arms(context)
    limits = [context["rows"][arm, design_plot.NOMINAL]["min_passing_amplitude_uC_m2"] for arm in (paid, PAID_BASE)]
    others = [arm for arm in arm_labels if arm not in (paid, PAID_BASE)]
    if no_control not in others or any(context["rows"][arm, design_plot.NOMINAL]["min_passing_amplitude_uC_m2"] is not None
                                       for arm in others):
        raise ValueError("The expected matched passing-limit pattern has changed.")
    conclusion = (f"All {gate_passes} matched null gates passed within the tested family. The smallest passing tested "
                  f"coefficients were {limits[0]:.2f} and {limits[1]:.2f} µC/m² for the selected and full rectification-control "
                  "protocols, respectively. No tested coefficient passed for the other three protocols.")
    return "Held-out detection across tested coefficients", "Held-out simulation results. " + definition + " " + conclusion, data


def discrepancy_size(ax, context):
    _, definition, data = design_plot.plot_d(ax, context)
    ax.set_xlabel("Worst-cell null rejection · one-sided 95% upper bound per arm and truth (%)\n"
                  "* Above 5% · † Same sampled interference", fontsize=8.3)
    return "Simulated false positives under discrepancy", definition + " The confidence level applies separately to each arm–truth entry.", data


def gate_tile(ax, labels, columns, values, divider=None):
    """Show discrete tested limits and distinguish the two ways a gate fails."""
    shade = np.array([[0 if cell == "S" else 1 if cell == "P" else 2 if cell < 15 else 3 for cell in row] for row in values])
    colors = ListedColormap(["#f1ceba", "#edf0f4", "#98cdbc", "#c8e2db"])
    ax.imshow(shade, cmap=colors, vmin=0, vmax=3, interpolation="nearest", aspect="auto")
    for i, row in enumerate(values):
        for j, cell in enumerate(row):
            ax.text(j, i, cell if isinstance(cell, str) else f"{cell:.2f}", ha="center", va="center", fontsize=8.0)
    if divider is not None:
        ax.axvline(divider, lw=2, color="white")
    ax.set_yticks(range(len(labels)), labels, fontsize=7.8)
    ax.set_xticks(range(len(columns)), columns, fontsize=7.8)
    ax.tick_params(length=0)


def passing_map(ax, context):
    title = "Smallest tested coefficient passing both gates"
    heading(ax, "F", title, "153.5 s · matched family and geometry/slope stresses")
    unpaid, paid, _ = design_plot.named_arms(context)
    comparisons = ((paid, "Selected + control"), (PAID_BASE, "100 mM full + control"), (unpaid, "Selected without control"))
    truths = ((design_plot.NOMINAL, "nominal"), ("matched_family_off_grid", "off-grid"),
              ("matched_family_slope_discrepancy", "slope"))
    conditions = context["protocol"]["noise_scenarios"]
    complete = keyed(context["summary"]["rows"], "arm", "truth", "noise_fA", "rho")
    row_labels, grid, data = [], [], []
    for (arm, label), (truth, short) in product(comparisons, truths):
        row_labels.append(f"{label}, {short}")
        values = []
        for c in conditions:
            row = complete[arm, truth, c["noise_fA"], c["rho"]]
            threshold = row["min_passing_amplitude_uC_m2"]
            values.append(threshold if threshold is not None else "P" if row["size_pass"] else "S")
            data.append({**row, "row_label": row_labels[-1]})
        grid.append(values)
    gate_tile(ax, row_labels, [f"{c['noise_fA']:g} fA\nρ = {c['rho']:g}" for c in conditions], grid)
    ax.set_xlabel("Minimum passing |A| (µC/m²) · S: size failed · P: no power pass")
    return title, "At each covariance and truth scenario, a tested absolute coefficient qualifies only if every held-out null upper bound is at most 5%, and that and every larger tested coefficient have at least 80% lower power in every sign, offset and interference-scale cell. The finite simulation grid supplies no continuous threshold. S labels failed null-size gate, and P labels a passing null gate without an eligible power threshold.", data


def inference_context():
    protocol = load(INFERENCE)
    summary = load(STAGE5 / "inference_summary.json")
    winners = load(STAGE4 / "selected_schedules.json")["winners"]
    paid, unpaid = winners["paid_rectification_control"], winners["terminal_only"]
    arms = [paid, PAID_BASE, unpaid, THREE, inference_plot.PAIR]
    cutoffs = {r["arm"]: r for r in summary["cutoffs"] if r["noise_fA"] == 5 and r["rho"] == 0}
    amplitudes = sorted(cutoffs[paid]["amplitude_uC_m2"])
    union = load(STAGE5 / "transfer_union_summary.json")
    union_cells_path = ROOT / STAGE5 / "transfer_union_cells.csv"
    if sha256(union_cells_path.read_bytes()).hexdigest() != union["cells_sha256"]:
        raise ValueError("The transfer-union summary and validation cell hashes differ.")
    for path, record in ((INFERENCE_RUNNER, summary), (UNION_RUNNER, union)):
        if sha256((ROOT / path).read_bytes()).hexdigest() != record["input_sha256"][path.as_posix()]:
            raise ValueError("The simulation runner no longer matches the results record.")
    pairing_counts = validate_union_pairs(union_cells_path, protocol, union)
    return {"protocol": protocol, "summary": summary, "arms": arms, "paid": paid,
            "cutoffs": cutoffs, "amplitudes": amplitudes, "absolute": sorted({abs(v) for v in amplitudes} - {0}),
            "blocks": inference_plot.read_cells(ROOT / STAGE5 / "inference_cells.csv", protocol),
            "fresh": ["fine_grid_nominal", "fine_grid_off_geometry"], "offgrid": "fine_grid_off_geometry",
            "geometry_labels": {"fine_grid_nominal": "Fresh nominal", "fine_grid_off_geometry": "Fresh off-grid"},
            "forward_truth": load(STAGE5 / "forward_truth.json"), "union": union, "pairing_counts": pairing_counts,
            "styles": {paid: ("Selected + rect. control", RED, "o"), PAID_BASE: ("100 mM full + control", PURPLE, "D"),
                       unpaid: ("Selected without control", BLUE, "s"), THREE: ("Three-salt full sweep", GREEN, "^"),
                       inference_plot.PAIR: ("100 mM pair (rank 0)", GRAY, "P")}}


def cutoff_calibration(ax, context):
    _, _, data = inference_plot.plot_a(ax, context)
    summary = context["summary"]
    cells_per_cutoff = {len(cell) for row in context["cutoffs"].values() for cell in row["calibration_order_statistics"]}
    if cells_per_cutoff != {27}:
        raise ValueError("Expected 27 finite nuisance cells for each plotted cutoff.")
    rank = summary["calibration_order"]
    n = context["protocol"]["calibration_draws_per_cell"]
    family = summary["calibration_total_cells"]
    definition = (f"For each tested signed coefficient, the calibrated threshold is the maximum over 27 nuisance cells "
                  f"of the {rank:,}th smallest of {n:,} simulated profile drops per cell. The shared tolerance budget spans "
                  f"{family:,} prescribed calibration cells. Retain a coefficient if its drop is at or below its threshold. "
                  "The dashed χ²(1) 95% cutoff is a comparator. Points are horizontally dodged within each tested level.")
    return "Profile cutoffs across signed grid levels", definition, data


def fine_grid_coverage(ax, context):
    _, definition, data = inference_plot.plot_b(ax, context)
    projection = (" For a given arm and noise scenario, the fitted projection was built from the frozen fitting bank and "
                  "held fixed across the nominal and off-grid truths. The off-grid geometry changes only the simulated "
                  "observations, without rebuilding the nominal projection.")
    for row in data:
        row["fit_projection"] = "same frozen arm/noise projection at both truth geometries"
    return "Coverage on fresh fine-grid solutions", definition + projection, data


def validate_union_pairs(path, protocol, summary):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    methods = ("ideal_fixed", "transfer_union")
    index = keyed(rows, "arm", "truth", "fraction", "offset_mV", "rectification_scale_fA", "method")
    strata = {key[:-1] for key in index}
    counts = {}
    count = 0
    for coordinate in strata:
        ideal, union = (index[(*coordinate, method)] for method in methods)
        if ideal["n"] != union["n"] or int(union["covered"]) < int(ideal["covered"]):
            raise ValueError("Validation records do not support paired ideal-branch and union comparisons.")
        n = int(ideal["n"])
        if n != protocol["validation_draws_per_cell"]:
            raise ValueError("The paired cell does not match its frozen sample count.")
        arm_truth = coordinate[:2]
        counts[arm_truth] = counts.get(arm_truth, 0) + 1
        count += n
    expected = 7 * len(protocol["validation_offsets_mV"]) * len(protocol["validation_rectification_scales_fA"])
    if (len(index) != len(strata) * 2 or set(counts.values()) != {expected}
            or count != summary["score_counts"]["validation_raw_observations_per_truth_cell"]):
        raise ValueError("The transfer records and raw observation counts fail the paired-grid check.")
    return counts


def union_remedy(ax, context):
    title = "Transfer union improves coverage"
    heading(ax, "E", title, "Fresh off-grid truth · 153.5 s · terminal SD 5 fA (ρ=0) · 4 branches")
    complete = keyed(context["union"]["validation_rows"], "arm", "truth", "method")
    arms = (context["paid"], PAID_BASE)
    methods = ("ideal_fixed", "transfer_union")
    data = []
    for arm, (truth, (label, color, marker)) in product(arms, UNION_TRUTHS.items()):
        rows = [complete[arm, truth, method] for method in methods]
        x = [r["mean_cardinality"] for r in rows]
        y = [r["min_coverage_lower95"] for r in rows]
        ls = "-" if arm == arms[0] else "--"
        ax.plot(x, y, color=color, ls=ls, linewidth=1.1, alpha=.82)
        ax.scatter(x[0], y[0], color=color, facecolors="white", marker=marker, s=39, lw=1.1, zorder=3)
        ax.scatter(x[1], y[1], color=color, marker=marker, s=46, zorder=3)
        if x[1] < x[0] or y[1] < y[0]:
            raise ValueError("The stored set union violates paired monotonicity.")
        data.append({"arm": arm, "truth": truth, "truth_label": label, "comparison": rows,
                     "same_raw_observations": True, "matched_validation_cells": context["pairing_counts"][arm, truth],
                     "draws_per_shared_cell": context["protocol"]["validation_draws_per_cell"],
                     "paired_runner_sha256": context["union"]["input_sha256"][UNION_RUNNER.as_posix()]})
    ax.axhline(context["protocol"]["target_coverage"], color=NEUTRAL, ls=":", lw=.85)
    probability_axis(ax, 1.035)
    ax.set_ylim(.58, 1.035)
    ax.set_xlabel("Mean number of retained discrete labels")
    ax.set_ylabel("Minimum cellwise one-sided 95% lower\nbound on true-amplitude coverage")
    truth_handles = [Line2D([], [], color=color, marker=marker, ls="none", label=label) for label, color, marker in UNION_TRUTHS.values()]
    design_handles = [Line2D([], [], color=NEUTRAL, ls=style, label=label)
                      for style, label in (("-", "Selected + control"), ("--", "100 mM full + control"))]
    method_handles = [Line2D([], [], color=NEUTRAL, marker="o", ls="none", mfc=fill, label=label)
                      for fill, label in (("white", "Ideal branch only"), (NEUTRAL, "Four-branch union"))]
    ax.legend(handles=truth_handles + design_handles + method_handles, loc="lower right", fontsize=7.1, ncols=2,
              columnspacing=.7, handletextpad=.38)
    return title, "Exploratory fresh off-grid simulation. Within each arm and truth cell, both rules use the same simulated raw observations. The hash-verified runner generates one raw draw and applies branch-specific projections, and the first branch is the ideal-only set. Filled markers union the four separately calibrated gain/leakage branches. Matched records verify 42 paired cells with 2,048 draws each per arm and truth. Both methods omit the absolute-fit override. Coverage evidence applies to this finite transfer menu.", data


def supplement_context():
    protocol = load(BENCHMARK)
    primary = load(STAGE3 / "benchmark_summary.json")
    rank = load(STAGE3 / "rank_sensitivity_summary.json")
    cells = rank_plot.read_cells(ROOT / STAGE3 / "benchmark_cells.csv")
    amplitudes = sorted({abs(r["amplitude_uC_m2"]) for r in cells} - {0})
    summary = load(STAGE4 / "control_transfer_summary.json")
    transfer = load(TRANSFER)
    winners = load(STAGE4 / "selected_schedules.json")["winners"]
    ledger = load(STAGE3 / "schedules.json")
    charged = ledger["families"][ledger["primary_family"]]["timing_scenarios"][ledger["reference_timing_scenario"]]["fixed_budget_seconds"]
    return {"protocol": protocol, "summary": primary["rows"], "cells": cells, "rank_charged_seconds": charged,
            "projection_spectra": primary["calibration_cells"],
            "offsets": protocol["voltage_offset_stress_mV"], "amplitudes": amplitudes,
            "rank_cells": rank_plot.read_cells(ROOT / STAGE3 / "rank_sensitivity_cells.csv"), "rank_summary": rank["rows"],
            "primary_cutoff": primary["projection_relative_cutoff"], "rank_cutoff": rank["projection_relative_cutoff"],
            "transfer": transfer, "transfer_summary": summary,
            "transfer_rows": keyed(summary["rows"], "arm", "gain", "leakage"),
            "transfer_arms": ((winners["paid_rectification_control"], "Selected + control", RED),
                              (PAID_BASE, "100 mM full + control", PURPLE))}


def rank_sensitivity(ax, context):
    title = "Lowering the cutoff retains the weak offset direction"
    charged = context["rank_charged_seconds"]
    heading(ax, "A", title, f"100 mM · Step 3, {charged:g} s charged · independent noise")
    noise = context["protocol"]["main_assumed_noise_fA"]
    data = []
    for arm, (name, color, marker, _) in rank_plot.STYLES.items():
        rows = []
        for level in noise:
            spectrum = rank_plot.single(context["projection_spectra"], arm=arm, noise_fA=level, rho=0)
            singular = spectrum["nuisance_singular_values"]
            ratio = singular[1] / singular[0] if len(singular) > 1 else None
            primary = rank_plot.single(context["summary"], arm=arm, truth=rank_plot.MATCHED, noise_fA=level, rho=0)
            secondary = rank_plot.single(context["rank_summary"], arm=arm, truth=rank_plot.MATCHED, noise_fA=level, rho=0)
            rows.append({"arm": arm, "noise_fA": level, "singular_values": singular, "sigma2_over_sigma1": ratio,
                         "primary_residual_dimension": primary["residual_dimension"],
                         "secondary_residual_dimension": secondary["residual_dimension"]})
        data.extend(rows)
        valid = [row for row in rows if row["sigma2_over_sigma1"] is not None and row["sigma2_over_sigma1"] > 0]
        if valid:
            ax.plot([r["noise_fA"] for r in valid], [r["sigma2_over_sigma1"] for r in valid],
                    color=color, marker=marker, lw=1.3, ms=5, label=name)
    ax.axhline(context["primary_cutoff"], color=INK, ls="--", lw=.9, label="Primary cutoff")
    ax.axhline(context["rank_cutoff"], color=NEUTRAL, ls=":", lw=.9, label="Secondary cutoff")
    rank_plot.noise_axis(ax, noise)
    ax.set_yscale("log")
    ax.set_ylabel("Relative second nuisance singular value, σ₂ / σ₁")
    ax.legend(loc="best", fontsize=7.3, handletextpad=.45, ncols=2, columnspacing=.8)
    return title, f"Step 3 acquisition budget is {charged:g} s charged. For each independent noise setting, markers show the smaller-to-larger singular-value ratio of the whitened, column-normalized offset basis. The ±50 mV-only pair has just one available singular value and no plotted ratio. Horizontal lines mark the primary 10⁻⁸ and secondary 10⁻¹¹ relative cutoffs. The spectrum explains the rank change behind the held-out power comparison in Figure 2F. The source data record both residual dimensions.", data


def covariance_stress(ax, context):
    title = "Detection under within-salt covariance"
    heading(ax, "B", title, "43.5 s · 100 mM · matched truth · primary projection tolerance 10⁻⁸")
    noise = context["protocol"]["correlation_stress_noise_fA"]
    rhos = (0, context["protocol"]["stress_lag1_correlation"])
    arms = ((rank_plot.FULL, "Full signed sweep", BLUE),
            ("full_signed_independent_calibration", "Full + paid references", PURPLE))
    largest = max(context["amplitudes"])
    data = []
    for arm, label, color in arms:
        for rho in rhos:
            values = []
            for level in noise:
                cells = rank_plot.select(context["cells"], arm=arm, truth=rank_plot.MATCHED, noise_fA=level, rho=rho)
                candidates = [row for row in cells if abs(row["amplitude_uC_m2"]) == largest]
                if len(candidates) != 2 * len(context["offsets"]):
                    raise ValueError("A plotted covariance scenario lacks signed endpoint cells.")
                weakest = min(candidates, key=lambda cell: cell["lower95"])
                values.append(weakest["lower95"])
                bound = rank_plot.single(context["summary"], arm=arm, truth=rank_plot.MATCHED, noise_fA=level, rho=rho)
                data.append({"arm": arm, "noise_fA": level, "rho": rho, "weakest_sign_offset_cell": weakest,
                             "size_pass": bound["size_pass"], "max_null_upper95": bound["max_null_upper95"]})
            ax.plot(noise, values, color=color, marker="o" if not rho else "s", mfc=color if not rho else "white",
                    ls="-" if not rho else "--", lw=1.25, ms=5.5, label=f"{label}, ρ = {rho:g}")
    ax.axhline(context["protocol"]["target_power"], ls=":", color=NEUTRAL, lw=.85, label="80% lower-bound gate")
    rank_plot.noise_axis(ax, noise)
    probability_axis(ax, 1.037)
    ax.set_ylabel("Minimum one-sided 95% lower power bound")
    ax.legend(loc="best", fontsize=7.5, handletextpad=.45)
    passes = sum(row["size_pass"] for row in data)
    if len(data) != 12 or passes != 12:
        raise ValueError("The 12 plotted matched covariance conditions must all pass their null gates.")
    largest_null_bound = max(row["max_null_upper95"] for row in data)
    return title, ("Step 3 uses a 43.5 s one-salt benchmark. At the largest tested absolute coefficient, markers give the "
                   "minimum exact one-sided 95% detection lower bound across both signs and three electrode offsets. "
                   f"All {passes} conditions passed the null gate. The largest exact one-sided 95% null upper bound was "
                   f"{largest_null_bound:.2%}. Per-condition checks are in the S2B evidence and Step 3 benchmark summary. "
                   "Connecting segments guide comparisons at the tested noise settings."), data


def transfer_size(ax, context):
    title = "Control gain changes the held-out null bound"
    heading(ax, "C", title, TRANSFER_SCOPE)
    gains = context["transfer"]["true_control_gain"]
    leakages = context["transfer"]["true_signed_wall_leakage"]
    data = []
    for index, (arm, label, color) in enumerate(context["transfer_arms"]):
        values = []
        for gain in gains:
            rows = [context["transfer_rows"][arm, gain, leakage] for leakage in leakages]
            if len({row["max_null_upper95"] for row in rows}) != 1:
                raise ValueError("A null outcome should not vary with wall leakage under zero wall contrast.")
            chosen = rows[0]
            values.append(chosen["max_null_upper95"])
            data.append({"arm": arm, "gain": gain, "all_leakages_same": leakages,
                         "upper95": chosen["max_null_upper95"], "worst_null_cell": chosen["worst_null_cell"],
                         "archived_detection_cutoff": chosen["cutoff"]})
        ax.plot([gain + (index - .5) * .025 for gain in gains], values, color=color, label=label,
                marker=("o", "D")[index], ls="none", ms=6.0)
    ax.axhline(context["transfer_summary"]["target_size"], color=NEUTRAL, ls="--", lw=.85, label="5% size gate")
    probability_axis(ax, 1.1 * max(r["upper95"] for r in data))
    ax.set_xticks(gains)
    ax.set_xlabel("True reference gain (dimensionless)")
    ax.set_ylabel("Largest one-sided 95% null-rejection bound")
    ax.legend(loc="best", fontsize=8, handletextpad=.45)
    if {row["worst_null_cell"]["n"] for row in data} != {4096}:
        raise ValueError("The displayed null cells must have 4,096 trials.")
    return title, "Matched nominal geometry, frozen Step 4 ideal-transfer fits and cutoffs. Each null cell used 4,096 held-out synthetic trials. At zero wall contrast the same trials are reused across leakage levels. The six offset–interference cells remain separate. Each plotted value is their largest exact one-sided 95% upper rejection bound. The 5% gate uses exact bounds. Markers are shifted ±0.0125 gain units for visibility.", data


def transfer_grid(ax, context, gates):
    panel = "E" if gates else "D"
    title = "Gated detection across transfer settings" if gates else "Power at the largest tested coefficient"
    heading(ax, panel, title, TRANSFER_SCOPE)
    gains = context["transfer"]["true_control_gain"]
    leakages = context["transfer"]["true_signed_wall_leakage"]
    labels = [f"{leak:g}" for leak in leakages]
    columns = [f"{gain:g}" for _ in context["transfer_arms"] for gain in gains]
    values, data = [], []
    for leakage in leakages:
        values.append([])
        for (arm, _, _), gain in product(context["transfer_arms"], gains):
            row = context["transfer_rows"][arm, gain, leakage]
            threshold = row["min_passing_amplitude_uC_m2"]
            power = row["largest_amplitude_min_power_lower95"]
            weakest = row["weakest_power_cell_by_amplitude"]
            target_size = context["transfer_summary"]["target_size"]
            target_power = context["transfer_summary"]["target_power"]
            size_pass = row["max_null_upper95"] <= target_size
            computed = next((abs(cell["amplitude_uC_m2"]) for i, cell in enumerate(weakest)
                             if size_pass and all(other["lower95"] >= target_power for other in weakest[i:])), None)
            if size_pass != row["size_pass"] or computed != threshold:
                raise ValueError("The declared transfer detection threshold disagrees with its exact gate extrema.")
            if gates:
                values[-1].append(threshold if threshold is not None else "P" if row["size_pass"] else "S")
            else:
                values[-1].append(power)
            data.append({"arm": arm, "gain": gain, "leakage": leakage, "min_largest_power_lower95": power,
                         "min_passing_amplitude_uC_m2": threshold, "size_pass": row["size_pass"],
                         "max_null_upper95": row["max_null_upper95"], "weakest_cells": weakest if gates else weakest[-1]})
    # Keep the exact decision inputs without repeating long per-cell key names in every review row.
    fields = ("amplitude_uC_m2", "offset_mV", "rectification_scale_fA", "n", "rejected", "lower95")
    for entry in data:
        cells = entry["weakest_cells"] if gates else [entry["weakest_cells"]]
        entry["weakest_cells"] = [[cell[key] for key in fields] for cell in cells]
    if gates:
        gate_tile(ax, labels, columns, values, len(gains) - .5)
        definition = "Numbers are the smallest tested |A| (µC/m²) passing both exact gates at fixed nominal geometry; all larger tested levels must also pass. S marks a maximum null upper bound above 5%; P marks no tested coefficient meeting the 80% power lower-bound gate after passing size."
    else:
        graph = ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        for i, row in enumerate(values):
            for j, value in enumerate(row):
                ax.text(j, i, f"{100 * value:.2f}", color="white" if graph.norm(value) > .67 else INK,
                        ha="center", va="center", fontsize=8)
        ax.axvline(len(gains) - .5, lw=2, color="white")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xticks(range(len(columns)), columns, fontsize=7.7)
        ax.tick_params(length=0)
        if {row["weakest_cells"][0][3] for row in data} != {2048}:
            raise ValueError("The plotted alternative comparisons need 2,048 replicates per cell.")
        definition = "Tiles show the minimum one-sided 95% lower detection bound in percent at the largest tested |A| = 21.43 µC/m², over both signs, three offsets, and two interference scales. Each sign–offset–interference combination used 2,048 simulated replicates per arm and gain–leakage setting. A detection decision also requires the size gate."
    ax.set_ylabel("True wall leakage (dimensionless)")
    tile_definition = "Smallest tested |A| (µC/m²) · S: size failed · P: no power pass" if gates else "Cells: minimum one-sided 95% lower power bound (%)"
    ax.set_xlabel("True gain · selected + control (left), 100 mM full + control (right)\n" + tile_definition, fontsize=8.0)
    return title, definition + " The same-clock data use the frozen ideal Step 4 fit at independent 5 fA terminal noise and 2 fA reference noise. Gain and leakage are dimensionless synthetic transfer coefficients.", {"weakest_cells_columns": fields, "data": data}


def transfer_bias(ax, context):
    title = "Gain and leakage change the reference mean"
    heading(ax, "F", title, "153.5 s · nominal geometry · interference scale +5.5 fA")
    path = ROOT / STAGE4 / "control_transfer_cells.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    settings = ((1., 0., BLUE, "o"), (.75, 0., GREEN, "s"), (1., .25, PURPLE, "^"), (.75, .25, RED, "D"))
    focus = context["transfer_arms"][0][0]
    data = []
    ax.axhline(0, color=NEUTRAL, lw=.7)
    ax.axhspan(-2, 2, facecolor="#edf1f6", zorder=0, label="±1 assumed reference SD")
    for gain, leak, color, mark in settings:
        block = sorted((r for r in rows if r["arm"] == focus and float(r["gain"]) == gain and float(r["leakage"]) == leak
                        and float(r["offset_mV"]) == 0 and float(r["rectification_scale_fA"]) == 5.5),
                       key=lambda r: float(r["amplitude_uC_m2"]))
        if len(block) != 7:
            raise ValueError("Reference-transfer display needs all seven signed coefficients.")
        x = [float(r["amplitude_uC_m2"]) for r in block]
        bias = [float(r["reference_transfer_error_fA"]) for r in block]
        ax.plot(x, bias, color=color, marker=mark, lw=1.1, ms=5, label=f"g = {gain:g}, k = {leak:g}")
        data.append({"gain": gain, "wall_leakage": leak, "amplitude_uC_m2": x, "reference_bias_fA": bias,
                     "correct_transfer_reference_SD_fA": 2.0,
                     "wall_signal_fA": [float(r["wall_reference_signal_fA"]) for r in block]})
    ax.set_xlabel("Signed wall-mode coefficient (µC/m²)")
    ax.set_ylabel("Reference-mean error vs ideal transfer (fA)")
    ax.legend(loc="best", fontsize=7.6, ncols=2, columnspacing=.8, handletextpad=.45)
    return title, "At interference scale +5.5 fA, gain g and leakage k shift the expected control current by (g−1) times the interference scale plus k times the modeled signed wall response at 100 mM and ±50 mV. This is a transfer-model mean difference shared by the paired acquisition schedules under nominal truth. The band shows ±2 fA assumed single-control SD for scale; it is not a confidence band or a device measurement.", data


def render_design():
    context = design_context()
    panels = (
        adapted(design_plot.plot_a, context, "Design landscape at equal cost"), partial(clock_allocation, context=context),
        partial(heldout_detection, context=context), partial(discrepancy_size, context=context),
        partial(reference_precision, context=context), partial(passing_map, context=context),
    )
    sources = [DESIGN, *(STAGE4 / name for name in ("candidate_schedules.json", "selected_schedules.json", "mechanisms.npz",
                                                      "design_cells.csv", "design_summary.json"))]
    render("3", "Clock-matched schedules and calibrated detection", panels, sources)


def render_inference():
    context = inference_context()
    panels = (
        partial(cutoff_calibration, context=context), partial(fine_grid_coverage, context=context),
        adapted(inference_plot.plot_c, context, "Set size and correct-sign rates"),
        adapted(inference_plot.plot_d, context, "Coverage under imperfect reference transfer"), partial(union_remedy, context=context),
        adapted(inference_plot.plot_f, context, "Directional declarations across noise"),
    )
    sources = [INFERENCE, UNION, INFERENCE_RUNNER, UNION_RUNNER, STAGE4 / "selected_schedules.json",
               *(STAGE5 / name for name in ("forward_truth.json", "inference_cells.csv", "inference_summary.json",
                                           "transfer_union_summary.json", "transfer_union_cells.csv"))]
    render("4", "Signed confidence sets and reference uncertainty", panels, sources)


def render_supplement():
    context = supplement_context()
    panels = (
        partial(rank_sensitivity, context=context), partial(covariance_stress, context=context),
        partial(transfer_size, context=context), partial(transfer_grid, context=context, gates=False),
        partial(transfer_grid, context=context, gates=True), partial(transfer_bias, context=context),
    )
    sources = [BENCHMARK, RANK, TRANSFER, STAGE4 / "selected_schedules.json", STAGE4 / "control_transfer_cells.csv",
               STAGE4 / "control_transfer_summary.json", STAGE3 / "schedules.json", *(STAGE3 / name for name in ("benchmark_cells.csv", "benchmark_summary.json",
                                                                                      "rank_sensitivity_cells.csv", "rank_sensitivity_summary.json"))]
    render("S2", "Projection, covariance and control-transfer sensitivity", panels, sources)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=("3", "4", "S2"), action="append")
    args = parser.parse_args()
    options = {"3": render_design, "4": render_inference, "S2": render_supplement}
    for figure in args.figure or options:
        options[figure]()


if __name__ == "__main__":
    main()
