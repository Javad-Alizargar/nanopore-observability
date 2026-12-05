"""Render the independent reduced-model and additional-observation checks."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from stage3_figure import GRID, INK, NEUTRAL, heading, probability_axis, read_json
from stage4_figure import BLUE, GREEN, LABELS, PAID_BASE, PURPLE, RED, THREE

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
CALIBRATED = "calibrated"
SALT_COLORS = {10.0: BLUE, 100.0: GREEN, 1000.0: PURPLE}
MODEL_STYLES = (("cpc", "Fine 2D CPC", "o", "-"), ("reduced", "Reduced axial 1D", "s", "--"))
PAIR = "baseline_100mM_pm50_pair"
SCOPE = "Same 153.5 s charged schedules"


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=.65)
    ax.set_axisbelow(True)


def source_markers():
    return [Line2D([], [], ls=ls, marker=marker, color=NEUTRAL, mfc="white" if key == "reduced" else NEUTRAL,
                   label=label) for key, label, marker, ls in MODEL_STYLES]


def salt_markers():
    return [Line2D([], [], color=color, lw=2, label=f"{salt:,.0f} mM") for salt, color in SALT_COLORS.items()]


def plot_a(ax, context):
    title = "Signed terminal current across transport models"
    heading(ax, "A", title, "Uniform wall · nominal radius and access · shared bath and command grid")
    selected = [row for row in context["summary"]["cross_model_rows"] if row["geometry_index"] == 0 and row["fraction"] == 0]
    for salt, color in SALT_COLORS.items():
        block = sorted((row for row in selected if row["salt_mM"] == salt), key=lambda row: row["command_mV"])
        if len(block) != 7:
            raise ValueError("Missing signed current points across a salt block.")
        for name, _, marker, ls in MODEL_STYLES:
            ax.plot([row["command_mV"] for row in block], [row[f"{name}_current_fA"] / 1000 for row in block],
                    color=color, marker=marker, ms=6.2 if name == "reduced" else 4.0,
                    mfc="none" if name == "reduced" else color, ls=ls, lw=1.5)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks([-50, -25, -10, 0, 10, 25, 50])
    ax.set_xlabel("Signed command voltage (mV)")
    ax.set_ylabel("Signed terminal current (pA, symlog scale)")
    ax.axvline(0, color=GRID, lw=.75)
    ax.axhline(0, color=GRID, lw=.75)
    ax.legend(handles=salt_markers() + source_markers(), loc="upper left", fontsize=8, ncols=2,
              columnspacing=.8, handletextpad=.45)
    ax.text(.98, .09, "Both models overlap at this current scale", ha="right", transform=ax.transAxes,
            color=NEUTRAL, fontsize=8.4)
    return title, "Uniform fixed-mean wall at nominal radius and series access. Fine 2D CPC and independently implemented axial 1D Scharfetter–Gummel Poisson–Nernst–Planck use the same physical inputs and recorded terminal commands. Current (fA in evidence) is divided by 1,000 for pA. The symmetric-log axis retains sign and is linear within ±1 pA. Near overlap in total current does not validate tiny wall-mode signatures.", selected


def plot_b(ax, context):
    title = "Difference in modeled even wall response"
    rows = context["summary"]["cross_model_rows"]
    largest = max(row["amplitude_uC_m2"] for row in rows)
    fraction = next(row["fraction"] for row in rows if row["amplitude_uC_m2"] == largest)
    reduced = context["reduced"]
    wall_mean = reduced["physical_scalars"]["wall_mean_C_m2"] * 1e6
    nr, nz = context["fine_grid"]["grid_cell_nodes_nr_nz"]
    axial_cells = max(reduced["coordinates"]["axial_cell_count"])
    if not np.isclose(fraction * wall_mean, largest, rtol=0, atol=1e-10):
        raise ValueError("The signed fraction does not map to the plotted physical stress coefficient.")
    heading(ax, "B", title, f"A = +{largest:.2f} µC/m² (f = {fraction:.2f}) · CPC {nr}×{nz} · axial {axial_cells} cells")
    selected = [{**row, "axial_minus_cpc_even_fA": row["reduced_even_contrast_fA"] - row["cpc_even_contrast_fA"]}
                for row in rows if row["amplitude_uC_m2"] == largest and row["command_mV"] >= 0]
    geometries = ((0, "Nominal geometry", "o", "-"), (1, "Off-grid geometry", "s", "--"))
    for salt, color in SALT_COLORS.items():
        for index, _, marker, ls in geometries:
            block = sorted((row for row in selected if row["salt_mM"] == salt and row["geometry_index"] == index),
                           key=lambda row: row["command_mV"])
            if len(block) != 4:
                raise ValueError("Missing absolute command points for the parity-even wall signature.")
            ax.plot([row["command_mV"] for row in block], [row["axial_minus_cpc_even_fA"] for row in block],
                    color=color, marker=marker, ms=5.4, mfc="white" if index else color, lw=1.5, ls=ls)
    grid(ax)
    ax.axhline(0, color=NEUTRAL, lw=.75)
    ax.set_xticks([0, 10, 25, 50])
    ax.set_xlabel("Absolute command voltage (mV)")
    ax.set_ylabel("Axial minus CPC even contrast (fA)")
    handles = [Line2D([], [], ls=ls, marker=marker, color=NEUTRAL, mfc="white" if index else NEUTRAL,
                      label=label) for index, label, marker, ls in geometries]
    ax.legend(handles=salt_markers() + handles, loc="lower left", fontsize=8, ncols=2,
              columnspacing=.8, handletextpad=.45)
    definition = (
        f"A = σ₀f with mean wall charge σ₀ = {wall_mean:.6f} µC/m². The lowest tested fraction "
        f"f = {fraction:.2f} gives the largest positive tested coefficient A = +{largest:.6f} µC/m². "
        f"Fine CPC uses {nr} radial by {nz} axial finite-volume grid points and the independent axial model uses {axial_cells} cells. "
        "Subtract uniform-wall current within each model, average at +V and −V, then subtract the CPC even contrast from the axial one. "
        "Both calculations use shared transport inputs. The residual is a discretized model-transfer check."
    )
    return title, definition, {"wall_mean_uC_m2": wall_mean, "fraction": fraction, "physical_coefficient_uC_m2": largest,
                               "CPC_radial_axial_grid": [nr, nz], "reduced_axial_cells": axial_cells, "rows": selected}


def coverage_block(rows, arm, condition):
    found = [r for r in rows if r["arm"] == arm and r["method"] == CALIBRATED
             and r["noise_fA"] == condition[0] and r["rho"] == condition[1]]
    if len(found) != 2 or len({r["truth"] for r in found}) != 2:
        raise ValueError("A coverage block requires two distinct geometry truths.")
    return found


def axial_cell_minima(path, protocol):
    blocks = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] != CALIBRATED:
                continue
            key = row["arm"], row["truth"], float(row["noise_fA"]), float(row["rho"])
            values = {field: float(row[field]) for field in ("coverage_rate", "coverage_lower95", "offset_mV",
                                                           "rectification_scale_fA", "amplitude_uC_m2")}
            values.update({field: int(row[field]) for field in ("n", "covered")})
            if values["n"] != protocol["validation_draws_per_cell"] or values["covered"] / values["n"] != values["coverage_rate"]:
                raise ValueError("Axial coverage cell counts disagree with the reported rates or draw count.")
            blocks[key].append(values)
    expected_n = 7 * len(protocol["electrode_offsets_mV"]) * len(protocol["rectification_scale_fA"])
    if any(len(block) != expected_n for block in blocks.values()):
        raise ValueError("A coverage minimum needs the full set of held-out validation cells.")
    return {key: min(block, key=lambda cell: cell["coverage_lower95"]) for key, block in blocks.items()}


def plot_c(ax, context):
    title = "Coverage after changing the transport model"
    heading(ax, "C", title, "Fixed Step 5 calibrated sets · lower bound over both axial geometries")
    summary = context["summary"]
    target = context["protocol"]["coverage_target"]
    values, data = [], []
    columns = ("truth", "min_coverage_lower95", "min_coverage_rate", "max_false_nonzero_rate",
               "max_wrong_sign_rate", "max_model_inadequate_rate")
    for arm in context["arms"]:
        values.append([])
        for condition in context["conditions"]:
            axial = coverage_block(summary["validation_rows"], arm, condition)
            reference = coverage_block(summary["fine_reference_rows"], arm, condition)
            worst = min(row["min_coverage_lower95"] for row in axial)
            values[-1].append(worst)
            axial_detail = []
            for row in axial:
                key = (arm, row["truth"], *condition)
                cell = context["cell_minima"][key]
                if abs(cell["coverage_lower95"] - row["min_coverage_lower95"]) > 1e-12:
                    raise ValueError("The axial coverage minimum differs between the exact cells and summary.")
                axial_detail.append({"summary": [row[k] for k in columns], "worst_cell": cell})
            data.append({"arm": arm, "noise_fA": condition[0], "rho": condition[1], "minimum_axial_lower95": worst,
                         "passes_target": worst >= target, "axial_truths": axial_detail,
                         "fine_CPC_truths": [[r[k] for k in columns] for r in reference]})
    norm = TwoSlopeNorm(vmin=min(.93, min(min(row) for row in values)), vcenter=target, vmax=1)
    graph = ax.imshow(values, norm=norm, cmap="RdBu", aspect="auto", interpolation="nearest")
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            rgb = graph.cmap(norm(value))[:3]
            lightness = .21 * rgb[0] + .72 * rgb[1] + .07 * rgb[2]
            label = f"{100 * value:.3f}" + ("*" if value < target else "")
            ax.text(j, i, label, ha="center", va="center", fontsize=8.6, color=INK if lightness > .57 else "white")
    ax.set_yticks(range(len(context["arms"])), [context["labels"][arm] for arm in context["arms"]], fontsize=8.0)
    ax.set_xticks(range(len(context["conditions"])), [f"{n:g} fA\nρ = {rho:g}" for n, rho in context["conditions"]])
    ax.tick_params(length=0)
    ax.set_xlabel("Minimum cellwise one-sided 95% coverage lower bound (%)\n* Below the 95% target · each schedule charged 153.5 s", fontsize=8.8)
    return title, "Frozen Step 5 profile bank, fitted inputs and thresholds were SHA-256 checked before reuse with unchanged cutoffs. Step 6 uses its own SeedSequence seed and validation role, distinct from the Step 5 calibration seed and cutoff role. Each minimum exact one-sided 95% coverage lower bound is over 84 cells (two geometries, seven coefficients, three offsets, two scales, 2,048 draws each). Asterisks mark exact values below the target. Rank-zero or flagged fits can retain the whole grid without directional resolution.", {"truth_summary_columns": columns, "frozen_inference_audit": context["frozen_inference_audit"], "data": data}


def model_label(name):
    return "Fine 2D CPC" if "cpc" in name.lower() else "Reduced axial 1D"


def log_sd_axis(ax, values, label):
    ax.set_xscale("log")
    ax.set_xlim(min(values) / 1.18, max(values) * 1.18)
    ax.xaxis.set_major_locator(FixedLocator(values))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.minorticks_off()
    ax.set_xlabel(label)


def plot_d(ax, context):
    title = "Raw signed current gives an oracle ceiling"
    heading(ax, "D", title, SCOPE + " · fixed Gaussian pairs · independent noise")
    protocol = context["protocol"]["simple_pair"]
    rows = [row for row in context["summary"]["signed_oracle_rows"] if row["rho"] == 0]
    noises = sorted({row["noise_fA"] for row in rows})
    models = sorted({row["model"] for row in rows})
    if len(models) != 2 or len(noises) != 3:
        raise ValueError("Expected two model outputs at three independent-noise levels.")
    source_colors = {model: BLUE if "cpc" in model.lower() else RED for model in models}
    expected_count = len(context["arms"]) * 4
    packed = []
    pair_columns = ("arm", "geometry_index", "fraction", "raw_power", "detrended_power", "terminal_sd_ceiling_fA")
    for model in models:
        full, detrended = [], []
        for noise in noises:
            block = [row for row in rows if row["model"] == model and row["noise_fA"] == noise]
            if len(block) != expected_count or any(abs(r["even_power"] - protocol["target_size"]) > 1e-10 for r in block):
                raise ValueError("The independent-noise scenarios or exact even alias are incomplete.")
            raw = max(block, key=lambda row: row["raw_power"])
            projected = max(block, key=lambda row: row["detrended_power"])
            full.append(raw["raw_power"])
            detrended.append(projected["detrended_power"])
            packed.append({"model": model, "noise_fA": noise, "pairs": len(block), "maximum_raw_pair": raw,
                           "maximum_detrended_pair": projected, "all_even_power": protocol["target_size"],
                           "largest_terminal_sd_ceiling_fA": max(r["terminal_sd_ceiling_fA"] for r in block),
                           "pair_results": [[context["arms"].index(r["arm"]), *(r[k] for k in pair_columns[1:])]
                                            for r in block]})
        color = source_colors[model]
        label = model_label(model)
        ax.plot(noises, full, color=color, marker="o", ms=5.5, label=f"{label}, full signed")
        ax.plot(noises, detrended, color=color, marker="s", ms=4.7, mfc="white", ls="--", label=f"{label}, after GLS")
    max_oracle = max(row["maximum_raw_pair"]["raw_power"] for row in packed)
    max_sd = max(row["largest_terminal_sd_ceiling_fA"] for row in packed)
    ax.axhline(protocol["target_size"], color=NEUTRAL, ls=":", lw=1.2, label="Even channel: exact alias")
    if max_oracle >= .75:
        ax.axhline(protocol["target_power"], color=NEUTRAL, ls="--", lw=.85, label="80% target")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.set_ylim(max(0, protocol["target_size"] - .001), min(1.04, max_oracle + .0014))
    grid(ax)
    log_sd_axis(ax, noises, "Independent terminal plateau-mean noise SD (fA)")
    ax.set_ylabel("Maximum size-5% simple-pair oracle power")
    ax.legend(loc="upper right", fontsize=7.6, ncols=1, handletextpad=.45)
    ax.text(.98, .40, f"Best raw-signed SD ceiling across both models\n{max_sd:.3g} fA for 80% power", ha="right", transform=ax.transAxes,
            color=NEUTRAL, fontsize=8.4)
    return title, "Each model and independent per-plateau noise setting covers 20 Gaussian pairs (five schedules, two geometries, two signs at |fraction|=0.60). The solid curves maximize full signed oracle power, and dashed curves separately maximize power after GLS removal of one linear odd conductance direction per salt. Parity-even means coincide. The most favorable raw-signed terminal SD ceiling for 80% oracle power is maximized over both models and all their paired cells. All oracle powers use size 5% and known means with a common covariance.", {"pair_result_columns": ["arm_index", *pair_columns[1:]], "arm_ids": context["arms"], "blocks": packed}


def plot_e(ax, context):
    title = "Species-specific power depends on partition"
    heading(ax, "E", title, "Hypothetical cation proxy replaces the 6 s rectification reference · 153.5 s total")
    protocol = context["protocol"]["species_observation"]
    rows = context["summary"]["species_rows"]
    partitions = [(f"eta_{p}", f"Fixed η = {p:g}") for p in protocol["counterfeit_partitions"]]
    partitions.append(("least_separation", "Least favorable η in [0, 1]"))
    precisions = protocol["species_sd_fA"]
    data = []
    case_columns = ("geometry_index", "amplitude_uC_m2", "eta", "optimal_eta", "species_gap_fA", "raw_distance",
                    "combined_distance", "oracle_power", "reference_sd_ceiling_fA")
    if {key for key, _ in partitions} != {row["partition"] for row in rows}:
        raise ValueError("Plot E needs three fixed partitions and one interval-worst partition.")
    for index, ((partition, label), color, marker) in enumerate(zip(partitions, (PURPLE, BLUE, GREEN, RED), ("v", "s", "^", "D"))):
        minima = []
        for sd in precisions:
            subset = [row for row in rows if row["partition"] == partition and row["reference_noise_fA"] == sd]
            if len(subset) != 4:
                raise ValueError("The proxy precision grid requires both geometries and both signs.")
            worst = min(subset, key=lambda row: row["oracle_power"])
            minima.append(worst["oracle_power"])
            data.append({"partition": partition, "proxy_sd_fA": sd, "minimum_power": worst["oracle_power"],
                         "geometry_and_sign_rows": [[row[k] for k in case_columns] for row in subset]})
        ax.plot(precisions, minima, color=color, marker=marker, ms=5.2, lw=1.55,
                ls="--" if index == 3 else "-", label=label)
    size = context["protocol"]["simple_pair"]["target_size"]
    power = context["protocol"]["simple_pair"]["target_power"]
    ax.axhline(power, color=NEUTRAL, lw=.95, ls=":", label="80% power reference")
    ax.axhline(size, color=GRID, lw=.8)
    probability_axis(ax, 1.035)
    log_sd_axis(ax, precisions, "Hypothetical cation-current proxy SD (fA, log scale)")
    ax.set_ylabel("Minimum size-5% simple-pair oracle power")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), fontsize=7.65, ncols=3,
              handletextpad=.4, columnspacing=.75)
    if all(row["species_gap_fA"] == 0 for row in rows if row["partition"] == "least_separation"):
        ax.text(.02, .13, "Least favorable η erases the proxy difference", transform=ax.transAxes,
                color=NEUTRAL, fontsize=8.3)
    return title, "Under the reduced axial model, retain 123 raw signed terminal readings with independent 5 fA SD. Replace the 6 s rectification reference with one hypothetical independent cation electrical-current reading at 100 mM and +50 mV. Minimize power over the two geometries and two signs. The least favorable η ∈ [0,1] is found separately for each geometry–sign pair before that minimization. A zero species gap still leaves the terminal odd-current difference. Logarithmic SD points are connected as guides. The oracle assumes a known baseline, sensitivity and independent proxy noise.", {"geometry_and_sign_columns": case_columns, "data": data}


def plot_f(ax, context):
    title = "Bank-based inference time by measured phase"
    heading(ax, "F", title, "Local Python · median of seven warm timings · 2,048 observations per batch")
    data = context["summary"]["runtime_rows"]
    if {r["arm"] for r in data} != set(context["arms"]) or len(data) != len(context["arms"]):
        raise ValueError("Runtime stages are not paired with every validated schedule.")
    stages = (("setup_ms_median", "Warm assay setup", BLUE), ("profile_ms_median", "Bank profile fit", RED),
              ("sets_ms_median", "Confidence-set decisions", GREEN))
    for i, (key, label, color) in enumerate(stages):
        for y, arm in enumerate(context["arms"]):
            row = next(r for r in data if r["arm"] == arm)
            value = row[key]
            lower = row[key.replace("median", "min")]
            upper = row[key.replace("median", "max")]
            ax.errorbar(value, y + (i - 1) * .22, xerr=[[value - lower], [upper - value]],
                        marker=("o", "s", "D")[i], ls="none", ms=5.7, color=color, elinewidth=.8,
                        capsize=2, label=label if not y else None)
    log_sd_axis(ax, [.15, .25, .5, 1, 2, 4, 6], "Median elapsed computation per phase (ms, log scale)")
    ax.set_yticks(range(len(context["arms"])), [context["labels"][arm] for arm in context["arms"]], fontsize=8.2)
    ax.set_ylim(len(context["arms"]) - .21, -.51)
    grid(ax, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), fontsize=7.8, ncols=3,
              handletextpad=.4, columnspacing=.75)
    return title, "Markers are median times and whiskers are the minimum and maximum of seven warm-run local timings for each phase: assay setup at independent 5 fA, profiling 2,048 observations against the bank, and applying calibrated confidence-set rules. These timings exclude acquisition, forward solves, bank construction and calibration simulations. The acquisition schedules separately share an assumed 153.5 s clock.", {"environment": context["summary"]["runtime_scope"], "phases": [{**row, "label": context["labels"][row["arm"]]} for row in data]}


PANELS = {"A": plot_a, "B": plot_b, "C": plot_c, "D": plot_d, "E": plot_e, "F": plot_f}


def render(output, panels, context, sources):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3, "text.color": INK,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": NEUTRAL, "xtick.color": INK, "ytick.color": INK,
                         "legend.frameon": False, "svg.fonttype": "none"})
    panel_dir = output / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(14.8, 12.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=.15, h_pad=.15, wspace=.065, hspace=.07)
    fig.suptitle("Cross-model inference and additional observations", fontsize=17, fontweight="semibold")
    evidence = {"metadata": {"scope": context["evidence_scope"],
                             "source_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in sources}},
                "panels": {}}
    for (panel, plot), ax in zip(panels.items(), axes.flat):
        title, definition, data = plot(ax, context)
        subfig, subax = plt.subplots(figsize=(7.8, 4.55), layout="constrained")
        subfig.get_layout_engine().set(w_pad=.14, h_pad=.14)
        plot(subax, context)
        path = panel_dir / f"panel_{panel}.png"
        subfig.savefig(path, dpi=170, facecolor="white")
        plt.close(subfig)
        evidence["panels"][panel] = {"title": title, "definition": definition,
                                     "image": path.relative_to(output).as_posix(), "data": data}
    fig.savefig(output / "validation_diagnostic.png", dpi=190, facecolor="white")
    fig.savefig(output / "validation_diagnostic.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)
    (output / "panel_evidence.json").write_text(json.dumps(evidence, separators=(",", ":"), allow_nan=False) + "\n",
                                               encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    options = parser.parse_args()
    directory = options.root / "results/step06"
    summary_path = directory / "validation_summary.json"
    cells_path = directory / "validation_cells.csv"
    reduced_path = directory / "reduced_transport.json"
    protocol_path = options.root / "protocol/step06_independent_validation.json"
    inference_path = options.root / "protocol/step05_inference.json"
    frozen_path = options.root / "results/step05/inference_summary.json"
    fine_grid_path = options.root / "results/step05/forward_truth.json"
    selection_path = options.root / "results/step04/selected_schedules.json"
    inference = read_json(inference_path)
    selection = read_json(selection_path)["winners"]
    paid, unpaid = selection["paid_rectification_control"], selection["terminal_only"]
    arms = [paid, PAID_BASE, unpaid, THREE, PAIR]
    if set(arms) != set(inference["arms"]):
        raise ValueError("Step 6 must use the fixed Step 5 arm set.")
    summary = read_json(summary_path)
    protocol = read_json(protocol_path)
    if sha256(cells_path.read_bytes()).hexdigest() != summary["cells_sha256"]:
        raise ValueError("Independent validation cells do not match the numerical summary hash.")
    frozen = read_json(frozen_path)
    frozen_key = frozen_path.relative_to(options.root).as_posix()
    frozen_digest = sha256(frozen_path.read_bytes()).hexdigest()
    if (not summary["frozen_cutoffs_unchanged"] or frozen_digest != summary["input_sha256"][frozen_key]
            or inference["seed"] == protocol["seed"]):
        raise ValueError("The locked inference summary or the Step 6 seed cannot be validated.")
    for name, expected in frozen["input_sha256"].items():
        if sha256((options.root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"A calibrated Step 5 input hash has changed: {name}.")
    context = {
        "summary": summary, "protocol": protocol, "arms": arms, "cell_minima": axial_cell_minima(cells_path, protocol),
        "reduced": read_json(reduced_path), "fine_grid": read_json(fine_grid_path),
        "frozen_inference_audit": {"locked_cutoff_path": frozen_key, "locked_cutoff_sha256": frozen_digest,
                                    "verified_Step5_input_sha256": frozen["input_sha256"],
                                    "Step5_calibration_seed_role": [inference["seed"], 11],
                                    "Step6_holdout_seed_role": [protocol["seed"], 31],
                                    "Step6_holdout_stream_coordinates": ["arm", "noise_condition", "truth_geometry",
                                                                                "amplitude", "offset", "rectification_scale"]},
        "conditions": [(r["noise_fA"], r["rho"]) for r in inference["noise_scenarios"]],
        "labels": {paid: "Selected + rect. control", PAID_BASE: "100 mM full + control", unpaid: "Selected without control",
                   THREE: LABELS[THREE], PAIR: "100 mM pair (rank 0)"},
        "evidence_scope": "Step 6 independent reduced-physics numerical stress, frozen confidence sets, and hypothetical known-pair measurement oracles under the matched 153.5 s clock.",
    }
    render(directory, PANELS, context, (summary_path, cells_path, reduced_path, protocol_path, inference_path,
                                        selection_path, frozen_path, fine_grid_path))


if __name__ == "__main__":
    main()
