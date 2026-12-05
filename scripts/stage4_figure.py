"""Render the Step 4 clock-matched discrimination results and panel evidence."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from stage3_figure import GRID, INK, NEUTRAL, heading, probability_axis, read_json

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
NOISE = 5.0
RHO = 0.0
NOMINAL = "matched_family_nominal"
ONE = "baseline_100mM_full_signed_repeats"
THREE = "baseline_three_salt_full_signed"
PAID_BASE = "baseline_100mM_full_signed_rectification_control"
BOTH_BASE = "baseline_100mM_full_signed_both_references"
LABELS = {
    ONE: "100 mM full sweep",
    "baseline_100mM_pm50_zero_replicates": "100 mM ±50, 0 mV repeats",
    "baseline_100mM_pm50_pair": "100 mM ±50 mV repeats",
    PAID_BASE: "100 mM full + rect. control",
    BOTH_BASE: "100 mM full + both references",
    THREE: "Three-salt full sweep",
    "baseline_three_salt_alternating_signed": "Three-salt alternating",
}
TRUTHS = {
    NOMINAL: "Nominal\nfamily",
    "matched_family_off_grid": "Off-grid\ngeometry",
    "matched_family_slope_discrepancy": "Slope\nstress",
    "flat_salt_amplitude": "Flat\nsalt",
    "saturating_salt_amplitude": "Saturating\nsalt",
    "quartic_voltage_shape": "Quartic\nbias",
    "access_voltage_quadratic": "Asymmetric\naccess",
}
BLUE, RED, GREEN, PURPLE, GRAY = "#195b94", "#a34813", "#077658", "#743d8c", "#667386"
SCOPE = "153.5 s charged · 100 mM prefill · independent 5 fA terminal noise"


def condition_rows(path):
    """Index exact validation cells for the plotted condition."""
    result = defaultdict(list)
    float_fields = ("offset_mV", "rectification_scale_fA", "fraction", "amplitude_uC_m2", "rate", "lower95", "upper95")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if float(row["noise_fA"]) != NOISE or float(row["rho"]) != RHO:
                continue
            for field in float_fields:
                row[field] = float(row[field])
            for field in ("n", "rejected"):
                row[field] = int(row[field])
            result[row["arm"], row["truth"]].append(row)
    return result


def plotted_condition(rows):
    return [row for row in rows if row["noise_fA"] == NOISE and row["rho"] == RHO]


def validate_cell_grid(rows, protocol, signs):
    offsets = protocol["electrode_holdout_grid_mV"]
    scales = protocol["rectification_holdout_scales_fA"]
    expected = sorted((a, b, sign) for a in offsets for b in scales for sign in signs)
    actual = sorted((row["offset_mV"], row["rectification_scale_fA"], int(np.sign(row["amplitude_uC_m2"]))) for row in rows)
    if actual != expected:
        raise ValueError("A plotted validation block has missing or repeated sign, offset or scale entries.")


def named_arms(context):
    selection = context["selection"]
    unpaid = selection["winners"]["terminal_only"]
    paid = selection["winners"]["paid_rectification_control"]
    labels = dict(LABELS)
    labels[unpaid] = "Selected without rect. control"
    labels[paid] = "Selected with rect. control"
    return unpaid, paid, labels


def plot_a(ax, context):
    title = "What fits in the same acquisition budget"
    heading(ax, "A", title, SCOPE)
    ranking = context["selection"]["ranking"]
    candidates = context["schedules"]["arms"]
    budget = context["schedules"]["fixed_budget_seconds"]
    if len(ranking) != len(candidates) or any(row["charged_seconds"] != budget for row in ranking):
        raise ValueError("The selection table fails to match the full shared-cost library.")
    markers = {1: "o", 2: "s", 3: "D"}
    controls = {False: BLUE, True: RED}
    for paid, color in controls.items():
        for salts, marker in markers.items():
            rows = [r for r in ranking if r["salt_count"] == salts and r["paid_rectification_control"] == paid]
            ax.scatter([r["terminal_count"] for r in rows], [r["min_distance"] for r in rows],
                       color=color, marker=marker, s=20, alpha=.40, linewidths=0)
    exact = []
    winners = set(context["selection"]["winners"].values())
    baselines = set(context["schedules"]["baseline_names"])
    for row in ranking:
        if row["arm"] not in winners | baselines:
            continue
        schedule = candidates[row["arm"]]
        exact.append({**row, "salt_order_mM": schedule["salt_order_mM"],
                      "reference_kinds": [item["kind"] for item in schedule["calibration_observations"]],
                      "selected_winner": row["arm"] in winners})
        if row["arm"] in winners:
            mark = markers[row["salt_count"]]
            ax.scatter(row["terminal_count"], row["min_distance"], facecolor="white",
                       edgecolor=controls[row["paid_rectification_control"]], marker=mark, s=92, linewidths=2, zorder=4)
    control_handles = [Line2D([], [], marker="o", ls="none", color=color, label=label)
                       for color, label in ((BLUE, "No rectification control"), (RED, "Paid rectification control"))]
    shape_handles = [Line2D([], [], marker=marker, ls="none", mfc="none", color=NEUTRAL,
                            label=f"{n} salt" + ("s" if n > 1 else "")) for n, marker in markers.items()]
    ax.legend(handles=control_handles + shape_handles, loc="upper left", fontsize=8, ncols=2,
              columnspacing=.9, handletextpad=.45)
    ax.set_xlabel("Terminal readings (count)")
    ax.set_ylabel("Minimum whitened distance (dimensionless)")
    ax.set_ylim(-.10, max(row["min_distance"] for row in ranking) * 1.13)
    ax.grid(axis="y", color=GRID, linewidth=.65)
    ax.set_axisbelow(True)
    ax.text(.44, .64, f"{len(ranking)} unique schedules\nOutlines mark the two selected designs", transform=ax.transAxes,
            color=NEUTRAL, fontsize=8.3, va="top")
    packed = [[r["terminal_count"], r["salt_count"], int(r["paid_rectification_control"]), round(r["min_distance"], 4)]
              for r in ranking]
    return title, "Every arm is charged 153.5 s from 100 mM prefill. The plotted distance is the worst whitened distance between either sign at |fraction|=0.30 and the uniform-wall zero-contrast bank across radius/access combinations, after the specified nuisance fits. The outlines mark category winners by modeled selection score. Held-out evaluation covers the nine separately identified baseline and winner rows. The schedule ID and cost ledger for every candidate is in candidate_schedules.json and exact distances are in selected_schedules.json.", {
        "packed_columns": ["terminal_count", "salt_count", "paid_rectification_control_flag", "minimum_whitened_distance"],
        "packed_points": packed, "baseline_and_category_winner_rows": exact,
    }


def plot_b(ax, context):
    title = "Salt signatures of wall charge and interference"
    heading(ax, "B", title, "Nominal geometry · parity-even terminal channel · relative response at |V| = 50 mV")
    mechanism = context["mechanisms"]
    salt = mechanism["salt_mM"]
    indices = {str(name): i for i, name in enumerate(mechanism["name"])}
    styles = (
        ("wall", "Wall mirror half-contrast", BLUE, "o", "-"),
        ("stage3_rectification", "Design rectification and quartic*", RED, "s", "-"),
        ("flat_salt_amplitude", "Flat salt", GRAY, "P", "--"),
        ("saturating_salt_amplitude", "Saturating salt", GREEN, "v", "--"),
        ("access_voltage_quadratic", "Asymmetric access", PURPLE, "D", ":"),
    )
    data = []
    for key, label, color, marker, ls in styles:
        if key == "wall":
            weights = mechanism["wall_nominal_salt_weight"]
            role = "wall"
        else:
            index = indices[key]
            weights = mechanism["salt_weight"][index]
            role = str(mechanism["role"][index])
        ax.plot(salt, weights, marker=marker, color=color, ls=ls, ms=6, lw=1.55, label=label)
        data.append({"signature": key, "role": role, "salt_mM": salt.tolist(),
                     "normalized_50mV_response": weights.tolist()})
    quartic = mechanism["salt_weight"][indices["quartic_voltage_shape"]]
    design = mechanism["salt_weight"][indices["stage3_rectification"]]
    if not np.array_equal(quartic, design):
        raise ValueError("The plotted coincident salt signatures are not equal.")
    data.append({"signature": "quartic_voltage_shape", "role": "held_out", "salt_mM": salt.tolist(),
                 "normalized_50mV_response": quartic.tolist(), "coincident_at_plotted_voltage": "stage3_rectification"})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8, 1320)
    ax.set_ylim(.077, 13.5)
    ax.xaxis.set_major_locator(FixedLocator(salt))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_locator(FixedLocator([.1, .25, .5, 1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    ax.axhline(1, lw=.7, color=GRID, zorder=0)
    ax.set_xlabel("Salt concentration (mM)")
    ax.set_ylabel("Response relative to 100 mM")
    ax.legend(loc="upper left", fontsize=8, ncols=2, columnspacing=.9, handletextpad=.45)
    ax.text(.98, .08, "*Quartic stress differs at intermediate biases", ha="right", transform=ax.transAxes,
            color=NEUTRAL, fontsize=8.5)
    return title, "The wall curve is the nominal |fraction|=0.60 signed mirror half-contrast, normalized at 100 mM. Competing even-current signatures are normalized to unit amplitude at 100 mM and ±50 mV. The fitted design family and the held-out quartic mechanism coincide at this endpoint by construction and differ at intermediate commands. Marker positions are synthetic model outputs, not calibrated salt laws.", data


def plot_c(ax, context):
    title = "Detection at the tested wall coefficients"
    heading(ax, "C", title, "Nominal interference · 153.5 s · 100 mM prefill · 5 fA independent noise")
    unpaid, paid, labels = named_arms(context)
    styles = ((paid, RED, "o"), (PAID_BASE, PURPLE, "D"), (unpaid, BLUE, "s"), (THREE, GREEN, "^"), (ONE, GRAY, "P"))
    protocol = context["protocol"]
    data = []
    for index, (arm, color, marker) in enumerate(styles):
        rows = context["cells"][arm, NOMINAL]
        exact_bounds = []
        summary = context["rows"][arm, NOMINAL]
        for amplitude in context["amplitudes"]:
            alternatives = [row for row in rows if abs(row["amplitude_uC_m2"]) == amplitude]
            validate_cell_grid(alternatives, protocol, (-1, 1))
            worst = min(alternatives, key=lambda row: row["lower95"])
            exact_bounds.append(worst["lower95"])
            data.append({"arm": arm, "label": labels[arm], "absolute_amplitude_uC_m2": amplitude,
                         "minimum_one_sided_lower95": worst["lower95"], "signed_cell_amplitude_uC_m2": worst["amplitude_uC_m2"],
                         "offset_mV": worst["offset_mV"], "rectification_scale_fA": worst["rectification_scale_fA"],
                         "n": worst["n"], "rejected": worst["rejected"], "matched_null_gate_pass": summary["size_pass"],
                         "smallest_passing_amplitude_uC_m2": summary["min_passing_amplitude_uC_m2"]})
        if abs(exact_bounds[-1] - summary["max_contrast_min_power_lower95"]) > 1e-12:
            raise ValueError("The largest contrast bound differs between held-out cells and summary.")
        threshold = next((a for i, a in enumerate(context["amplitudes"])
                          if summary["size_pass"] and min(exact_bounds[i:]) >= protocol["target_power"]), None)
        if threshold != summary["min_passing_amplitude_uC_m2"]:
            raise ValueError("Exact held-out power and the summary discrete threshold disagree.")
        label = labels[arm] + (" (null gate failed)" if not summary["size_pass"] else "")
        ax.plot([x + (index - 2) * .30 for x in context["amplitudes"]], exact_bounds, color=color,
                marker=marker, ls="none", ms=6, label=label)
    ax.axhline(protocol["target_power"], color=NEUTRAL, lw=1, ls="--", label="80% gate for lower bounds")
    probability_axis(ax, 1.045)
    ax.set_ylim(-.025, 1.045)
    ax.set_xticks(context["amplitudes"], [f"{value:.2f}" for value in context["amplitudes"]])
    ax.set_xlabel("Absolute wall-mode coefficient (µC/m²)")
    ax.set_ylabel("Minimum cellwise one-sided 95%\nlower detection bound")
    ax.legend(loc="center right", fontsize=7.9, ncols=2, columnspacing=.75, handletextpad=.35)
    return title, "Independent 5 fA terminal noise and nominal fitted rectification family. For each tested absolute physical wall coefficient, the point is the minimum of 12 one-sided 95% Clopper–Pearson detection lower bounds over both signs, three offsets, and two rectification scales. Positions are dodged horizontally by 0.30 µC/m² per protocol. The 80% power gate also requires a passing null gate and power passage at all larger tested coefficients to report a detection limit.", data


def plot_d(ax, context):
    title = "False-positive control across held-out truths"
    heading(ax, "D", title, SCOPE)
    unpaid, paid, labels = named_arms(context)
    arms = [unpaid, paid, *context["schedules"]["baseline_names"]]
    protocol = context["protocol"]
    target = protocol["target_size"]
    paid_support = context["schedules"]["arms"][paid]["terminal_sequence"]
    mechanism = context["mechanisms"]
    salt_axis = mechanism["salt_mM"].tolist()
    voltage_axis = mechanism["voltage_mV"].tolist()
    support = sorted({(row["salt_mM"], row["command_mV"]) for row in paid_support})
    support_range = max(float(np.ptp(mechanism["mean_fA_per_scale"][:, salt_axis.index(salt), voltage_axis.index(voltage)]))
                        for salt, voltage in support)
    if support != [(100, -50), (100, 0), (100, 50)] or support_range > 1e-12:
        raise ValueError("The stated selected paid support or projected mechanism coincidence has changed.")
    values = []
    data = []
    for arm in arms:
        values.append([])
        for truth in TRUTHS:
            rows = [row for row in context["cells"][arm, truth] if row["fraction"] == 0]
            validate_cell_grid(rows, protocol, (0,))
            rows.sort(key=lambda row: (row["offset_mV"], row["rectification_scale_fA"]))
            worst = max(rows, key=lambda row: row["upper95"])
            max_bound = worst["upper95"]
            summary = context["rows"][arm, truth]
            if abs(max_bound - summary["max_null_upper95"]) > 1e-12 or (max_bound <= target) != summary["size_pass"]:
                raise ValueError("Held-out size gate differs between cells and summary.")
            values[-1].append(max_bound)
            data.append({"arm": arm, "truth": truth, "null_upper95": [row["upper95"] for row in rows],
                         "max_upper95": max_bound, "worst_rejections": worst["rejected"], "n": worst["n"],
                         "pass": summary["size_pass"], "residual_rank": summary["residual_dimension"]})
    norm = TwoSlopeNorm(vmin=0, vcenter=target, vmax=1)
    graph = ax.imshow(values, norm=norm, cmap="RdBu_r", aspect="auto", interpolation="nearest")
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            rgb = graph.cmap(norm(value))[:3]
            lightness = .21 * rgb[0] + .72 * rgb[1] + .07 * rgb[2]
            shared_response = arms[i] == paid and list(TRUTHS)[j] in {
                "flat_salt_amplitude", "saturating_salt_amplitude", "quartic_voltage_shape", "access_voltage_quadratic"
            }
            label = f"{100 * value:.2f}" + ("*" if value > target else "") + ("†" if shared_response else "")
            ax.text(j, i, label, ha="center", va="center", fontsize=7.3, color=INK if lightness > .57 else "white")
    row_labels = [labels[arm] + (" (rank 0)" if context["rows"][arm, NOMINAL]["residual_dimension"] == 0 else "")
                  for arm in arms]
    row_labels[arms.index(paid)] = "Selected + modeled rect. reference"
    row_labels[arms.index(PAID_BASE)] = "100 mM full + modeled rect. ref."
    ax.set_yticks(range(len(arms)), row_labels, fontsize=7.5)
    ax.set_xticks(range(len(TRUTHS)), list(TRUTHS.values()), fontsize=7.35)
    ax.tick_params(length=0)
    ax.set_xlabel("Max one-sided 95% null bound (%) · * above 5% · † same sampled interference", fontsize=8.2)
    return title, "Values are the largest one-sided 95% Clopper–Pearson upper null-rejection bound over six held-out cells per arm and truth. An asterisk marks an exact bound above 0.05 before rounding. The zero-rank controls cannot reject. Null bound arrays are ordered first by offset (−0.075, 0, +0.075 mV), then by rectification scale (−5.5, +5.5 fA). Dagger marks the four interference variants that share the same terminal response and modeled reference loading as the fitted family at the selected paid design's 100 mM, −50/0/+50 mV support.", data


def plot_e(ax, context):
    title = "Control precision changes modeled power"
    heading(ax, "E", title, SCOPE)
    _, paid, labels = named_arms(context)
    protocol = context["protocol"]
    data = context["summary"]["control_precision"]
    for name, color, marker, ls in ((paid, RED, "o", "-"), (PAID_BASE, PURPLE, "D", "--"), (BOTH_BASE, BLUE, "s", ":")):
        rows = sorted((row for row in data if row["arm"] == name), key=lambda row: row["control_sd_fA"])
        if [row["control_sd_fA"] for row in rows] != protocol["control_precision_diagnostic_fA"]:
            raise ValueError("The control precision diagnostic is missing a plotted arm or precision.")
        ax.plot([row["control_sd_fA"] for row in rows], [row["oracle_simple_pair_power"] for row in rows],
                color=color, marker=marker, ls=ls, lw=1.55, ms=5, label=labels[name])
    sd = protocol["fit"]["rectification_control_sd_fA"]
    ax.axvline(sd, color=NEUTRAL, ls="--", lw=1, label=f"Assumed control SD ({sd:g} fA)")
    xs = protocol["control_precision_diagnostic_fA"]
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xs))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(min(xs) / 1.2, max(xs) * 1.2)
    ax.minorticks_off()
    probability_axis(ax, 1.035)
    ax.set_xlabel("Hypothetical rectification-control SD (fA)")
    ax.set_ylabel("Simple-pair oracle power")
    ax.legend(loc="upper right", fontsize=8, ncols=1, handletextpad=.45)
    ax.text(.98, .52, "Gaussian simple-pair diagnostic at 5% size", transform=ax.transAxes, color=NEUTRAL,
            fontsize=8.3, ha="right")
    return title, "A Gaussian simple-pair oracle diagnostic at 5% size translates the modeled minimum whitened distance at |fraction|=0.30 to Φ[Φ⁻¹(0.05)+distance]. It varies the SD of a hypothetical paid 100 mM reference with unit loading on the fitted interference and zero wall loading, keeping acquisition cost and 5 fA terminal SD fixed. It is neither compound held-out power nor a measured control specification. The two full-sweep curves nearly coincide.", [{**row, "label": labels[row["arm"]]} for row in data]


def plot_f(ax, context):
    title = "Exact observational alias prevents attribution"
    heading(ax, "F", title, SCOPE)
    unpaid, paid, labels = named_arms(context)
    data = []
    rows = plotted_condition(context["summary"]["alias_rows"])
    if len(rows) != 2 * len(context["selection"]["selected"]):
        raise ValueError("Both alias signs are required for each validated design.")
    for row in rows:
        amp = context["signed_amplitudes"][row["fraction"]]
        if row["projected_mean_difference_norm"] > 1e-9 or row["attribution"] != "unresolved_by_construction":
            raise ValueError("The exact alias figure requires matched means and unresolved attribution.")
        rate = row["rejection_rate_each_story"]
        selected = row["arm"] in (unpaid, paid)
        style = (RED, "v") if amp < 0 else (BLUE, "^")
        ax.scatter(rate, rate, marker=style[1], facecolor="white" if selected else style[0], edgecolor=style[0],
                   s=66 if selected else 25, alpha=1 if selected else .55, linewidths=1.25 if selected else .5,
                   zorder=4 if selected else 3)
        data.append({**row, "label": labels[row["arm"]], "physical_amplitude_uC_m2": amp, "selected_winner": selected,
                     "no_wall_counterfeit_rejection_rate": rate, "wall_mode_rejection_rate": rate})
    ax.plot([0, 1], [0, 1], color=NEUTRAL, ls="--", lw=1.1, zorder=2)
    ax.set_xlim(-.04, 1.04)
    probability_axis(ax, 1.04)
    ax.set_ylim(-.04, 1.04)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Rejection under no-wall counterfeit")
    ax.set_ylabel("Rejection in wall-mode simulation")
    largest = max(context["amplitudes"])
    ax.text(.98, .12, f"Identical parity-even and blind-reference laws\nAttribution unresolved at |A| = {largest:.2f} µC/m²\nPower ≤5% if size ≤5%", ha="right",
            transform=ax.transAxes, color=NEUTRAL, fontsize=8.4)
    legend = [Line2D([], [], marker=marker, ls="", color=color, label=label) for color, marker, label in (
        (BLUE, "^", "Positive wall coefficient"), (RED, "v", "Negative wall coefficient"))]
    legend.append(Line2D([], [], marker="o", ls="", mfc="none", color=NEUTRAL, label="Selected designs outlined"))
    ax.legend(handles=legend, loc="upper left", fontsize=8, handletextpad=.45)
    return title, "Each point pairs a true wall-mode alternative at |fraction|=0.60 with a no-wall counterfeit with the identical joint law in the measured parity-even channel and blind reference. Both stories use the same draws, so all paired rejection counts match exactly. The diagonal is a limit of attribution, not successful power against a size-controlled counterfeit. Any test controlling size on the counterfeit has power on its equal-law alternative no greater than that size.", data


PANELS = {"A": plot_a, "B": plot_b, "C": plot_c, "D": plot_d, "E": plot_e, "F": plot_f}


def render(output, context, sources):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3, "text.color": INK,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": NEUTRAL, "xtick.color": INK, "ytick.color": INK,
                         "legend.frameon": False, "svg.fonttype": "none"})
    panel_dir = output / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(14.8, 12.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=.15, h_pad=.15, wspace=.065, hspace=.065)
    fig.suptitle("Clock-matched designs for wall-charge attribution", fontsize=17, fontweight="semibold")
    evidence = {"metadata": {"scope": "Step 4 synthetic benchmark. The displayed selection and validation condition uses independent 5 fA terminal noise.",
                             "source_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in sources}},
                "panels": {}}
    for (panel, plot), ax in zip(PANELS.items(), axes.flat):
        title, definition, data = plot(ax, context)
        subfig, subax = plt.subplots(figsize=(7.8, 4.55), layout="constrained")
        subfig.get_layout_engine().set(w_pad=.14, h_pad=.14)
        plot(subax, context)
        path = panel_dir / f"panel_{panel}.png"
        subfig.savefig(path, dpi=170, facecolor="white")
        plt.close(subfig)
        evidence["panels"][panel] = {"title": title, "definition": definition,
                                     "image": path.relative_to(output).as_posix(), "data": data}
    fig.savefig(output / "design_diagnostic.png", dpi=190, facecolor="white")
    fig.savefig(output / "design_diagnostic.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)
    (output / "panel_evidence.json").write_text(json.dumps(evidence, separators=(",", ":"), allow_nan=False) + "\n",
                                               encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    results = args.root / "results/step04"
    protocol_path = args.root / "protocol/step04_design.json"
    schedule_path = results / "candidate_schedules.json"
    selection_path = results / "selected_schedules.json"
    mechanism_path = results / "mechanisms.npz"
    cells_path = results / "design_cells.csv"
    summary_path = results / "design_summary.json"
    bank_path = args.root / "results/step03/profile_bank.npz"
    with np.load(mechanism_path, allow_pickle=False) as bank:
        mechanisms = dict(bank)
    with np.load(bank_path, allow_pickle=False) as bank:
        signed_amplitudes = dict(zip(bank["fraction"].tolist(), bank["amplitude_uC_m2"].tolist()))
    summary = read_json(summary_path)
    selection = read_json(selection_path)
    if summary["selection"]["selected"] != selection["selected"]:
        raise ValueError("The selected schedules and held-out results refer to different arms.")
    context = {"schedules": read_json(schedule_path), "selection": selection, "mechanisms": mechanisms,
               "summary": summary, "protocol": read_json(protocol_path), "cells": condition_rows(cells_path),
               "amplitudes": sorted({abs(value) for value in signed_amplitudes.values()} - {0}),
               "signed_amplitudes": signed_amplitudes,
               "rows": {(row["arm"], row["truth"]): row for row in plotted_condition(summary["rows"])}}
    render(results, context, (protocol_path, schedule_path, selection_path, mechanism_path, cells_path, summary_path, bank_path))


if __name__ == "__main__":
    main()
