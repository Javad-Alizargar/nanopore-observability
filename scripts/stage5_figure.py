"""Render Step 5 finite-grid confidence sets and their numerical evidence."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

from stage3_figure import GRID, INK, NEUTRAL, heading, probability_axis, read_json
from stage4_figure import BLUE, GRAY, GREEN, LABELS, PAID_BASE, PURPLE, RED, THREE

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
NOISE = 5.0
RHO = 0.0
GAIN = "offgrid_gain_error"
LEAK = "offgrid_wall_leakage"
FIT = "matched_bank"
CALIBRATED = "calibrated"
CHI_SQUARE = "chi_square"
ALIAS = "alias_admitting"
PAIR = "baseline_100mM_pm50_pair"
SCOPE = "153.5 s charged · independent 5 fA terminal noise"
FLOAT_FIELDS = ("fraction", "amplitude_uC_m2", "offset_mV", "rectification_scale_fA", "noise_fA", "rho",
                "coverage_rate", "coverage_lower95", "coverage_upper95", "cardinality_mean")
COUNT_FIELDS = ("n", "covered", "false_nonzero", "wrong_sign", "sign_declared", "singleton", "zero_only",
                "zero_or_nonzero", "both_signs_no_zero", "sign_plus", "sign_minus", "model_inadequate")
DECISION_FIELDS = ("zero_only", "zero_or_nonzero", "both_signs_no_zero", "sign_plus", "sign_minus", "model_inadequate")


def read_cells(path, protocol):
    blocks = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            for field in FLOAT_FIELDS:
                row[field] = float(row[field])
            for field in COUNT_FIELDS:
                row[field] = int(row[field])
            n = row["n"]
            if (sum(row[field] for field in DECISION_FIELDS) != n or abs(row["covered"] / n - row["coverage_rate"]) > 1e-12
                    or row["sign_declared"] != row["sign_plus"] + row["sign_minus"]):
                raise ValueError("Stored finite-grid outcome counts disagree with the denominator.")
            blocks[row["arm"], row["truth"], row["method"], row["noise_fA"], row["rho"]].append(row)
    expected_offsets = protocol["validation_offsets_mV"]
    expected_scales = protocol["validation_rectification_scales_fA"]
    expected_grid = sorted((a, b) for a in expected_offsets for b in expected_scales)
    for block in blocks.values():
        by_endpoint = defaultdict(list)
        for row in block:
            by_endpoint[row["amplitude_uC_m2"]].append((row["offset_mV"], row["rectification_scale_fA"]))
        if len(by_endpoint) != 7 or any(sorted(grid) != expected_grid for grid in by_endpoint.values()):
            raise ValueError("Unexpected or incomplete signed amplitude/offset/scale validation grid.")
    return blocks


def get_cells(context, arm, truth, method=CALIBRATED, noise=NOISE, rho=RHO):
    return context["blocks"][arm, truth, method, noise, rho]


def worst_coverage(rows):
    lower = min(rows, key=lambda cell: cell["coverage_lower95"])
    return {"minimum_lower95": lower["coverage_lower95"], "matching_upper95": lower["coverage_upper95"],
            "coverage_rate": lower["coverage_rate"], "covered": lower["covered"], "n": lower["n"],
            "signed_amplitude_uC_m2": lower["amplitude_uC_m2"], "offset_mV": lower["offset_mV"],
            "rectification_scale_fA": lower["rectification_scale_fA"]}


def probability_window(ax, values, target=None):
    probability_axis(ax, 1.035)
    start = min(min(values), 1 if target is None else target)
    bottom = max(0, start - .045)
    step = .02 if bottom >= .87 else .05 if bottom >= .65 else .20
    ax.set_yticks([round(i * step, 5) for i in range(ceil(bottom / step), round(1 / step) + 1)])
    ax.set_ylim(bottom, 1.035)


def plot_a(ax, context):
    title = "Profile cutoffs vary across signed grid levels"
    heading(ax, "A", title, SCOPE)
    rows = context["cutoffs"]
    reference = rows[context["arms"][0]]["chi_square_cutoff"]
    amplitudes = context["amplitudes"]
    data = []
    for i, arm in enumerate(context["arms"]):
        row = rows[arm]
        if row["chi_square_cutoff"] != reference:
            raise ValueError("The shared chi-square reference cutoff is inconsistent.")
        if [max(scores) for scores in row["calibration_order_statistics"]] != row["cutoffs"]:
            raise ValueError("The recorded cutoff disagrees with its maximum calibration order statistic.")
        paired = dict(zip(row["amplitude_uC_m2"], row["cutoffs"]))
        cutoffs = [paired[a] for a in amplitudes]
        label, color, marker = context["styles"][arm]
        ax.plot([a + (i - 2) * .37 for a in amplitudes], cutoffs, marker=marker, color=color,
                ls="none", label=label, ms=5.5)
        data.append({"arm": arm, "label": label, "amplitude_uC_m2": amplitudes, "profile_drop_cutoffs": cutoffs,
                     "alias_linked_cutoff": row["alias_linked_cutoff"], "chi_square_cutoff": reference,
                     "residual_rank": row["residual_dimension"], "calibration_draws_per_cell": context["protocol"]["calibration_draws_per_cell"],
                     "calibration_total_cells": context["summary"]["calibration_total_cells"],
                     "calibration_order_1_based": context["summary"]["calibration_order"]})
    ax.axhline(reference, color=NEUTRAL, ls="--", lw=1, label="Shared χ²(1) 95% comparator")
    ax.grid(axis="y", color=GRID, linewidth=.65)
    ax.set_axisbelow(True)
    ymax = max(max(row["profile_drop_cutoffs"]) for row in data)
    ax.set_ylim(-.12, max(reference, ymax) * 1.22)
    ax.set_xlabel("Signed wall-mode coefficient (µC/m²)")
    ax.set_ylabel("Profile-drop cutoff (dimensionless)")
    ax.set_xticks(amplitudes, [f"{a:.2f}" if a else "0" for a in amplitudes])
    ax.legend(loc="best", fontsize=7.8, ncols=2, handletextpad=.45, columnspacing=.85)
    return title, "At independent 5 fA terminal noise, each signed grid coefficient is retained when its profile drop is at or below its calibrated threshold. Thresholds maximize the calibrated order statistic over 27 finite radius/access/offset cells per hypothesis. A combined tolerance budget covers all prescribed calibration cells. The shared χ²(1) 95% cutoff is a reference comparator. Display offsets of −0.74, −0.37, 0, +0.37, and +0.74 µC/m² separate the five protocol markers around each tested coefficient.", data


def plot_b(ax, context):
    title = "Coverage on fresh fine-grid transport solutions"
    nr, nz = context["forward_truth"]["grid_cell_nodes_nr_nz"]
    heading(ax, "B", title, f"{nr}×{nz} finite-volume truth · " + SCOPE)
    data = []
    for geometry, truth in enumerate(context["fresh"]):
        for i, arm in enumerate(context["arms"]):
            label, color, marker = context["styles"][arm]
            endpoints = []
            for method in (CALIBRATED, CHI_SQUARE):
                rows = get_cells(context, arm, truth, method)
                row = {"arm": arm, "label": label, "truth": truth, "method": method, **worst_coverage(rows)}
                data.append(row)
                endpoints.append(row["minimum_lower95"])
            x = geometry + (i - 2) * .145
            ax.plot([x - .018, x + .018], endpoints, color=color, lw=.85, alpha=.5)
            ax.scatter(x - .018, endpoints[0], color=color, marker=marker, s=45, zorder=3)
            ax.scatter(x + .018, endpoints[1], color=color, marker=marker, facecolors="white", s=32, zorder=4, lw=1.1)
    target = context["protocol"]["target_coverage"]
    ax.axhline(target, color=NEUTRAL, ls="--", lw=1)
    probability_window(ax, [row["minimum_lower95"] for row in data], target)
    ax.set_xlim(-.47, len(context["fresh"]) - .53)
    definition = context["forward_truth"]
    coordinates = {name: (radius, access) for name, radius, access in
                   zip(definition["truth_names"], definition["radius_nm"], definition["access_multiplier"])}
    ax_labels = [f"{context['geometry_labels'][name]}\n{coordinates[name][0]:g} nm, {coordinates[name][1]:g}× access"
                 for name in context["fresh"]]
    ax.set_xticks(range(len(context["fresh"])), ax_labels)
    ax.set_xlabel("Fresh finite-volume truth geometry")
    ax.set_ylabel("Minimum one-sided 95% lower\nbound on coefficient coverage")
    handles = [Line2D([], [], ls="none", marker=marker, color=color, label=label)
               for label, color, marker in context["styles"].values()]
    handles.extend((Line2D([], [], ls="none", marker="o", color=NEUTRAL, label="Calibrated"),
                    Line2D([], [], ls="none", marker="o", mfc="white", color=NEUTRAL, label="χ² comparator")))
    ax.legend(handles=handles, loc="lower right", fontsize=7.4, ncols=3, columnspacing=.75, handletextpad=.35,
              frameon=True, facecolor="white", edgecolor="none", framealpha=.9)
    return title, "Points show the minimum cellwise exact one-sided 95% coverage lower bound over seven signed amplitudes, three electrode offsets and two interference scales, using fresh fine-grid finite-volume truth. The truth and fit share the continuum transport assumptions and solver implementation. The dashed 95% coverage target is a reference, and markers describe per-cell bounds rather than simultaneous validation coverage. Filled markers are calibrated and open markers use the χ²(1) reference cutoff. Rank zero attains coverage by retaining the whole grid.", data


def correct_sign_count(row):
    return row["sign_plus"] if row["amplitude_uC_m2"] > 0 else row["sign_minus"]


def plot_c(ax, context):
    title = "Set size and correct-sign rates at each magnitude"
    truth = context["offgrid"]
    heading(ax, "C", title, "Fresh off-grid geometry · " + SCOPE)
    arms = context["arms"]
    data = []
    shades = ("o", "s", "D")
    for arm in arms:
        cells = get_cells(context, arm, truth)
        label, color, _ = context["styles"][arm]
        for amp, marker in zip(context["absolute"], shades):
            rows = [row for row in cells if abs(row["amplitude_uC_m2"]) == amp]
            n = sum(row["n"] for row in rows)
            mean_cardinality = sum(row["n"] * row["cardinality_mean"] for row in rows) / n
            worst = min(rows, key=lambda row: correct_sign_count(row) / row["n"])
            correct = correct_sign_count(worst)
            min_rate = correct / worst["n"]
            ax.scatter(mean_cardinality, min_rate, color=color, marker=marker, s=51, alpha=.92)
            data.append({"arm": arm, "label": label, "truth": truth, "abs_amplitude_uC_m2": amp,
                         "mean_grid_levels_retained": mean_cardinality, "worst_cell_correct_signed_count": correct,
                         "worst_cell_n": worst["n"], "minimum_unconditional_correct_sign_rate": min_rate,
                         "cell_count": len(rows), "total_draws": n, "worst_cell_signed_amplitude_uC_m2": worst["amplitude_uC_m2"],
                         "worst_cell_offset_mV": worst["offset_mV"], "worst_cell_rectification_scale_fA": worst["rectification_scale_fA"]})
    probability_axis(ax, 1.04)
    ax.set_ylim(-.022, 1.04)
    ax.set_xlim(.85, 7.15)
    ax.set_xticks(range(1, 8))
    ax.set_xlabel("Mean number of retained discrete labels")
    ax.set_ylabel("Worst-cell unconditional\ncorrect-sign rate")
    handles = [Line2D([], [], ls="none", marker="o", color=color, label=label)
               for label, color, _ in context["styles"].values()]
    handles.extend(Line2D([], [], ls="none", marker=shape, mfc="white", color=NEUTRAL, label=f"|A| = {a:.2f} µC/m²")
                   for a, shape in zip(context["absolute"], shades))
    ax.legend(handles=handles, loc="best", fontsize=7.6, ncols=2, handletextpad=.38, columnspacing=.85)
    return title, "Calibrated sets at fresh off-grid transport truth. For each tested |A| (µC/m²), count the retained discrete labels and average over both physical signs, three offsets and two interference scales. The mean count measures cardinality. The vertical coordinate is the minimum correct-sign rate over those 12 cells, with all draws in each cell in the denominator. A set retaining zero or both signs gives no directional declaration. Rank zero retains all seven labels and gives no directional claim.", data


def plot_d(ax, context):
    title = "Imperfect control transfer challenges coverage"
    heading(ax, "D", title, "Fresh off-grid geometry · " + SCOPE)
    truths = (context["offgrid"], GAIN, LEAK)
    labels = ("Ideal transfer", "Gain = 0.75", "Wall leakage = 0.25")
    target = context["protocol"]["target_coverage"]
    data = []
    for i, arm in enumerate((context["paid"], PAID_BASE)):
        label, color, marker = context["styles"][arm]
        y = []
        for truth, transfer in zip(truths, labels):
            rows = get_cells(context, arm, truth)
            info = worst_coverage(rows)
            null_rows = [row for row in rows if not row["amplitude_uC_m2"]]
            max_false = max(row["false_nonzero"] / row["n"] for row in null_rows)
            max_flag = max(row["model_inadequate"] / row["n"] for row in rows)
            y.append(info["minimum_lower95"])
            data.append({"arm": arm, "label": label, "truth": truth, "transfer_setting": transfer,
                         "coverage_cells_minimized": len(rows), **info,
                         "max_false_nonzero_at_zero": max_false, "max_model_inadequate_rate": max_flag})
        ax.plot([j + (i - .5) * .16 for j in range(len(truths))], y, color=color, marker=marker,
                ls="none", ms=7, label=label)
    ax.axhline(target, color=NEUTRAL, lw=1, ls="--", label="95% coverage target")
    probability_window(ax, [row["minimum_lower95"] for row in data], target)
    ax.set_xlim(-.43, 2.43)
    ax.set_xticks(range(len(truths)), labels)
    ax.set_xlabel("Synthetic control gain and wall-leakage fractions (dimensionless)")
    ax.set_ylabel("Minimum cellwise one-sided 95% lower\nbound on true-amplitude coverage (%)")
    ax.legend(loc="best", fontsize=8, handletextpad=.45)
    return title, "Separate synthetic gain and leakage challenges at fresh off-grid geometry. Dimensionless gain 0.75 multiplies rectification amplitude with zero wall leakage. Dimensionless leakage 0.25 transfers that fraction of the signed wall even-current contrast to the reference with gain one. The fit stays ideal. Exact one-sided 95% coverage lower bounds are pointwise before minimization across 42 cells (seven signed levels, three offsets and two scales).", data


def plot_e(ax, context):
    title = "Admitting an exact alias can withhold attribution"
    heading(ax, "E", title, "Paired parity-even and blind-reference laws · " + SCOPE)
    arms = context["arms"]
    rows = context["summary"]["alias_rows"]
    data = []
    metrics = (("calibrated_max_zero_omitted", "Ordinary: zero omitted", RED, "x", -.225),
               ("alias_max_zero_omitted", "Alias-admitting: zero omitted", PURPLE, "P", -.075),
               ("alias_min_both_retained", "Alias-admitting: zero and endpoint retained", BLUE, "o", .075),
               ("alias_min_unresolved", "Alias-admitting: unresolved", GREEN, "D", .225))
    for i, arm in enumerate(arms):
        chosen = [row for row in rows if row["arm"] == arm and row["noise_fA"] == NOISE and row["rho"] == RHO
                  and row["truth"] in context["fresh"] and row["method"] in (CALIBRATED, ALIAS)]
        groups = {m: [row for row in chosen if row["method"] == m] for m in (CALIBRATED, ALIAS)}
        expected = {(truth, sign * context["absolute"][-1]) for truth in context["fresh"] for sign in (-1, 1)}
        if any(len(group) != len(expected) or {(row["truth"], row["amplitude_uC_m2"]) for row in group} != expected
               for group in groups.values()):
            raise ValueError("Missing fresh geometry or signed endpoint in the exact-alias groups.")
        if (any(row["projected_mean_difference_norm"] > 1e-9 for row in chosen)
                or any(row["contains_both"] != row["contains_endpoint"] for row in groups[ALIAS])
                or any(row["unsupported_endpoint_attribution"] != row["contains_endpoint"] - row["contains_both"]
                       for row in chosen)):
            raise ValueError("The linked alias set does not retain zero whenever it retains the endpoint.")
        summary = {
            "arm": arm,
            "calibrated_max_zero_omitted": max((r["n"] - r["contains_zero"]) / r["n"] for r in groups[CALIBRATED]),
            "alias_max_zero_omitted": max((r["n"] - r["contains_zero"]) / r["n"] for r in groups[ALIAS]),
            "alias_min_both_retained": min(r["contains_both"] / r["n"] for r in groups[ALIAS]),
            "alias_min_unresolved": min(r["unresolved"] / r["n"] for r in groups[ALIAS]),
            "calibrated_max_unsupported_paired_endpoint": max(r["unsupported_endpoint_attribution"] / r["n"]
                                                             for r in groups[CALIBRATED]),
            "alias_max_unsupported_paired_endpoint": max(r["unsupported_endpoint_attribution"] / r["n"]
                                                        for r in groups[ALIAS]),
            "paired_alias_cells": chosen,
        }
        for field, label, color, shape, delta in metrics:
            ax.plot(summary[field], i + delta, ls="none", color=color, marker=shape, ms=6.2,
                    label=label if i == 0 else None)
        data.append(summary)
    ax.set_xlim(-.035, 1.035)
    ax.set_ylim(4.8, -.50)
    ax.set_yticks(range(len(arms)), [context["styles"][arm][0] for arm in arms], fontsize=8.1)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Worst-case paired alias outcome rate")
    ax.grid(axis="x", color=GRID, linewidth=.65)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", fontsize=7.2, ncols=2, columnspacing=.6, handletextpad=.4,
              frameon=True, facecolor="white", edgecolor="none", framealpha=.92)
    return title, "A nonzero endpoint and its zero-wall counterfeit share their parity-even and blind-reference observations and every draw. Across the four sign-by-geometry cells per arm, crosses and pluses show maximum zero-omission percentages. Dots and diamonds show separate minimum percentages for joint zero-and-endpoint retention and unresolved status. Unsupported paired-endpoint attribution means keeping that endpoint and excluding zero. The alias-admitting fit keeps zero whenever it keeps an admitted endpoint. Joint retention is an empirical result.", data


def plot_f(ax, context):
    title = "Directional declarations across noise conditions"
    protocol = context["protocol"]
    truth = context["offgrid"]
    arm = context["paid"]
    largest_positive = context["absolute"][-1]
    heading(ax, "F", title, f"Selected paid control · fresh off-grid truth · A = +{largest_positive:.2f} µC/m² · 153.5 s")
    categories = (
        ("sign_plus", "Correct positive sign", BLUE),
        ("sign_minus", "Wrong negative sign", RED),
        ("zero_or_nonzero", "Zero and nonzero retained", "#c6d1df"),
        ("both_signs_no_zero", "Both signs without zero", PURPLE),
        ("zero_only", "Only zero", "#828b9a"),
        ("model_inadequate", "Absolute misfit flag", "#ac7528"),
    )
    scenarios = protocol["noise_scenarios"]
    rare = {(20.0, 0.0): ("model_inadequate", "misfit"), (5.0, 0.3): ("zero_or_nonzero", "zero + nonzero")}
    data = []
    for i, condition in enumerate(scenarios):
        rows = [row for row in get_cells(context, arm, truth, noise=condition["noise_fA"], rho=condition["rho"])
                if row["amplitude_uC_m2"] == largest_positive]
        if len(rows) != len(protocol["validation_offsets_mV"]) * len(protocol["validation_rectification_scales_fA"]):
            raise ValueError("Missing offset or scale block for the positive endpoint.")
        total = sum(row["n"] for row in rows)
        bottom = 0
        counts = {}
        for key, label, color in categories:
            counts[key] = sum(row[key] for row in rows)
            rate = counts[key] / total
            ax.bar(i, rate, bottom=bottom, width=.52, color=color, label=label if i == 0 else None,
                   edgecolor="white", linewidth=.65)
            bottom += rate
        sign_rate = counts["sign_plus"] / total
        ax.text(i, sign_rate * .52, f"{sign_rate:.2%}", ha="center", va="center", color="white", fontweight="medium")
        rare_outcome = rare.get((condition["noise_fA"], condition["rho"]))
        if rare_outcome:
            key, label = rare_outcome
            ax.text(i, 1.040, f"{counts[key]:,}/{total:,} {label}\n({counts[key] / total:.2%})", color=INK,
                    fontsize=7.2, ha="center", va="center")
        data.append({"arm": arm, "truth": truth, "amplitude_uC_m2": largest_positive, **condition,
                     "pooled_draws": total, "offset_by_scale_cells": len(rows), "decision_counts": counts,
                     "coverage_count": sum(row["covered"] for row in rows)})
    probability_axis(ax, 1.10)
    ax.set_xticks(range(len(scenarios)), [f"{row['noise_fA']:g} fA\nρ = {row['rho']:g}" for row in scenarios])
    ax.set_xlabel("Plateau-mean current SD and within-salt lag-1 correlation")
    ax.set_ylabel("Fraction of held-out draws")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), fontsize=7.4, ncols=3, columnspacing=.7, handletextpad=.45)
    return title, "Calibrated sets at the largest positive physical coefficient in the fresh off-grid geometry for the selected paid design. Each bar pools 12,288 draws from three offsets and two interference strengths, and only one-sign nonzero sets support a directional declaration. At independent 20 fA, five draws (0.04%) trigger an absolute misfit flag and return the full grid as a separate outcome. At 5 fA with ρ=0.3, two draws (0.02%) retain zero and nonzero labels.", data


PANELS = {"A": plot_a, "B": plot_b, "C": plot_c, "D": plot_d, "E": plot_e, "F": plot_f}


def render(output, panels, context, sources):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3, "text.color": INK,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": NEUTRAL, "xtick.color": INK, "ytick.color": INK,
                         "legend.frameon": False, "svg.fonttype": "none"})
    panel_dir = output / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(14.8, 12.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=.15, h_pad=.15, wspace=.06, hspace=.07)
    fig.suptitle("Calibrated confidence sets for signed wall charge", fontsize=17, fontweight="semibold")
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
    fig.savefig(output / "inference_diagnostic.png", dpi=190, facecolor="white")
    fig.savefig(output / "inference_diagnostic.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)
    (output / "panel_evidence.json").write_text(json.dumps(evidence, separators=(",", ":"), allow_nan=False) + "\n",
                                               encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    results = args.root / "results/step05"
    protocol_path = args.root / "protocol/step05_inference.json"
    selection_path = args.root / "results/step04/selected_schedules.json"
    cells_path = results / "inference_cells.csv"
    summary_path = results / "inference_summary.json"
    forward_path = results / "forward_truth.json"
    protocol = read_json(protocol_path)
    summary = read_json(summary_path)
    if sha256(cells_path.read_bytes()).hexdigest() != summary["cells_sha256"]:
        raise ValueError("Held-out confidence-set results differ from the summary's cell hash.")
    selected = read_json(selection_path)["winners"]
    paid, unpaid = selected["paid_rectification_control"], selected["terminal_only"]
    arms = [paid, PAID_BASE, unpaid, THREE, PAIR]
    if set(arms) != set(protocol["arms"]):
        raise ValueError("The figure arms disagree with the fixed inference protocol.")
    cutoffs = {row["arm"]: row for row in summary["cutoffs"] if row["noise_fA"] == NOISE and row["rho"] == RHO}
    amplitudes = sorted(cutoffs[paid]["amplitude_uC_m2"])
    if len(amplitudes) != 7:
        raise ValueError("The figure covers the seven signed hypotheses only.")
    blocks = read_cells(cells_path, protocol)
    fresh = sorted({truth for _, truth, _, _, _ in blocks} - {FIT, GAIN, LEAK})
    offgrid = "fine_grid_off_geometry"
    if set(fresh) != {"fine_grid_nominal", offgrid}:
        raise ValueError("Expected fresh nominal and off-grid transport truths.")
    fresh = [name for name in fresh if name != offgrid] + [offgrid]
    context = {
        "evidence_scope": "Step 5 synthetic finite-grid confidence sets at the 153.5 s cost. Fresh transport truth uses the same finite-volume physics and implementation at a finer resolution.",
        "summary": summary, "protocol": protocol, "blocks": blocks, "cutoffs": cutoffs, "fresh": fresh, "offgrid": offgrid,
        "forward_truth": read_json(forward_path),
        "amplitudes": amplitudes, "absolute": sorted({abs(value) for value in amplitudes} - {0}),
        "arms": arms, "paid": paid, "geometry_labels": dict(zip(fresh, ("Fresh nominal", "Fresh off-grid"))),
        "styles": {paid: ("Selected + rect. control", RED, "o"), PAID_BASE: ("100 mM full + control", PURPLE, "D"),
                   unpaid: ("Selected without control", BLUE, "s"), THREE: (LABELS[THREE], GREEN, "^"),
                   PAIR: ("100 mM pair (rank 0)", GRAY, "P")},
    }
    render(results, PANELS, context, (protocol_path, selection_path, cells_path, summary_path, forward_path))


if __name__ == "__main__":
    main()
