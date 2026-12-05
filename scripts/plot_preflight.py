"""Verify the Step 1 panel evidence and render the six-panel pilot figure."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np


COLORS = {10.0: "#0072B2", 100.0: "#D55E00", 1000.0: "#007F66"}
STYLES = {"even_twin": ("s", "--", "Even pair"), "odd_mirror": ("o", "-", "Odd mirror pair")}
PROFILES = {
    "uniform": ("#313840", "-", "Uniform"),
    "even_plus": ("#0072B2", "-", "Even +"),
    "even_minus": ("#0072B2", "--", "Even −"),
    "odd_plus": ("#D55E00", "-", "Odd +"),
    "odd_minus": ("#D55E00", "--", "Odd −"),
}
GRID = (41, 121)
NOMINAL_GATE = 10.0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(path):
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        for key in ("nr", "nz"):
            row[key] = int(row[key])
        for key in ("salt_mM", "voltage_mV", "current_A", "current_pA", "wall_mean_q"):
            row[key] = float(row[key])
    ids = [(r["study"], r["nr"], r["nz"], r["salt_mM"], r["voltage_mV"], r["profile"]) for r in rows]
    require(len(ids) == len(set(ids)), "Duplicate solver case identifier")
    return rows


def select_main(rows):
    return [r for r in rows if r["study"] == "main" and (r["nr"], r["nz"]) == GRID]


def numerical_screen(report):
    tight = {(r["salt_mM"], r["voltage_mV"], r["pair"]): r for r in report["tolerance_checks"]}
    coarse = {
        (r["salt_mM"], r["voltage_mV"], r["pair"]): r for r in report["mesh_checks"]
        if r["old_grid"] == [21, 61] and r["new_grid"] == list(GRID)
    }
    reflection = max(r["absolute_current_reflection_residual_fA"] for r in report["reflection"])
    screen = []
    for check in report["mesh_checks"]:
        if check["old_study"] != "main" or check["old_grid"] != list(GRID) or check["new_study"] != "mesh_check":
            continue
        key = check["salt_mM"], check["voltage_mV"], check["pair"]
        tolerance_shift = tight[key]["absolute_contrast_shift_fA"]
        old, new = check["old_current_contrast_fA"], check["new_current_contrast_fA"]
        earliest = coarse[key]["old_current_contrast_fA"]
        coarse_shift = coarse[key]["absolute_contrast_shift_fA"]
        floor = max(coarse_shift, check["absolute_contrast_shift_fA"], tolerance_shift, reflection)
        ratio = abs(old) / floor if floor > 0 else None
        sign_stable = old * new > 0 and earliest * old > 0
        screen.append({
            "salt_mM": key[0], "voltage_mV": key[1], "pair": key[2],
            "current_contrast_41_fA": old, "current_contrast_61_fA": new,
            "mesh_shift_21_to_41_fA": coarse_shift, "mesh_shift_41_to_61_fA": check["absolute_contrast_shift_fA"],
            "tolerance_shift_fA": tolerance_shift,
            "reflection_residual_max_fA": reflection, "observed_floor_fA": floor, "contrast_over_floor": ratio,
            "sign_stable": sign_stable, "passes_provisional_numerical_gate": bool(sign_stable and ratio is not None and ratio >= NOMINAL_GATE),
        })
    require(len(screen) == 12, "Finest-aperture numerical checks are incomplete")
    return screen


def validate(report, rows, pairs, curves, charge_map, screen):
    design, overview = report["design"], report["summary"]
    require(len(rows) == overview["verified_cases"], "CSV and report count disagree")
    q = {name: np.asarray(vector) for name, vector in curves["wall_profiles_q"].items()}
    require(set(q) == set(PROFILES), "Profile set differs from figure design")
    for name, vector in q.items():
        require(np.all(vector < 0), f"Dimensionless wall sign changed for {name}")
        require(np.isclose(vector.mean(), design["wall_mean_q"], atol=1e-14, rtol=0), f"Nonmatching axial mean for {name}")
    require(np.allclose(q["odd_plus"], q["odd_minus"][::-1], atol=1e-14, rtol=0), "Odd mirror failure")
    require(np.allclose(q["even_plus"], q["even_plus"][::-1], atol=1e-14, rtol=0), "Even reflection failure")
    mobile_map = np.asarray(charge_map["net_charge_difference"])
    r, z = np.asarray(charge_map["r_over_R"]), np.asarray(charge_map["z_over_L"])
    require(mobile_map.shape == (*GRID,), "Representative mesh shape mismatch")
    require(np.all(np.isfinite(mobile_map)) and np.max(np.abs(mobile_map)) > 0, "Invalid signed field difference")
    require(charge_map["salt_mM"] == curves["salt_mM"] and charge_map["voltage_mV"] == curves["voltage_mV"], "Different map and curve conditions")
    inner, outer = np.clip(r - (r[1] - r[0]) / 2, 0, 1), np.clip(r + (r[1] - r[0]) / 2, 0, 1)
    weights = np.maximum(0, outer**2 - np.maximum(design["near_wall_radius_fraction"], inner)**2)
    mean_difference = (weights @ mobile_map) / weights.sum()
    original = curves["shell_mean_charge_cplus_minus_cminus"]
    expected = np.asarray(original["even_minus"]) - np.asarray(original["even_plus"])
    field_check = float(np.max(np.abs(mean_difference - expected)))
    require(field_check < 1e-13, "Shell average does not match recorded axial curves")

    main = select_main(rows)
    currents = {(x["salt_mM"], x["voltage_mV"], x["profile"]): x["current_A"] for x in main}
    threshold = design["current_absolute_tolerance_A"]
    zero = max(abs(x["current_A"]) for x in rows if x["voltage_mV"] == 0)
    require(zero <= threshold, "Unexpected zero-bias current")
    require(all(np.sign(x["current_A"]) == np.sign(x["voltage_mV"]) for x in main if x["voltage_mV"]), "Signed current inconsistent with bias")
    require(all(x["current_pA"] == x["current_A"] * 1e12 for x in main), "Current display unit conversion differs from raw amperes")
    current_error = 0.0
    mirror_error = 0.0
    for item in pairs:
        salt, bias, pair = item["salt_mM"], item["voltage_mV"], item["pair"]
        base = "even" if pair == "even_twin" else "odd"
        a, b = currents[(salt, bias, base + "_plus")], currents[(salt, bias, base + "_minus")]
        current_error = max(current_error, abs((a - b) * 1e15 - item["current_difference_fA"]))
        if base == "odd":
            reverse = currents[(salt, -bias, base + "_plus")]
            mirror_error = max(mirror_error, abs(((a - b) - (a + reverse)) * 1e15))
    require(current_error <= 1e-10, "Recorded current contrast fails CSV readback")
    require(mirror_error <= 1.01 * overview["maximum_absolute_reflection_residual_fA"] + 1e-10, "Mirror-to-parity identity fails")
    positive = [x for x in pairs if x["voltage_mV"] > 0]
    require(all(x["relative_volume_charge_difference"] > 0 and x["absolute_current_difference_fA"] > 0 for x in positive), "Nonpositive value entered logarithmic comparison")
    positive_high = [x for x in positive if x["voltage_mV"] == 50]
    positive_screen = [x for x in screen if x["voltage_mV"] == 50]
    return {
        "scope": design["limits"] + " Gray outlines identify +50 mV cases that fall below a provisional criterion across both mesh transitions, solver tolerance and reflection residual. Lower-bias points have two-grid checks only. The criterion is an observed-refinement heuristic, not a certified discretization bound.",
        "figure": "step01_figure1_pilot.png",
        "summary": {**overview, "source_revision": report["source"]["revision"], "grid_41_plus_50_mV": positive_high, "three_grid_tolerance_gate": screen,
                    "provisional_gate_factor": NOMINAL_GATE, "signals_interpreted_as_experimental_thresholds": False},
        "panels": {
            "1A": {"profiles": len(q), "active_nodes_each": len(q["uniform"]), "mean_q": {k: float(v.mean()) for k,v in q.items()},
                    "extrema_q": {k: [float(v.min()), float(v.max())] for k,v in q.items()},
                    "mean_type": "Equal-weight active axial nodes, constant circumference cylinder. Continuous even-profile centering is checked separately.",
                    "q_dimensionless": True, "mirror_checked": True},
            "1B": {"mesh_nodes": list(mobile_map.shape), "salt_mM": charge_map["salt_mM"], "voltage_mV": charge_map["voltage_mV"], "quantity": "even_minus minus even_plus dimensionless mobile c+−c−", "max_abs_mobile_difference": float(np.max(np.abs(mobile_map))), "shell_mean_readback_max_error": field_check},
            "1C": {"solver_currents_plotted": len(main), "all_ampere_to_picoampere_conversions_checked": True, "global_max_zero_bias_current_A": zero,
                    "polarity_check": "All nonzero-bias plotted currents agree in sign with supplied bias. Curves nearly overlap within a salt at this display scale.",
                    "max_axial_current_range_relative_nonzero": overview["maximum_relative_axial_current_range_nonzero_bias"]},
            "1D": {"paired_current_points": len(pairs), "csv_recompute_max_error_fA": current_error, "odd_pair_minus_twice_even_component_max_fA": mirror_error, "positive_50mV_contrasts": positive_high, "lower_bias_mesh_resolution": "A third-grid check was not used away from ±50 mV."},
            "1E": {"numerical_gate_factor": NOMINAL_GATE, "plus_50mV_checks": positive_screen, "all_signed_checks": screen, "count_passes": sum(x["passes_provisional_numerical_gate"] for x in screen),
                    "discretization_note": "Changes in contrast across grids include the per-grid even-mode centering in the core sweep. No logarithm is taken of zero in this panel. The fixed-input control is separate."},
            "1F": {"positive_pairs_plotted": len(positive), "relative_shell_L2_range": [min(x["relative_volume_charge_difference"] for x in positive), max(x["relative_volume_charge_difference"] for x in positive)],
                    "volume_L2_definition": design["near_wall_volume_l2"], "plus_50mV_examples": positive_high,
                    "plotted_rows": [{k:x[k] for k in ("salt_mM","voltage_mV","pair","absolute_current_difference_fA","relative_volume_charge_difference")} for x in positive],
                    "noise_scaled": False},
        },
    }


def render(out, cases, pairs, design, curve, field, check, panel_dir=None):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#262D35", "text.color": "#262D35",
                         "xtick.color": "#262D35", "ytick.color": "#262D35", "legend.frameon": False,
                         "axes.titleweight": "bold", "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 9.3), layout="constrained")
    fig.suptitle("Same-mean wall-charge profiles can give very different terminal signatures",
                 x=0.02, ha="left", fontsize=19, fontweight="bold")
    labels = ("Prescribed wall profiles", "Mobile charge difference inside the pore", "Steady signed I–V",
              "Current difference between profiles", "Contrast relative to observed numerical change",
              "Field contrast versus terminal contrast")
    for k, (ax, title) in enumerate(zip(axes.flat, labels)):
        ax.set_title(f"{chr(65+k)}   {title}", loc="left", fontsize=12, pad=11)
        ax.grid(axis="y", color="#DCE2E7", linewidth=0.65, alpha=0.7)
        ax.set_axisbelow(True)

    ax = axes[0, 0]
    for name, (color, ls, label) in PROFILES.items():
        ax.plot(curve["wall_z_over_L"], curve["wall_profiles_q"][name], color=color, linestyle=ls, label=label, lw=1.75)
    ax.set(xlabel="Axial position, z/L", ylabel="Dimensionless wall input, q")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.18), fontsize=8)

    ax = axes[0, 1]
    values = np.asarray(field["net_charge_difference"])
    bound = np.max(np.abs(values))
    heat = ax.pcolormesh(field["z_over_L"], field["r_over_R"], values, shading="nearest", cmap="RdBu_r",
                        norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound))
    ax.axhline(design["near_wall_radius_fraction"], color="#1B242B", lw=0.9, ls="--")
    ax.text(.59, .82, "Shell cutoff: r/R = 0.8", fontsize=8,
            bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none", "pad": 2})
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Axial position, z/L", ylabel="Radial position, r/R")
    ax.text(0.02, 0.03, "100 mM, +50 mV\nEven − minus Even +", transform=ax.transAxes, fontsize=8,
            bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none", "pad": 3})
    bar = fig.colorbar(heat, ax=ax, shrink=.84, pad=.02)
    bar.set_label("Mobile c⁺ − c⁻ difference (dimensionless)", fontsize=8)
    inset = ax.inset_axes([.55, .085, .41, .24])
    shell = curve["shell_mean_charge_cplus_minus_cminus"]
    inset.plot(curve["z_over_L"], np.asarray(shell["even_minus"]) - np.asarray(shell["even_plus"]), color="#283744", lw=1)
    inset.axhline(0, color="#8897A0", lw=.5)
    inset.set_title("Shell-average difference", fontsize=7, pad=2)
    inset.tick_params(labelsize=7)
    inset.set_xticks([0, .5, 1])

    ax = axes[0, 2]
    for salt, color in COLORS.items():
        for profile in PROFILES:
            chosen = sorted((x for x in cases if x["salt_mM"] == salt and x["profile"] == profile), key=lambda x:x["voltage_mV"])
            ax.plot([x["voltage_mV"] for x in chosen], [x["current_pA"] for x in chosen], color=color,
                    lw=1.4 if profile == "uniform" else .7, alpha=1 if profile == "uniform" else .35,
                    marker="o" if profile == "uniform" else None, markersize=3, label=f"{salt:g} mM" if profile == "uniform" else None)
    ax.set_yscale("symlog", linthresh=8)
    ax.set_yticks([-1000, -100, -10, 0, 10, 100, 1000])
    ax.set(xlabel="Applied bias (mV)", ylabel="Signed mean current (pA)")
    ax.legend(loc="upper left", fontsize=8)
    ax.text(.97, .04, "Five profiles overlap within each salt\nSigned-log current axis", transform=ax.transAxes, ha="right", fontsize=8)

    ax = axes[1, 0]
    gates = {(x["salt_mM"],x["voltage_mV"],x["pair"]): x["passes_provisional_numerical_gate"] for x in check}
    for salt, color in COLORS.items():
        for pair, (marker, line, label) in STYLES.items():
            chosen = sorted((x for x in pairs if x["salt_mM"] == salt and x["pair"] == pair), key=lambda x:x["voltage_mV"])
            ax.plot([x["voltage_mV"] for x in chosen], [x["current_difference_fA"] for x in chosen], color=color,
                    linestyle=line, marker=marker, ms=4, lw=1.3)
            for case in (x for x in chosen if gates.get((salt,x["voltage_mV"],pair)) is False):
                ax.scatter(case["voltage_mV"], case["current_difference_fA"], marker=marker, s=28,
                           facecolor="white", edgecolor=color, linewidth=1.25, zorder=4)
    ax.set_yscale("symlog", linthresh=.06)
    ax.set_yticks([-.1, 0, .1, 1, 10, 100])
    ax.axhline(0, color="#687681", lw=.65)
    ax.set(xlabel="Applied bias (mV)", ylabel="Signed profile-pair current difference (fA)")
    ax.legend(handles=[Line2D([0], [0], color="#303943", marker=m, linestyle=l, label=label) for m,l,label in STYLES.values()]
              + [Line2D([0], [0], color="white", marker="s", markeredgecolor="#303943", label="Resolution flag")],
              loc="lower right", fontsize=8)

    ax = axes[1, 1]
    for value in (x for x in check if x["voltage_mV"] == 50):
        salt, pair = value["salt_mM"], value["pair"]
        marker, _, _ = STYLES[pair]
        passed = value["passes_provisional_numerical_gate"]
        ax.scatter(salt, value["contrast_over_floor"], marker=marker, s=56,
                   facecolor=COLORS[salt] if passed else "white", edgecolor=COLORS[salt], linewidth=1.15)
    ax.axhline(NOMINAL_GATE, color="#657582", ls=":", lw=1.1)
    ax.text(11, NOMINAL_GATE * 1.12, "Provisional 10× criterion", fontsize=8, color="#4B5B66")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(list(COLORS), [f"{salt:g}" for salt in COLORS])
    ax.set(xlim=(7, 1600), xlabel="Salt at +50 mV (mM)", ylabel="|ΔI₄₁| / largest observed change")
    ax.legend(handles=[Line2D([0], [0], color="#303943", marker=m, linestyle="", label=label) for m,_,label in STYLES.values()],
              loc="upper right", fontsize=8)

    ax = axes[1, 2]
    upper_check = {(x["salt_mM"], x["pair"]): x for x in check if x["voltage_mV"] == 50}
    for value in (x for x in pairs if x["voltage_mV"] > 0):
        salt, pair = value["salt_mM"], value["pair"]
        marker, _, _ = STYLES[pair]
        failed = value["voltage_mV"] == 50 and not upper_check[(salt,pair)]["passes_provisional_numerical_gate"]
        ax.scatter(100 * value["relative_volume_charge_difference"], value["absolute_current_difference_fA"],
                   marker=marker, s=20 + value["voltage_mV"], color="none" if failed else COLORS[salt],
                   edgecolor="#353E47" if failed else COLORS[salt], linewidth=1.3 if failed else .4, alpha=.88)
    ax.set_yscale("log")
    ax.set(xlabel="Near-wall mobile field difference (volume-weighted L², %)", ylabel="Absolute terminal contrast (fA)")
    ax.text(.02, .035, "Positive biases only. Size increases with bias.\nOpen squares indicate a numerical-gate flag", transform=ax.transAxes, fontsize=8)
    fig.savefig(out, dpi=260, facecolor="white")
    if panel_dir is not None:
        panel_dir.mkdir(parents=True, exist_ok=True)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for i, ax in enumerate(axes.flat):
            boxes = [ax.get_tightbbox(renderer)]
            if i == 1:
                boxes.append(bar.ax.get_tightbbox(renderer))
            bbox = Bbox.union(boxes).expanded(1.025, 1.035).transformed(fig.dpi_scale_trans.inverted())
            fig.savefig(panel_dir / f"1{chr(65+i)}.png", dpi=175, bbox_inches=bbox, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/step01"))
    parser.add_argument("--api-panels-dir", type=Path, help="Optional directory for individual review renders")
    opts = parser.parse_args()
    root = opts.results
    source = root / "forward_preflight.json"
    csv_path = root / "forward_preflight.csv"
    report = json.loads(source.read_text(encoding="utf-8"))
    data = load_cases(csv_path)
    pairs = select_main(report["profile_pairs"])
    reference_map = report["representative_charge_map"]
    curve = next(r for r in report["curves"] if r["salt_mM"] == reference_map["salt_mM"])
    screen = numerical_screen(report)
    audit = validate(report, data, pairs, curve, reference_map, screen)
    fig_path = root / audit["figure"]
    render(fig_path, select_main(data), pairs, report["design"], curve, reference_map, screen, opts.api_panels_dir)
    audit["sha256"] = {path.name: sha256(path) for path in (source, csv_path, fig_path)}
    (root / "pilot_panel_evidence.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Six panels verified against {len(data)} cases. Figure: {fig_path}")


if __name__ == "__main__":
    main()
