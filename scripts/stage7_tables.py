"""Build the manuscript result and supplementary tables from frozen outputs."""

import csv
from hashlib import sha256
import json
from math import hypot, isclose
from pathlib import Path
from statistics import NormalDist


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step07"
PAID = "candidate_0033"
TERMINAL = "candidate_0484"
PAID_BASE = "baseline_100mM_full_signed_rectification_control"
THREE = "baseline_three_salt_full_signed"
RANK_ZERO = "baseline_100mM_pm50_pair"
ARM_NAMES = {
    PAID: "Selected + reference", TERMINAL: "Selected terminal",
    PAID_BASE: "100 mM full + reference", THREE: "Three-salt full sweep",
    RANK_ZERO: "100 mM pair, rank 0",
}


def only(rows, **criteria):
    matches = [row for row in rows if all(row[key] == value for key, value in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {criteria}, found {len(matches)}.")
    return matches[0]


def percent(value):
    return f"{100 * value:.2f}%"


def event_rate(count, total):
    return f"{count:,}/{total:,} ({percent(count / total)})"


def fields(record, *keys):
    return {key: record[key] for key in keys}


def amount(value, digits=2):
    return "None" if value is None else f"{value:.{digits}f}"


def section(title, columns, rows, scope, sources):
    if any(len(row) != len(columns) for row in rows):
        raise ValueError(f"Invalid table width in {title}")
    return {"title": title, "columns": columns, "rows": rows, "scope": scope, "sources": sources}


def table(identifier, title, refs, sections):
    if len(sections) != 6:
        raise ValueError("Each manuscript table contains sections A–F.")
    for letter, panel in zip("ABCDEF", sections):
        panel["letter"] = letter
    return {"id": identifier, "title": title, "references": refs, "sections": sections}


def verified_rank_cells(summary, cells, projection):
    records = []
    for entry in summary["rows"]:
        if entry["noise_fA"] != 5 or entry["rho"] != 0 or entry["truth"] != "matched_nominal":
            continue
        arm = entry["arm"]
        scores = [row for row in cells if row["arm"] == arm and row["truth"] == "matched_nominal"
                  and float(row["noise_fA"]) == 5 and float(row["rho"]) == 0]
        null = sorted((r for r in scores if float(r["fraction"]) == 0), key=lambda r: float(r["offset_mV"]))
        levels = sorted({abs(float(row["amplitude_uC_m2"])) for row in scores if float(row["fraction"])})
        alt = []
        for level in levels:
            rows = [row for row in scores if abs(float(row["amplitude_uC_m2"])) == level]
            signed = sorted(rows, key=lambda x: (float(x["amplitude_uC_m2"]), float(x["offset_mV"])))
            assert len(signed) == 6
            alt.append({"absolute_amplitude": level, "cells": [[float(r["amplitude_uC_m2"]), float(r["offset_mV"]),
                        int(r["n"]), int(r["rejected"]), float(r["lower95"])] for r in signed]})
        upper = max(float(r["upper95"]) for r in null)
        qualifiers = [level["absolute_amplitude"] for i, level in enumerate(alt)
                      if upper <= .05 and all(cell[-1] >= .8 for item in alt[i:] for cell in item["cells"])]
        passing = qualifiers[0] if qualifiers else None
        assert len(null) == 3 and upper == entry["max_null_upper95"] and passing == entry["min_passing_amplitude_uC_m2"]
        records.append({
            "projection": projection, "arm": arm, "cutoff": entry["cutoff"], "residual_dimension": entry["residual_dimension"],
            "null_offset_n_rejected_upper95": [[float(r["offset_mV"]), int(r["n"]), int(r["rejected"]), float(r["upper95"])]
                                                for r in null],
            "worst_cell_signed_A_offset_n_rejected_lower95_by_tested_magnitude": [
                min(level["cells"], key=lambda cell: cell[-1]) for level in alt
            ],
            "recomputed_passing_amplitude": passing,
        })
    return records


def make_tables(read, read_cells):
    mesh = read("step02/contrast_refinement.json")
    wall = read("step02/wall_units.json")
    forward = read("step02/terminal_forward.json")
    truth = read("step05/forward_truth.json")
    salt = read("step04/mechanisms.json")
    b3 = read("step03/benchmark_summary.json")
    rank3 = read("step03/rank_sensitivity_summary.json")
    d4 = read("step04/design_summary.json")
    schedule = read("step04/candidate_schedules.json")
    rank4 = read("step04/selected_schedules.json")
    transfer = read("step04/control_transfer_summary.json")
    inf = read("step05/inference_summary.json")
    union = read("step05/transfer_union_summary.json")
    ext = read("step06/validation_summary.json")
    axial = read("step06/reduced_transport.json")
    odd = read("step06/odd_numerical_check.json")
    paired = read("step06/paired_transport_summary.json")
    lab = read("step06/laboratory_holdout.json")
    fine_checks, axial_checks = truth["checks"], axial["checks"]
    d4_matched = lambda arm, noise: only(d4["rows"], arm=arm, noise_fA=noise, rho=0, truth="matched_family_nominal")
    off5 = lambda arm, method: only(inf["validation_rows"], arm=arm, noise_fA=5, rho=0,
                                             truth="fine_grid_off_geometry", method=method)
    decision6 = lambda arm: only(ext["validation_rows"], arm=arm, noise_fA=5, rho=0,
                                             truth="reduced_axial_off_geometry", method="calibrated")
    alias = [r for r in inf["alias_rows"] if r["arm"] == PAID and r["noise_fA"] == 5 and r["rho"] == 0
             and r["truth"] == "fine_grid_off_geometry"]
    signed5 = [r for r in ext["signed_oracle_rows"] if r["noise_fA"] == 5 and r["rho"] == 0]
    normal = NormalDist()
    z_size = normal.inv_cdf(.05)
    target_distance = normal.inv_cdf(.8) - z_size
    for row in signed5:
        distance = row["raw_difference_norm_fA"] / row["noise_fA"]
        assert isclose(distance, row["raw_distance"], abs_tol=1e-13)
        assert isclose(normal.cdf(z_size + distance), row["raw_power"], abs_tol=1e-13)
        assert isclose(5 * distance / target_distance, row["terminal_sd_ceiling_fA"], abs_tol=1e-13)
    best_pairs = {model: max((r for r in signed5 if r["model"] == model), key=lambda r: r["raw_power"])
                  for model in ("fine_cpc", "reduced")}
    chosen = [PAID, TERMINAL, PAID_BASE, THREE]
    assert rank4["winners"] == {"terminal_only": TERMINAL, "paid_rectification_control": PAID}
    assert all(schedule["arms"][name]["timing"]["charged_seconds"] == 153.5 for name in chosen)
    assert len(alias) == 6 and all(row["n"] == 4096 for row in alias)
    assert all(row["contains_zero"] == 0 for row in alias if row["method"] in {"calibrated", "chi_square"})

    t1 = table("T1", "Table 1. Main outcomes under the declared simulation conditions",
               ["P15", "D04", "I03", "D01", "I10"], [
        section("Physical contrast at +50 mV", ["Salt (mM)", "Fine CPC mirror (fA)", "Axial mirror (fA)", "Difference relative to fine CPC"],
                [[s, f"{f:.3f}", f"{a:.3f}", percent((a - f) / f)]
                 for s, f, a in zip((10, 100, 1000), fine_checks["nominal_stage5_61x181_mirror_fA_by_salt"],
                                  axial_checks["largest_mirror_contrast_at_50mV_fA_by_mesh_geometry_salt"][-1][0])],
                "Nominal radius, opposite axial wall fractions ±0.60, matched mean charge.",
                ["step05/forward_truth.json", "step06/reduced_transport.json"]),
        section("Schedule allocation at 153.50 s", ["Schedule", "Terminal readings", "Salts", "Reference readings", "Minimum design distance"],
                [[ARM_NAMES[name], hit["terminal_count"], hit["salt_count"],
                  len(schedule["arms"][name]["calibration_observations"]), f"{hit['min_distance']:.4f}"]
                 for name in chosen for hit in [only(rank4["ranking"], arm=name)]],
                "Dimensionless whitened separation under the fitted competing rectification family at independent 5 fA.",
                ["step04/candidate_schedules.json", "step04/selected_schedules.json"]),
        section("Smallest tested passing coefficient", ["Schedule", "1 fA (µC/m²)", "5 fA (µC/m²)", "20 fA (µC/m²)"],
                [[ARM_NAMES[name], *[amount(d4_matched(name, sd)["min_passing_amplitude_uC_m2"]) for sd in (1, 5, 20)]]
                 for name in chosen], "Matched generator, independent terminal noise, 5% size gate and 80% power gate. None means no tested level passed.",
                ["step04/design_summary.json"]),
        section("Coverage and resolution at 5 fA", ["Schedule", "Fine CPC minimum", "Axial minimum", "Axial mean set size"],
                [[ARM_NAMES[name], percent(off5(name, "calibrated")["min_coverage_lower95"]),
                  percent(decision6(name)["min_coverage_lower95"]), amount(decision6(name)["mean_cardinality"])]
                 for name in [*chosen, RANK_ZERO]],
                "Off-grid geometry, ideal reference transfer where applicable. Coverage entries are minimum cellwise one-sided 95% lower bounds.",
                ["step05/inference_summary.json", "step06/validation_summary.json"]),
        section("Paired alias under selected paid schedule", ["Signed coefficient (µC/m²)", "Zero exclusion, calibrated and chi-square",
                                                              "Guarded zero and endpoint retained", "Guarded unresolved"],
                [[amount(f["amplitude_uC_m2"]), event_rate(f["n"] - f["contains_zero"], f["n"]),
                  event_rate(g["contains_both"], g["n"]), event_rate(g["unresolved"], g["n"])]
                 for f in alias if f["method"] == "calibrated"
                 for g in [only(alias, method="alias_admitting", fraction=f["fraction"])]],
                "Each sign has 4,096 shared draws with 5 fA terminal SD at the off-grid geometry and zero electrode offset. The calibrated and chi-square rules give identical zero-exclusion counts. Excluding zero is a false positive under this specific zero-contrast alias. Endpoint attribution additionally requires retaining the paired wall label. An unresolved set retains zero with a nonzero value, retains both nonzero signs, or receives an absolute-fit flag.",
                ["step05/inference_summary.json"]),
        section("Known-pair full-current limits", ["Solver", "Best schedule", "Signed coefficient (µC/m²)", "Whitened distance at 5 fA",
                                                    "Known-pair power, 5% size, 5 fA SD", "Max SD for 80% power (fA)"],
                [[name, "±50 mV pair" if row["arm"] == RANK_ZERO else ARM_NAMES[row["arm"]],
                  amount(row["amplitude_uC_m2"]), f"{row['raw_distance']:.7g}",
                  percent(row["raw_power"]), f"{row['terminal_sd_ceiling_fA']:.5f}"]
                 for model, name in (("fine_cpc", "Fine axisymmetric CPC"), ("reduced", "Independent axial PNP"))
                 for row in [best_pairs[model]]],
                "Most favorable simple Gaussian pairs per solver at 5% size and zero electrode offset across five schedules, two geometries and both endpoint signs. The maximizing geometries are both nominal. Each comparator keeps the uniform mean wall charge and copies the wall's even-current shift at zero axial contrast. The maximizing signs describe two different simple pairs. This paired-counterpart limit applies to a different null family from the matched generator in C.",
                ["step06/validation_summary.json"]),
    ])
    t1["generated_verification"] = {
        "A_source_pair_currents_fA_by_salt": {
            "salt_mM": [10, 100, 1000],
            "fine_CPC": fine_checks["nominal_stage5_61x181_mirror_fA_by_salt"],
            "axial": axial_checks["largest_mirror_contrast_at_50mV_fA_by_mesh_geometry_salt"][-1][0],
        },
        "B_source_ranking_rows": [row for row in rank4["ranking"] if row["arm"] in chosen],
        "C_source_grid_summary": [d4_matched(name, sd) for name in chosen for sd in (1, 5, 20)],
        "D_source_coverage_at_off_grid_5_fA": [
            {"arm": name, "fine_CPC": off5(name, "calibrated")["min_coverage_lower95"],
             "axial": fields(decision6(name), "min_coverage_lower95", "mean_cardinality")}
            for name in [*chosen, RANK_ZERO]
        ],
        "E_source_paired_alias_counts": alias,
        "F_source_full_grid_model_arm_geometry_coefficient_uC_m2_raw_signal_norm_fA": [
            [r["model"], r["arm"], r["geometry_index"], r["amplitude_uC_m2"], r["raw_difference_norm_fA"]] for r in signed5
        ],
        "F_source_maximizers": best_pairs,
    }

    s1 = table("TS1", "Table S1. Physical and numerical verification",
               ["U01", "U04", "U08", "I12", "X01"], [
        section("Wall charge units and Gauss recovery", ["Radius (nm)", "Prescribed charge (µC/m²)", "Wall q (dimensionless)", "Relative Gauss error"],
                [[x["radius_nm"], f"{x['sigma_prescribed_C_m2'] * 1e6:.4f}", f"{x['wall_q_dimensionless']:.5f}",
                  f"{x['gauss_relative_error']:.3g}"] for x in wall["checks"]],
                "The dimensionless wall input is q = σR/(εVₜ). Liquid-outward normal, prescribed wall flux, and zero solid-side displacement in the model.", ["step02/wall_units.json"]),
        section("Endpoint mesh triage", ["Salt and bias", "Wall pair", "Grid", "Endpoint (fA)", "Max. change (fA)",
                                         "Ratio", "Sign retained", "10× gate"],
                [[f"{x['salt_mM']:g} mM, +{x['bias_mV']:g} mV", x["mode"], " × ".join(map(str, x["endpoint_grid"])),
                  f"{x['endpoint_contrast_fA']:.6g}", f"{x['max_recent_change_fA']:.6g}",
                  f"{x['contrast_over_observed_recent_change']:.3g}", "Yes" if x["all_contrast_signs_retained"] else "No",
                  "Pass" if x["passes_practical_10x_gate"] else "Numerically unresolved"]
                 for x in mesh["resolution_summary"]],
                "The wall fractions are ±0.60. The ratio divides the absolute endpoint contrast by its own largest checked recent refinement or tolerance change. The gate requires a ratio of at least 10 plus retained sign. The signed fixed-even value at 1,000 mM remains below the resolution criterion. The 1,000 mM +50 mV odd endpoint used the recorded 2.5×10⁻¹¹ fallback.",
                ["step02/contrast_refinement.json"]),
        section("Terminal circuit interpolation checks", ["Salt (mM)", "Command (mV)", "Direct pair (fA)", "Abs. interpolation error (fA)", "PNP evaluations"],
                [[x["salt_mM"], x["commanded_mV"], f"{x['direct_pair_contrast_fA']:.7g}",
                  f"{x['absolute_pair_error_fA']:.4g}", x["direct_solves"]] for x in forward["direct_terminal_holdouts"]],
                "Absolute error is the magnitude of the interpolated minus direct terminal pair contrast at the same salt and command. Both use the same Hall access geometry and conductivity. Evaluations count the PNP solves for both terminal roots in a row.", ["step02/terminal_forward.json"]),
        section("Fresh truth and reduced model counts", ["Output", "Cases", "PNP evaluations", "Summarized mesh"],
                [["Fresh CPC knots", fine_checks["curve_knot_pnp_solve_count"], fine_checks["curve_knot_pnp_solve_count"], "61 × 181"],
                 ["Fresh CPC direct terminal checks", fine_checks["independent_direct_terminal_target_count"],
                  fine_checks["independent_direct_terminal_pnp_solve_count"], "61 × 181"],
                 ["Independent axial targets", axial_checks["terminal_targets_across_meshes"],
                  axial_checks["pore_solves_across_terminal_targets"], "61, 121, 241 axial cells"],
                 ["Added CPC uniform direct roots", odd["new_direct_uniform_targets"], odd["new_pnp_solve_count"], "61 × 181"]],
                "Fresh CPC pore-voltage knots are distinct from terminal-root checks, and reflected values are excluded.",
                ["step05/forward_truth.json", "step06/reduced_transport.json", "step06/odd_numerical_check.json"]),
        section("Targeted error checks", ["Quantity", "Maximum", "Units"],
                [["Fine CPC direct current difference", f"{fine_checks['maximum_held_out_current_error_fA']:.6g}", "fA"],
                 ["Fine CPC direct mirror difference", f"{fine_checks['maximum_held_out_mirror_contrast_error_fA']:.6g}", "fA"],
                 ["Fresh uniform direct odd check", f"{odd['maximum_cpc_direct_vs_interpolated_odd_error_fA']:.6g}", "fA"],
                 ["Reduced axial odd refinement", f"{odd['maximum_axial_121_to_241_cell_odd_change_fA']:.6g}", "fA"],
                 ["Reduced signed species reflection", f"{axial_checks['maximum_direct_signed_species_reflection_error_fA']:.6g}", "fA"],
                 ["Reduced terminal voltage balance", f"{axial_checks['maximum_terminal_voltage_balance_residual_V']:.6g}", "V"]],
                "The quantities test different numerical operations and apply to the checked points.",
                ["step05/forward_truth.json", "step06/reduced_transport.json", "step06/odd_numerical_check.json"]),
        section("Salt dependence of model signatures", ["Salt (mM)", "Wall normalized response", "Modeled rectifier"],
                [[level, f"{wall_value:.5f}", f"{rect:.5f}"]
                 for level, wall_value, rect in zip((10, 100, 1000), salt["wall_nominal_salt_weight"],
                                                   salt["salt_weight_by_mechanism"]["stage3_rectification"])],
                "Absolute 50 mV command and a nominal 5 nm pore. Both signals are divided by their own signed 100 mM response, so the ratios indicate change relative to that response.",
                ["step04/mechanisms.json"]),
    ])
    s1["generated_verification"] = {
        "A_wall_unit_source_rows": wall["checks"],
        "B_refinement_source_rows": mesh["resolution_summary"],
        "C_terminal_interpolation_source_rows": forward["direct_terminal_holdouts"],
    }

    def thresholds3(document):
        return [r for r in document["rows"] if r["noise_fA"] == 5 and r["rho"] == 0 and r["truth"] == "matched_nominal"]

    reduced_gates = [(r["method"], r["all_cells_coverage_gate"]) for r in ext["validation_rows"]]
    fresh_gates = [(r["method"], r["all_cells_coverage_gate"]) for r in inf["validation_rows"] if r["truth"].startswith("fine_grid")]
    t2 = table("TS2", "Table S2. Conditional decisions and reference-transfer stress",
               ["B01", "B02", "D07", "I03", "I10"], [
        section("Step 3 rank perturbation at 43.50 s", ["Schedule", "Primary residual dimension", "Secondary residual dimension",
                                                       "Smallest passing tested |A| primary (µC/m²)",
                                                       "Smallest passing tested |A| secondary (µC/m²)"],
                [[p["arm"].replace("_", " "), p["residual_dimension"], q["residual_dimension"],
                  amount(p["min_passing_amplitude_uC_m2"]), amount(q["min_passing_amplitude_uC_m2"])]
                 for p in thresholds3(b3) for q in [only(thresholds3(rank3), arm=p["arm"])]],
                "Independent 5 fA. The primary and secondary relative rank cutoffs are 10⁻⁸ and 10⁻¹¹, respectively. The test rejects only when its score is strictly above the calibrated threshold. The null upper bound must be ≤5% and the power lower bound ≥80% at both signs, every offset and all larger tested levels. That is a two-sided nonzero rejection criterion. None means no tested level passed.",
                ["step03/benchmark_summary.json", "step03/rank_sensitivity_summary.json"]),
        section("Simulation threshold bookkeeping", ["Analysis", "Null or score cells", "Order statistic", "Evaluation scope"],
                [["Step 3", b3["calibration_cells"][0]["cell_count"], b3["calibration_cells"][0]["cell_order"], "Per tested arm and noise scenario"],
                 ["Step 4", len(d4["cutoff"][0]["cell_order_statistics"]), d4["cutoff"][0]["cell_order"], "Per selected arm and noise scenario"],
                 ["Step 5", inf["calibration_total_cells"], inf["calibration_order"], "Joint finite tolerance budget"],
                 ["Transfer-set union", union["calibration_total_cells"], union["calibration_order"], "Joint finite tolerance across transfer branches"]],
                "Each calibration cell uses 4,096 draws. Steps 3–4 use finite per-condition null families. Step 5 and the transfer-set union allocate tolerance jointly across the stated arm, level and nuisance families.",
                ["step03/benchmark_summary.json", "step04/design_summary.json",
                 "step05/inference_summary.json", "step05/transfer_union_summary.json"]),
        section("Step 4 control gain errors", ["Gain", "Maximum null point rate", "Maximum null upper bound", "Pass tested amplitude at zero leakage (µC/m²)"],
                [[x["gain"], percent(x["max_null_rate"]), percent(x["max_null_upper95"]),
                  amount(x["min_passing_amplitude_uC_m2"])]
                 for x in transfer["rows"] if x["arm"] == PAID and x["leakage"] == 0],
                "Selected paid schedule at independent 5 fA terminal and 2 fA reference SD. Gain is a dimensionless multiplier of the competing rectification signal in the reference mean. Original fit and cutoff are frozen. None means no tested level passed.",
                ["step04/control_transfer_summary.json"]),
        section("Step 4 wall leakage errors", ["Leakage", "Worst lower power bound at largest level", "Passing amplitude (µC/m²)"],
                [[x["leakage"], percent(x["largest_amplitude_min_power_lower95"]), amount(x["min_passing_amplitude_uC_m2"])]
                 for x in transfer["rows"] if x["arm"] == PAID and x["gain"] == 1],
                "Unit gain at the same assumed clocks and noise. Leakage is the fraction of the local parity-even wall signal added to the reference mean. None means no tested level passed.",
                ["step04/control_transfer_summary.json"]),
        section("Step 5 union versus fixed reference", ["Fresh truth at 5 fA", "Fixed min. coverage", "Union min. coverage", "Fixed mean labels", "Union mean labels"],
                [[x["truth"].replace("_", " "), percent(x["min_coverage_rate"]), percent(y["min_coverage_rate"]),
                  amount(x["mean_cardinality"]), amount(y["mean_cardinality"])]
                 for x in union["validation_rows"] if x["arm"] == PAID and x["method"] == "ideal_fixed"
                 for y in [only(union["validation_rows"], arm=PAID, truth=x["truth"], method="transfer_union")]],
                "Four declared gain and leakage combinations, with shared raw draws. Both methods omit the primary absolute-fit fallback.",
                ["step05/transfer_union_summary.json"]),
        section("Fresh and cross-model coverage gates", ["Set rule", "Fresh CPC passing groups", "Axial passing groups", "Groups per model"],
                [[name, sum(ok for method, ok in fresh_gates if method == name),
                  sum(ok for method, ok in reduced_gates if method == name), 40]
                 for name in ("calibrated", "chi_square", "alias_admitting")],
                "Each group must have an exact one-sided 95% lower bound of at least 95% for true-label coverage in every analyzed cell. Truth and assay settings are those of Steps 5 and 6.",
                ["step05/inference_summary.json", "step06/validation_summary.json"]),
    ])
    t2["generated_verification"] = {
        "A_scope": "Exact CSV null cells and the limiting alternative cell for each magnitude at independent 5 fA and 43.50 s. The recomputation checks all cells at full precision and requires all larger tested amplitudes to pass.",
        "A_rank_checks": verified_rank_cells(b3, read_cells("step03/benchmark_cells.csv"), "primary") +
        verified_rank_cells(rank3, read_cells("step03/rank_sensitivity_cells.csv"), "secondary"),
        "B_source_calibration_counts_and_orders": {
            "Step 3 example": fields(b3["calibration_cells"][0], "cell_count", "cell_order"),
            "Step 4 example": {"cell_count": len(d4["cutoff"][0]["cell_order_statistics"]),
                               "cell_order": d4["cutoff"][0]["cell_order"]},
            "Step 5": fields(inf, "calibration_total_cells", "calibration_order"),
            "Transfer union": fields(union, "calibration_total_cells", "calibration_order"),
        },
        "C_D_source_transfer_summaries": [
            fields(r, "gain", "leakage", "max_null_rate", "max_null_upper95",
                   "largest_amplitude_min_power_lower95", "min_passing_amplitude_uC_m2")
            for r in transfer["rows"] if r["arm"] == PAID and (r["gain"] == 1 or r["leakage"] == 0)
        ],
        "E_source_union_summaries": [fields(r, "truth", "method", "min_coverage_rate", "mean_cardinality")
                                      for r in union["validation_rows"] if r["arm"] == PAID],
        "F_source_minimum_coverage_lower_bounds_by_model_and_method": {
            model: {method: [r["min_coverage_lower95"] for r in rows if r["method"] == method]
                    for method in ("calibrated", "chi_square", "alias_admitting")}
            for model, rows in (("fresh CPC", [r for r in inf["validation_rows"] if r["truth"].startswith("fine_grid")]),
                                ("axial", ext["validation_rows"]))
        },
    }

    species5 = [r for r in ext["species_rows"] if r["reference_noise_fA"] == 5]
    for row in species5:
        gap = abs(row["wall_cation_change_fA"] - row["eta"] * row["counterfeit_total_even_fA"])
        power = normal.cdf(normal.inv_cdf(.05) + hypot(row["raw_distance"], gap / 5))
        assert isclose(gap, row["species_gap_fA"], abs_tol=1e-13) and isclose(power, row["oracle_power"], abs_tol=1e-13)
    partitions = ("eta_0.0", "eta_0.5", "eta_1.0", "least_separation")
    partition_labels = {"eta_0.0": r"$\eta=0$", "eta_0.5": r"$\eta=0.5$", "eta_1.0": r"$\eta=1$",
                        "least_separation": "Least-separating split"}
    worst_pairs = {}
    for partition in partitions:
        rows = [r for r in species5 if r["partition"] == partition]
        assert {(r["geometry_index"], r["fraction"]) for r in rows} == {(0, -.6), (0, .6), (1, -.6), (1, .6)}
        worst_pairs[partition] = min(rows, key=lambda r: r["oracle_power"])

    t3 = table("TS3", "Table S3. Identifiability, computation and external qualification",
               ["D01", "D02", "I12", "X11", "X12", "X13"], [
        section("Species proxy contrast at the selected slot", ["Partition", "Geometry", "Signed coefficient (µC/m²)", "Gap magnitude (fA)",
                                                                "Distance from signed readings (dimensionless)", "Min. combined oracle power"],
                [[partition_labels[group], "Nominal" if worst["geometry_index"] == 0 else "Off-grid", amount(worst["amplitude_uC_m2"]),
                  f"{worst['species_gap_fA']:.6g}", f"{worst['raw_distance']:.7g}", percent(worst["oracle_power"])]
                 for group, worst in worst_pairs.items()],
                r"Known Gaussian power at 5% size is $\Phi(\Phi^{-1}(0.05)+\sqrt{d_G^2+(g_c/s_c)^2})$, where $g_c$ is the cation gap and $s_c=5$ fA is the proxy SD. The distance $d_G$ uses all signed terminal readings at 5 fA SD and zero electrode offset. The pair shares a geometry, and the zero-contrast member copies the wall member's even-current shift with fraction $\eta$ assigned to cations. Each row minimizes power over both geometries and endpoint signs. The proxy replaces the six-second reference at 100 mM and +50 mV.",
                ["step06/validation_summary.json"]),
        section("Matched noise transport replay", ["Quantity", "Value"], [
            ["Paired cells", f"{paired['cell_count']:,}"],
            ["Shared draws", f"{paired['draw_pairs']:,}"],
            ["Modeled evaluations", f"{2 * paired['draw_pairs']:,}"],
            ["Maximum change in observed coverage", f"{100 * paired['maximum_coverage_rate_difference']:.3f} percentage points"],
            ["Maximum nonmatching coverage decisions per cell", paired["maximum_paired_nonmatching_coverage_count"]],
            ["Maximum whitened mean difference", f"{paired['maximum_whitened_mean_difference']:.5f}"],
        ], "Both solvers use the same 2,048 Gaussian innovations and fixed cutoffs within each paired cell under ideal reference transfer.", ["step06/paired_transport_summary.json"]),
        section("Inference calculation time per batch", ["Schedule", "Setup (ms)", "Profile losses (ms)", "Sets and flags (ms)", "Batch"],
                [[ARM_NAMES[r["arm"]], amount(r["setup_ms_median"], 3), amount(r["profile_ms_median"], 3),
                  amount(r["sets_ms_median"], 3), r["n_draws"]] for r in ext["runtime_rows"]],
                "Median of seven warm local timings. Arrays are loaded before timing.", ["step06/validation_summary.json"]),
        section("Numerical workflow size", ["Run", "Calibration draws", "Evaluation count or shared draws", "Counting note"],
                [["Step 3 primary", b3["fit_evaluations"]["cutoff_draws"],
                  b3["fit_evaluations"]["held_out_null_draws"] + b3["fit_evaluations"]["held_out_alternative_draws"], "Independent role streams"],
                 ["Step 4 held-out tests", d4["score_counts"]["cutoff"],
                  d4["score_counts"]["null"] + d4["score_counts"]["alternative"], "Null and alternative evaluations"],
                 ["Step 4 equal-law pairs", "Frozen", d4["score_counts"]["alias_common_draws"], "Shared draws for both generators"],
                 ["Step 5 held-out sets", inf["score_counts"]["calibration"],
                  inf["score_counts"]["holdout_sets_scored"], "Set scores, transfer errors reuse off-grid innovations"],
                 ["Step 5 equal-law pairs", "Frozen", inf["score_counts"]["alias_shared_draws"], "Shared draws for both generators"],
                 ["Step 6", "Frozen", ext["validation_draws_scored"], "Independent reduced-model stream"],
                 ["Step 6 paired replay", "Frozen", 2 * paired["draw_pairs"], f"Two modeled means per shared draw, {paired['draw_pairs']:,} draws"]],
                "Counts distinguish decision evaluations and common-draw comparisons.", ["step03/benchmark_summary.json",
                 "step04/design_summary.json", "step05/inference_summary.json", "step06/validation_summary.json",
                 "step06/paired_transport_summary.json"]),
        section("Public source eligibility", ["Public candidate", "Qualified", "Reference information"],
                [[x["title"], "Yes" if x["qualified"] else "No",
                  x["independent_reference_transfer"].get("status", "See qualification record")
                  if isinstance(x["independent_reference_transfer"], dict) else x["independent_reference_transfer"]]
                 for x in lab["candidates"]],
                "The full criterion also requires geometry, timed signed plateau repeats and a known wall-charge pattern. The source log records each condition.",
                ["step06/laboratory_holdout.json"]),
        section("Interpretation boundaries", ["Analysis", "Evidence", "Required condition"],
                [["Matched coverage", "Finite bank and fresh simulated means", "Known covariance and stated reference transfer"],
                 ["Transfer union", "Four fixed gain/leakage hypotheses", "Applicability of a declared transfer branch"],
                 ["Even-current alias", "Identical full retained joint laws for the specified paired observations", "Admit the matched counterfeit"],
                 ["Signed oracle", "Known mean difference and covariance", "5% size at that paired null"],
                 ["Public-source eligibility", f"{lab['qualified_count']} eligible public candidates",
                  "Wall truth and reference calibration on the same device"]],
                "Each row states the conditioning needed for its result.", ["step05/transfer_union_summary.json",
                 "step06/validation_summary.json", "step06/laboratory_holdout.json"]),
    ])
    t3["generated_verification"] = {
        "A_species_pair_columns": ["partition", "geometry_index", "amplitude_uC_m2", "eta", "wall_cation_change_fA",
                                   "counterfeit_total_even_fA", "species_gap_fA", "raw_distance", "oracle_power"],
        "A_all_species_proxy_pairs_at_5_fA": [
            [r["partition"], r["geometry_index"], r["amplitude_uC_m2"], r["eta"], r["wall_cation_change_fA"],
             r["counterfeit_total_even_fA"], r["species_gap_fA"], r["raw_distance"], r["oracle_power"]] for r in species5
        ],
        "B_source_paired_replay_summary": fields(paired, "scope", "cell_count", "draw_pairs", "maximum_coverage_rate_difference",
                                                "maximum_paired_nonmatching_coverage_count", "maximum_whitened_mean_difference"),
        "C_source_runtime_rows": ext["runtime_rows"],
        "D_source_counts": {"step3": b3["fit_evaluations"], "step4": d4["score_counts"], "step5": inf["score_counts"],
                            "step6_fresh": ext["validation_draws_scored"], "step6_replay_shared": paired["draw_pairs"]},
        "E_source_qualification": {"criteria": lab["criteria"], "qualified_count": lab["qualified_count"],
                                    "candidates": [fields(r, "title", "qualified", "independent_reference_transfer")
                                                   for r in lab["candidates"]]},
    }
    return [t1, s1, t2, t3]


def escape(cell):
    return str(cell).replace("|", "&#124;").replace("\n", " ")


def table_text(document):
    content = [f"# {document['title']}", ""]
    for panel in document["sections"]:
        content.extend([f"## {panel['letter']} · {panel['title']}", "", panel["scope"], ""])
        lines = [panel["columns"], ["---"] * len(panel["columns"]), *panel["rows"]]
        content.extend("| " + " | ".join(escape(value) for value in row) + " |" for row in lines)
        links = ", ".join(f"[{rel.split('/')[-1]}](../../{rel})" for rel in panel["sources"])
        content.extend(["", links, ""])
    return "\n".join(content)


def main():
    inputs = {}

    def read(name):
        path = ROOT / "results" / name
        data = path.read_bytes()
        inputs[path.relative_to(ROOT).as_posix()] = sha256(data).hexdigest()
        return json.loads(data)

    def read_cells(name):
        path = ROOT / "results" / name
        data = path.read_bytes()
        inputs[path.relative_to(ROOT).as_posix()] = sha256(data).hexdigest()
        return list(csv.DictReader(data.decode("utf-8").splitlines()))

    tables = make_tables(read, read_cells)
    for folder in ("tables", "evidence"):
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)
    filenames = ["table_01.md", "table_S01.md", "table_S02.md", "table_S03.md"]
    for document, destination in zip(tables, filenames):
        document["markdown"] = f"tables/{destination}"
        (OUTPUT / document["markdown"]).write_text(table_text(document), encoding="utf-8")
    (OUTPUT / "evidence/tables.json").write_text(json.dumps({
        "input_sha256": inputs, "tables": tables,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Saved four tables, 24 labeled sections, with source evidence.")


if __name__ == "__main__":
    main()
