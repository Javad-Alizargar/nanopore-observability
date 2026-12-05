"""Check small odd-current differences against direct CPC roots and axial meshes."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import itertools
import json
from pathlib import Path

from stage5_forward_truth import (
    Case, ROOT, curves_from_knots, find_repository, run_case, terminal_at, verify_repository, worker_init,
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def odd_effect(current, fraction, bias):
    return ((current(fraction, bias) - current(fraction, -bias)) -
            (current(0.0, bias) - current(0.0, -bias))) / 2


def cpc_check(inputs, repo):
    rows = read_csv(inputs[0])
    knots = [{**r, **{name: float(r[name]) for name in (
        "radius_nm", "salt_mM", "fraction", "pore_bias_V", "ionic_current_A",
    )}} for r in rows if r["stage"] == "curve_knot"]
    curves = curves_from_knots(knots)
    cases = {}
    for row in rows:
        fraction, bias, offset = [float(row[key]) for key in (
            "fraction", "reference_command_mV", "electrode_offset_mV",
        )]
        if row["stage"] == "direct_terminal_holdout" and offset == 0 and abs(bias) == 50 and abs(fraction) == .6:
            key = (float(row["radius_nm"]), float(row["salt_mM"]))
            cases.setdefault(key, {})[fraction, bias] = row
    worker_init(repo)
    results, direct_log = [], []
    for (radius, salt), prior in sorted(cases.items()):
        first = next(iter(prior.values()))
        access = float(first["access_ohm"])
        wall = float(first["mean_wall_sigma_C_m2"])
        curves_by_mode = {mode: curves[(radius, salt, mode)] for mode in (-.6, 0., .6)}
        for command in (-50., 50.):
            position, derivative, _ = terminal_at(curves_by_mode[0.], command, access)
            case = Case(radius, salt, 0., command, position["pore_bias_V"], access, wall,
                        "odd_gap_uniform_direct_terminal", pore_slope_S=derivative)
            root, intermediates = run_case((repo, case))
            prior[0., command] = root
            direct_log.extend([*intermediates, root])
        for fraction in (-.6, .6):
            root_current = lambda a, v: float(prior[a, v]["ionic_current_A"]) * 1e15
            curve_current = lambda a, v: terminal_at(curves_by_mode[a], v, access)[0]["ionic_current_A"] * 1e15
            direct = odd_effect(root_current, fraction, 50.)
            interpolated = odd_effect(curve_current, fraction, 50.)
            results.append({"radius_nm": radius, "salt_mM": salt, "fraction": fraction,
                            "command_mV": 50., "direct_odd_change_fA": direct,
                            "interpolated_odd_change_fA": interpolated,
                            "absolute_error_fA": abs(direct - interpolated)})
    return results, direct_log


def axial_mesh_check(path):
    rows = read_csv(path)
    currents = {
        (int(r["axial_cell_count"]), r["truth_name"], float(r["salt_mM"]),
         float(r["fraction"]), float(r["terminal_command_mV"])): float(r["current_fA"])
        for r in rows if float(r["electrode_offset_mV"]) == 0
    }
    results = []
    names = sorted({row["truth_name"] for row in rows})
    for truth, salt, fraction, bias in itertools.product(names, (10., 100., 1000.), (-.6, .6), (10., 25., 50.)):
        by_mesh = [odd_effect(lambda a, v: currents[mesh, truth, salt, a, v], fraction, bias)
                   for mesh in (61, 121, 241)]
        results.append({"truth": truth, "salt_mM": salt, "fraction": fraction, "command_mV": bias,
                        "odd_change_fA_by_61_121_241_cells": by_mesh,
                        "absolute_finest_mesh_change_fA": abs(by_mesh[-1] - by_mesh[-2])})
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path)
    args = parser.parse_args()
    repo = args.repo or find_repository()
    output = ROOT / "results/step06"
    inputs = [ROOT / "results/step05/forward_truth.csv", output / "reduced_transport.csv"]
    revision = verify_repository(repo)
    fine, log = cpc_check(inputs, repo)
    axial = axial_mesh_check(inputs[1])
    review = {
        "scope": "Secondary numerical check of the small odd-current contrast. The CPC calculations reuse the Stage 5 independent charged terminal roots and add direct uniform-wall roots at ±50 mV. These checks do not alter the locked validation bank. The other rows are independent axial-model mesh comparisons.",
        "revision": revision, "new_direct_uniform_targets": 12, "new_pnp_solve_count": len(log),
        "input_sha256": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in inputs},
        "maximum_cpc_direct_vs_interpolated_odd_error_fA": max(r["absolute_error_fA"] for r in fine),
        "maximum_axial_121_to_241_cell_odd_change_fA": max(r["absolute_finest_mesh_change_fA"] for r in axial),
        "cpc_direct": fine, "axial_mesh": axial, "new_uniform_root_log": log,
    }
    (output / "odd_numerical_check.json").write_text(json.dumps(review, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(log)} new CPC solves, {review['maximum_cpc_direct_vs_interpolated_odd_error_fA']:.6g} fA maximum odd error.")


if __name__ == "__main__":
    main()
