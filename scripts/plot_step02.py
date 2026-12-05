"""Render a six-panel measurement-model verification figure and its checks."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from terminal_forward import SALTS_MM, load_numeric


COLORS = {10.0: "#176A9A", 100.0: "#C45B14", 1000.0: "#008166"}
FLOOR = 1e-9


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, text):
    if not condition:
        raise RuntimeError(text)


def verify(units, forward, sensitivity, series, refinement, cost):
    wall_checks = units["checks"]
    require(len(wall_checks) == 6 and all(row["sigma_recovered_gauss_C_m2"] * row["sigma_prescribed_C_m2"] > 0 for row in wall_checks),
            "The wall-unit panel needs signed independent cases.")
    require(max(row["gauss_relative_error"] for row in wall_checks) < 1e-8, "Dimensional Gauss verification failed.")
    alias = sensitivity["terminal_pair_summaries"]
    require(len(alias) == 3 and all(row["half_pair_signal_fA"] > 0 for row in alias), "Missing finite pairs.")
    for row in alias:
        require(np.isclose(row["relative_offset_to_half_pair_signal"],
                           abs(row["induced_even_signal_from_0p1mV_voltage_offset_fA"])/row["half_pair_signal_fA"]), "Alias ratio does not match inputs.")
    checks = forward["direct_terminal_holdouts"]
    require(len(checks) == 9 and all(row["direct_pair_contrast_fA"]*row["surrogate_pair_contrast_fA"] > 0 for row in checks),
            "Held-out terminal contrast sign check failed.")
    require(forward["maximum_relative_holdout_pair_error"] < 0.015, "Pair interpolation error exceeds the provisional 1.5% gate.")
    require(len(series) == 24 and all(row["uniform_current_pA"] > 0 for row in series), "Invalid series scenario data.")
    projections = sensitivity["conditional_projections"]
    for row in projections:
        first = row["geometry_only"]["fraction_information_retained_iid"]
        mid = row["geometry_and_readout_offsets"]["fraction_information_retained_iid"]
        last = row["geometry_readout_and_electrode_offsets"]["fraction_information_retained_iid"]
        require(-1e-9 <= last <= mid + 1e-9 <= first + 2e-9 <= 1 + 3e-9, "Nested projection spans are inconsistent.")
        if row["plan"] == "one_magnitude_pair":
            require(last < 1e-12, "One-magnitude pair was not confounded by free offsets.")
    refinement_checks = [r for r in refinement["resolution_summary"] if r["bias_mV"] == 50.0]
    require(len(refinement_checks) == 4, "Expected odd and fixed even contrast at both refinement salts.")
    relevant = [r for r in refinement["rows"] if r["bias_mV"] == 50.0 and r["amplitude_fraction"] == 0.60]
    require(relevant and all(np.isfinite(r["signed_contrast_fA"]) for r in relevant), "Invalid refinement values.")
    for case in cost["cases"]:
        for schedule in case["schedules"].values():
            require(schedule["reading_count"] == 21, "Comparison is not count matched.")
            require(np.isclose(schedule["total_seconds"],sum(schedule["phase_seconds"].values())), "Cost components do not sum.")
    return {
        "2A": {"checked_signed_cases": wall_checks, "convention": units["wall_convention"], "pilot_at_5_nm": units["pilot_at_5_nm"]},
        "2B": {"scenarios": alias, "target_definition": "Half of the signed ±0.6 axial-odd mirror contrast in fA. Offset prediction compares the even component of +50/−50 mV traces for uniform wall with and without +0.1 mV voltage offset."},
        "2C": {"series_points": series, "holdouts": checks, "relative_interpolation_error_limit": .015,
                 "measured": False, "error_gate_pass": True},
        "2D": {"projections": projections, "plot_floor": FLOOR, "model": sensitivity["error_model"]},
        "2E": {"grid_rows": relevant, "resolution_summary_at_50mV": refinement_checks,
                "plotted_condition": "1,000 mM, +50 mV, fractional amplitude 0.60, all grid points requested at 1e-10.",
                "plotted_transform": "100 times the grid contrast minus its 41x121 counterpart, divided by the magnitude of the 41x121 counterpart. Tight-tolerance checks appear in the companion table separately."},
        "2F": {"cost_scenario_results": cost["cases"], "measured": False, "conventions": cost["conventions"]},
    }


def render(data, figure, panel_dir):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.titleweight":"bold", "legend.frameon":False})
    fig, ax = plt.subplots(2, 3, figsize=(16.1, 9.35), layout="constrained")
    fig.suptitle("What the terminal current can reveal about an axial wall-charge contrast", fontsize=18,
                 fontweight="bold", x=.02, ha="left")
    captions = ("Wall-charge sign and scaling", "Assumed offset exceeds the charge signal", "Lumped access attenuates the contrast",
                "Signature remaining after nuisance fitting", "Refinement at 1,000 mM and +50 mV", "Equal readings can take different times")
    for i, a in enumerate(ax.flat):
        a.set_title(f"{chr(65+i)}   {captions[i]}", loc="left", pad=10, fontsize=11.6)
        a.grid(axis="y", color="#DCE2E7", linewidth=.65)
        a.set_axisbelow(True)

    panel = ax[0,0]
    rows = data["2A"]["checked_signed_cases"]
    for positive, color in ((True,"#C45B14"),(False,"#176A9A")):
        chosen=sorted((r for r in rows if (r["sigma_prescribed_C_m2"] > 0)==positive), key=lambda v:v["radius_nm"])
        label=f"{chosen[0]['sigma_prescribed_C_m2']*1e6:+.2f} μC/m²"
        panel.plot([r["radius_nm"] for r in chosen],[r["wall_q_dimensionless"] for r in chosen], "o-", color=color, label=label)
    panel.axhline(0, color="#74808A", linewidth=.8)
    panel.set(xlabel="Pore radius (nm)", ylabel="Dimensionless CPC wall input, q", xticks=(3,5,8))
    panel.legend(loc="upper left",fontsize=9)

    panel = ax[0,1]
    rows = data["2B"]["scenarios"]
    indices = np.arange(len(rows))
    target = [r["half_pair_signal_fA"] for r in rows]
    offset = [abs(r["induced_even_signal_from_0p1mV_voltage_offset_fA"]) for r in rows]
    for x, a, b in zip(indices,target,offset):
        panel.plot([x,x],[a,b],color="#AAB5BC",lw=1.05)
    panel.scatter(indices,target,color="#176A9A",s=52,label="Half the mirror contrast")
    panel.scatter(indices,offset,color="#C45B14",s=57,marker="s",label="Assumed +0.1 mV bias offset")
    panel.set_yscale("log")
    panel.set(xlabel="Salt (mM), ±50 mV commands", ylabel="Absolute even-current contribution (fA)", xticks=indices)
    panel.set_xticklabels([f"{r['salt_mM']:g}" for r in rows])
    panel.legend(loc="upper left",fontsize=8.5)

    panel = ax[0,2]
    for salt,color in COLORS.items():
        chosen=sorted((r for r in data["2C"]["series_points"] if r["salt_mM"] == salt), key=lambda r:r["hall_multiplier"])
        panel.plot([r["hall_multiplier"] for r in chosen], [abs(r["odd_pair_contrast_fA"]) for r in chosen], "o-", color=color,
                   label=f"{salt:g} mM", markeredgecolor="white", markeredgewidth=.4)
    panel.axvline(1, color="#74808A", linestyle=":", linewidth=1, label="1× ideal Hall reference")
    panel.set(xlabel="Multiplier on ideal Hall series resistance", ylabel="Modeled terminal pair contrast at +50 mV (fA)")
    panel.legend(fontsize=9)

    panel = ax[1,0]
    plans = [r for r in data["2D"]["projections"] if tuple(r["salt_mM"]) == SALTS_MM]
    labels = ["±50", "±50\n+ zero", "±50, ±25", "±50, ±25\n+ zero", "±50, ±25, ±10\n+ zero"]
    keys = ("geometry_only", "geometry_and_readout_offsets", "geometry_readout_and_electrode_offsets")
    for i,(key,label,color) in enumerate(zip(keys,("Radius and access","Add current offsets","Add voltage offsets"),("#A4B5BD","#176A9A","#C45B14"))):
        v = np.array([r[key]["fraction_information_retained_iid"] for r in plans])
        xp = np.arange(len(plans)) + (-.25 + i*.25)
        panel.bar(xp, v, .21, color=color, label=label)
        for x, y in zip(xp, v):
            if y < FLOOR:
                panel.scatter(x, .018, marker="v", color=color, s=23, clip_on=False)
        if key == keys[-1]:
            for x, y, row in zip(xp, v, plans):
                checked = [item["fraction_information_retained_iid"] for item in row["svd_threshold_sensitivity"]]
                checked.append(y)
                if y > FLOOR:
                    panel.errorbar(x, y, yerr=[[y-max(min(checked),FLOOR)],[max(checked)-y]], fmt="none", ecolor="#2B3036", capsize=2, lw=.9)
    panel.set(xticks=range(len(plans)), xlabel="Commands per salt (mV), all three salts", ylabel="Squared odd response retained (fraction)", ylim=(0,1.06))
    panel.set_xticklabels(labels, fontsize=8)
    panel.legend(fontsize=7.7,loc="upper center",bbox_to_anchor=(.50,-.22),ncol=3)

    panel = ax[1,1]
    high = [r for r in data["2E"]["grid_rows"] if r["salt_mM"] == 1000.0]
    grids=((41,121),(81,121),(41,241),(81,241),(121,361))
    for mode,label,color,marker in (("odd","Odd mirror pair","#176A9A","o"),("fixed_even","Fixed even pair","#C45B14","s")):
        chosen=[]
        for nr,nz in grids:
            values=[r for r in high if r["mode"]==mode and (r["nr"],r["nz"])==(nr,nz) and r["nominal_tolerance"]==1e-10]
            if values:
                require(len(values)==1,f"Multiple common-tolerance values for {mode} {nr}x{nz}.")
                chosen.append((grids.index((nr,nz)), values[0]["signed_contrast_fA"]))
        require(len(chosen)==len(grids),f"Missing high-salt grid for {mode}.")
        base=chosen[0][1]
        panel.scatter([x for x,y in chosen],[100*(y-base)/abs(base) for x,y in chosen],color=color,marker=marker,s=52,label=label)
    panel.axhline(0,color="#74808A",linewidth=.7)
    panel.set(xlabel="Radial × axial nodes",ylabel="Signed change from 41 × 121 (% of magnitude)",xticks=range(len(grids)))
    panel.set_xticklabels([f"{r}×{z}" for r,z in grids],rotation=20,ha="right", fontsize=8)
    panel.legend(fontsize=9,loc="center right")

    panel = ax[1,2]
    cost=data["2F"]["cost_scenario_results"]
    n=np.arange(len(cost))
    for k,i,color,label in (("single_salt_21_reading_repeats",-.17,"#176A9A","One salt: repeated sweep"),
                            ("three_salt_21_reading_sweep",.17,"#C45B14","Three salts: one sweep each")):
        values=[r["schedules"][k]["total_seconds"] for r in cost]
        panel.bar(n+i, values, .33, color=color,label=label)
        for loc,value in zip(n+i,values):
            panel.text(loc,value+9,f"{value:.1f}",ha="center",fontsize=8)
    panel.set(xticks=n, ylabel="Calculated elapsed seconds (scenario)",xlabel="Timing scenario, 21 readings per arm",ylim=(0,625))
    panel.set_xticklabels(["Fast exchange","Middle","Slow exchange"])
    panel.legend(fontsize=9, loc="upper left")
    fig.savefig(figure,dpi=240,facecolor="white")
    if panel_dir:
        panel_dir.mkdir(parents=True,exist_ok=True)
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        for i, a in enumerate(ax.flat):
            box=a.get_tightbbox(renderer).expanded(1.02,1.02).transformed(fig.dpi_scale_trans.inverted())
            fig.savefig(panel_dir/f"2{chr(65+i)}.png",dpi=175,bbox_inches=box,facecolor="white")
    plt.close(fig)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results/step02"))
    p.add_argument("--api-panels-dir",type=Path)
    args=p.parse_args()
    root=args.results
    filenames=("wall_units.json","terminal_forward.json","terminal_sensitivity.json","series_access_scenarios.csv","contrast_refinement.json","acquisition_cost.json")
    paths=[root/name for name in filenames]
    data=verify(*(load_numeric(p) if p.suffix==".csv" else read(p) for p in paths))
    image=root/"step02_measurement_figure.png"
    render(data,image,args.api_panels_dir)
    evidence={"scope":"Step 2 measurement-model evidence. Inputs are forward simulations and timing/noise scenarios. No calibrated target sensor covariance, target cycle time or measured detectability is inferred.",
              "panels":data,"sha256":{p.name:sha256(p) for p in (*paths,image)}}
    (root/"step02_panel_evidence.json").write_text(json.dumps(evidence,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print(f"Verified and rendered {len(data)} Step 2 panels: {image}")


if __name__=="__main__":
    main()
