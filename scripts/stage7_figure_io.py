"""Render matched multi-panel manuscript figures and their audit evidence."""

from hashlib import sha256
import json
from pathlib import Path
import string

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/step07"

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9.5,
    "text.color": "#222633", "axes.labelcolor": "#222633",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#677384",
    "xtick.color": "#222633", "ytick.color": "#222633", "legend.frameon": False,
    "svg.fonttype": "none",
}


def figure_stem(figure_id):
    if figure_id in [str(i) for i in range(1, 7)]:
        return f"figure_{int(figure_id):02d}"
    if figure_id in [f"S{i}" for i in range(1, 4)]:
        return f"figure_S{int(figure_id[1:]):02d}"
    raise ValueError(f"Invalid Step 7 figure identifier: {figure_id!r}")


def json_value(value):
    """Preserve NumPy evidence with the same finite JSON representation."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported panel data: {type(value).__name__}.")


def normalized_figure_paths(source_paths):
    return {
        file.relative_to(ROOT).as_posix(): sha256(file.read_bytes()).hexdigest()
        for file in sorted({(ROOT / name).resolve() for name in source_paths})
    }


def draw_panel(ax, plot, letter):
    title, definition, data = plot(ax)
    if not isinstance(title, str) or not title.strip() or not isinstance(definition, str) or not definition.strip():
        raise ValueError(f"Panel {letter} needs a title and evidence definition.")
    if not isinstance(data, (list, dict)) or not data:
        raise ValueError(f"Panel {letter} needs nonempty numerical evidence.")
    ax.set_title("", loc="center")
    ax.set_title(f"{letter}   {title}", loc="left", pad=24, fontsize=12, fontweight="semibold")
    return title, definition, data


def render(figure_id, title, panels, source_paths):
    """Render a 3 by 2 figure and one standalone image for each evidence record."""
    stem = figure_stem(figure_id)
    if len(panels) != 6 or not source_paths:
        raise ValueError("An assembled figure requires six panels and source files.")
    for folder in ("figures", "panels", "evidence"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    evidence = {
        "figure_id": figure_id, "figure_title": title,
        "assembled_figure": f"figures/{stem}.png", "vector_figure": f"figures/{stem}.svg",
        "input_sha256": normalized_figure_paths(source_paths),
        "panels": {},
    }
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 2, figsize=(13.8, 12.2), layout="constrained")
        fig.get_layout_engine().set(w_pad=.16, h_pad=.17, wspace=.075, hspace=.08)
        fig.suptitle(title, fontsize=18, fontweight="semibold")
        for letter, plot, ax in zip(string.ascii_uppercase, panels, axes.flat):
            panel_id = f"{figure_id}{letter}"
            panel_title, definition, data = draw_panel(ax, plot, letter)
            specific, pane = plt.subplots(figsize=(7.3, 4.4), layout="constrained")
            specific.get_layout_engine().set(w_pad=.13, h_pad=.14)
            draw_panel(pane, plot, letter)
            image = f"panels/{panel_id}.png"
            specific.savefig(OUT / image, dpi=165, facecolor="white")
            plt.close(specific)
            evidence["panels"][letter] = {"id": panel_id, "title": panel_title,
                                          "definition": definition, "image": image, "data": data}
        fig.savefig(OUT / evidence["assembled_figure"], dpi=300, facecolor="white")
        fig.savefig(OUT / evidence["vector_figure"], facecolor="white", metadata={"Date": None})
        plt.close(fig)
    file = OUT / f"evidence/{stem}.json"
    file.write_text(json.dumps(evidence, indent=2, allow_nan=False, default=json_value) + "\n", encoding="utf-8")
    print(f"Saved {stem} and its A–F panels", flush=True)
    return evidence
