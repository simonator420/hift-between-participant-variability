#!/usr/bin/env python3
"""Build the three numbered manuscript figures from saved analytical results.

The visual system matches the companion Bryant/MUNI sport-science projects:
compact Helvetica/Arial typography, colour-blind-aware accents, restrained
gridlines, uncluttered axes, panel labels, and journal-ready vector/raster
exports. No model is refitted by this script.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import gettempdir

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "refined"
OUT = ROOT / "outputs" / "paper_figures"

# Companion-project palette.
NAV = "#1c3557"
BLUE = "#2c5f8a"
VERMILLION = "#d55e00"
GREEN = "#2e7d4f"
PURPLE = "#cc79a7"
INK = "#262626"
MUTED = "#555555"
GRAY = "#7a7a7a"
GRID = "#ebebeb"
SPINE = "#c4c4c4"
LIGHT_BLUE = "#d4e8f7"
LIGHT_GREEN = "#e5f4eb"
LIGHT_RED = "#f5e2e2"
LIGHT_AMBER = "#fff4e6"

W_DOUBLE = 190 / 25.4  # PLOS two-column width, inches

# Match the typography of the manually finished 770 px-wide Fig. 1 SVG when
# every figure is placed at the same 190 mm manuscript width.
FIG1_REFERENCE_WIDTH_PX = 770
POINTS_PER_FIG1_PX = W_DOUBLE * 72 / FIG1_REFERENCE_WIDTH_PX
PANEL_TITLE_SIZE = 12.5 * POINTS_PER_FIG1_PX
BODY_TEXT_SIZE = 12 * POINTS_PER_FIG1_PX
TICK_TEXT_SIZE = 8.0
PLOT_TOP = 0.935


def register_helvetica_neue_bold() -> None:
    """Expose the bold face from macOS's TTC so Matplotlib selects it reliably."""
    collection_path = Path("/System/Library/Fonts/HelveticaNeue.ttc")
    if not collection_path.exists():
        return
    try:
        from fontTools.ttLib import TTCollection

        font_path = Path(gettempdir()) / "hift-figure-fonts" / "HelveticaNeue-Bold.ttf"
        if not font_path.exists():
            font_path.parent.mkdir(parents=True, exist_ok=True)
            TTCollection(collection_path).fonts[1].save(font_path)
        font_manager.fontManager.addfont(font_path)
    except Exception:
        # Other systems retain the declared Helvetica/Arial/DejaVu fallback stack.
        pass


def apply_house_style() -> None:
    register_helvetica_neue_bold()
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.22,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Helvetica Neue",
                "Helvetica",
                "Arial",
                "DejaVu Sans",
                "sans-serif",
            ],
            "font.size": BODY_TEXT_SIZE,
            "axes.titlesize": PANEL_TITLE_SIZE,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelsize": BODY_TEXT_SIZE,
            "axes.labelpad": 7,
            "axes.titlepad": 9,
            "xtick.labelsize": TICK_TEXT_SIZE,
            "ytick.labelsize": TICK_TEXT_SIZE,
            "xtick.major.pad": 4,
            "ytick.major.pad": 4,
            "legend.fontsize": TICK_TEXT_SIZE,
            "legend.frameon": False,
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.7,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.grid": True,
            "axes.grid.axis": "x",
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "grid.alpha": 1.0,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.4,
            "lines.markersize": 4,
        }
    )
    OUT.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, stem: str) -> None:
    """Export editable vectors, a preview PNG, and PLOS-ready LZW TIFF."""
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", facecolor="white")
    fig.savefig(
        OUT / f"{stem}.png",
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.22,
        facecolor="white",
    )
    tiff_path = OUT / f"{stem}.tif"
    fig.savefig(
        tiff_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.22,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    # Matplotlib writes TIFFs as RGBA even against a white canvas. Flatten the
    # unused alpha channel for conservative journal-submission compatibility.
    with Image.open(tiff_path) as image:
        rgb = image.convert("RGB")
    rgb.save(tiff_path, format="TIFF", compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.13, y: float = 1.065) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )


def figure_1() -> None:
    """Analytic sample flow for primary and all-available analyses."""
    fig, ax = plt.subplots(figsize=(W_DOUBLE, 4.85))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8.5)
    ax.axis("off")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        face: str,
        edge: str,
        text_color: str = NAV,
        bold: bool = False,
        fontsize: float = 8.2,
        linewidth: float = 1.35,
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2),
                w,
                h,
                boxstyle="round,pad=0.08,rounding_size=0.12",
                facecolor=face,
                edgecolor=edge,
                linewidth=linewidth,
                zorder=2,
            )
        )
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            multialignment="center",
            linespacing=1.35,
            fontsize=fontsize,
            color=text_color,
            fontweight="bold" if bold else "normal",
            zorder=3,
        )

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.05,
                color=MUTED,
                shrinkA=0,
                shrinkB=0,
                zorder=1,
            )
        )

    # Main source box.
    box(
        6.0,
        7.1,
        6.1,
        1.35,
        "Available study data\n28 participants | 81 recorded sessions",
        face=LIGHT_BLUE,
        edge=BLUE,
        bold=True,
        fontsize=8.7,
    )

    # Primary cohort and its explicit exclusion.
    box(
        3.8,
        4.65,
        5.6,
        1.55,
        "Primary complete-case cohort\n25 participants | 75 sessions\n3 workout formats per participant",
        face=LIGHT_GREEN,
        edge=GREEN,
        text_color=GREEN,
        bold=True,
    )
    box(
        9.2,
        4.65,
        4.25,
        1.55,
        "Excluded from the primary cohort\n3 participants without a complete\nEMOM block",
        face=LIGHT_RED,
        edge="#b83232",
        text_color="#b83232",
    )

    # Supportive all-available branch.
    box(
        6.0,
        1.75,
        6.1,
        1.55,
        "Outcome-specific all-available analyses\nup to 28 participants | 81 sessions\n(incomplete profiles retained when eligible)",
        face=LIGHT_AMBER,
        edge=VERMILLION,
        text_color="#8a4306",
        bold=True,
    )

    arrow(6.0, 6.42, 3.8, 5.43)
    arrow(6.0, 6.42, 9.2, 5.43)
    # Route the all-available branch through the gap between the primary and
    # exclusion boxes so it cannot be misread as descending from the primary
    # complete-case cohort.
    arrow(6.82, 6.42, 6.82, 2.53)

    ax.text(
        0.35,
        7.1,
        "SOURCE",
        rotation=90,
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=GRAY,
    )
    ax.text(
        0.35,
        4.65,
        "PRIMARY",
        rotation=90,
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=GRAY,
    )
    ax.text(
        0.35,
        1.75,
        "SUPPORTIVE",
        rotation=90,
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=GRAY,
    )
    fig.subplots_adjust(left=0.035, right=0.985, top=0.955, bottom=0.045)
    save_figure(fig, "Fig1_analytic_sample_flow")


def plot_participant_intervals(
    ax: plt.Axes,
    data: pd.DataFrame,
    order: list[int],
    *,
    median_col: str,
    low_col: str,
    high_col: str,
    xlabel: str,
    title: str,
    xlim: tuple[float, float],
) -> None:
    workouts = [
        ("AMRAP", BLUE, "o", -0.22),
        ("FT", VERMILLION, "s", 0.00),
        ("EMOM", GREEN, "^", 0.22),
    ]
    id_to_y = {participant: i for i, participant in enumerate(order)}
    for workout, color, marker, offset in workouts:
        d = data[data.workout.eq(workout)].copy()
        d["y"] = d.id.astype(int).map(id_to_y).astype(float) + offset
        d = d.sort_values("y")
        x = d[median_col].to_numpy(float)
        ax.errorbar(
            x,
            d.y,
            xerr=[x - d[low_col].to_numpy(float), d[high_col].to_numpy(float) - x],
            fmt=marker,
            color=color,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=3.8,
            elinewidth=1.0,
            capsize=1.8,
            capthick=0.9,
            linewidth=0,
            label=workout,
            zorder=3,
        )
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.75, len(order) - 0.25)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([str(value) for value in order])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def figure_2() -> None:
    rpe = pd.read_csv(RESULTS / "tables" / "individual_rpe_predictions.csv")
    lactate = pd.read_csv(RESULTS / "tables" / "individual_lactate_predictions.csv")

    # One ordering across both panels supports direct participant-level reading.
    order = (
        rpe[rpe.workout.eq("AMRAP")]
        .sort_values("expected_rpe_median", ascending=False)
        .id.astype(int)
        .tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE, 8.30), sharey=True)
    plot_participant_intervals(
        axes[0],
        rpe,
        order,
        median_col="expected_rpe_median",
        low_col="expected_rpe_q025",
        high_col="expected_rpe_q975",
        xlabel="Posterior expected RPE (CR-10)",
        title="Expected RPE",
        xlim=(4.8, 10.0),
    )
    plot_participant_intervals(
        axes[1],
        lactate,
        order,
        median_col="conditional_median_mmol_median",
        low_col="conditional_median_mmol_q025",
        high_col="conditional_median_mmol_q975",
        xlabel="Conditional median lactate (mmol/L)",
        title="Post-workout lactate",
        xlim=(4.5, 19.5),
    )
    participant_axis_label = "Participant ID (ordered by AMRAP expected RPE)"
    axes[0].set_ylabel(participant_axis_label)
    axes[1].set_ylabel(participant_axis_label)
    axes[1].tick_params(axis="y", left=True, labelleft=True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=3,
        handletextpad=0.55,
        columnspacing=1.7,
    )
    add_panel_label(axes[0], "A", x=-0.13, y=1.055)
    add_panel_label(axes[1], "B", x=-0.13, y=1.055)
    fig.subplots_adjust(left=0.115, right=0.975, top=PLOT_TOP, bottom=0.125, wspace=0.42)
    save_figure(fig, "Fig2_participant_level_predictions")


def prior_data() -> pd.DataFrame:
    data = pd.read_csv(RESULTS / "tables" / "prior_sensitivity_comparison.csv")
    data["short_prior"] = np.select(
        [
            data.prior.str.startswith("calibrated"),
            data.prior.str.startswith("relaxed"),
            data.prior.str.startswith("original"),
        ],
        ["Calibrated", "Relaxed", "Original"],
        default=data.prior,
    )
    additions = []
    # The deliberately very-wide prior was part of the reported RPE sensitivity
    # set only. Keep the separately computed lactate fit out of the manuscript
    # figure so the plotted analyses match Methods, Results, and Table 3.
    for outcome, filename in [
        ("RPE", ROOT / "outputs" / "summaries" / "rpe_ordinal_wide_prior.json"),
    ]:
        values = json.loads(filename.read_text())["vpc"]
        additions.append(
            {
                "outcome": outcome,
                "prior": "very-wide sensitivity prior",
                "short_prior": "Very wide",
                "q025": values["q025"],
                "median": values["median"],
                "q975": values["q975"],
            }
        )
    return pd.concat([data, pd.DataFrame(additions)], ignore_index=True)


def plot_prior_panel(ax: plt.Axes, data: pd.DataFrame, outcome: str, color: str) -> None:
    labels = ["Calibrated", "Relaxed", "Original"]
    if outcome == "RPE":
        labels.append("Very wide")
    d = data[data.outcome.eq(outcome)].set_index("short_prior").loc[labels].reset_index()
    y = np.arange(len(labels))
    x = d["median"].to_numpy(float)
    ax.errorbar(
        x,
        y,
        xerr=[x - d.q025.to_numpy(float), d.q975.to_numpy(float) - x],
        fmt="o",
        color=color,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.55,
        markersize=4.6,
        elinewidth=1.2,
        capsize=2.4,
        capthick=1.0,
        linewidth=0,
        zorder=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xticks(np.arange(0, 0.81, 0.2))
    ax.set_xlabel("Variance partition coefficient")
    ax.set_title(f"{outcome}: prior sensitivity")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def plot_loo_panel(
    ax: plt.Axes,
    table: pd.DataFrame,
    outcome: str,
    color: str,
    *,
    show_ylabels: bool,
) -> None:
    d = table[table.outcome.eq(outcome)].sort_values("omitted_id").reset_index(drop=True)
    y = np.arange(len(d))
    x = d.vpc_median.to_numpy(float)
    full_median = float(d.full_vpc_median.iloc[0])
    summary_name = "rpe_calibrated.json" if outcome == "RPE" else "lactate_calibrated.json"
    full = json.loads((RESULTS / "summaries" / summary_name).read_text())["vpc"]

    ax.axvspan(full["q025"], full["q975"], color=color, alpha=0.075, linewidth=0, zorder=0)
    ax.axvline(full_median, color=INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.errorbar(
        x,
        y,
        xerr=[x - d.vpc_q025.to_numpy(float), d.vpc_q975.to_numpy(float) - x],
        fmt="o",
        color=color,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.4,
        markersize=3.25,
        elinewidth=0.85,
        capsize=1.4,
        capthick=0.75,
        linewidth=0,
        zorder=3,
    )
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xticks(np.arange(0, 0.81, 0.2))
    ax.set_yticks(y)
    if show_ylabels:
        # Use a contiguous plotting index rather than the non-contiguous source
        # identifiers. The rows remain sorted by omitted_id, so the same 1--25
        # mapping is used for RPE and lactate without changing any estimates.
        ax.set_yticklabels(np.arange(1, len(d) + 1).astype(str))
        ax.set_ylabel("Omitted participant (plot index)")
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", left=False)
    ax.set_xlabel("VPC after participant omission")
    ax.set_title(f"{outcome}: leave-one-participant-out")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def figure_3() -> None:
    priors = prior_data()
    loo = pd.read_csv(RESULTS / "tables" / "leave_one_participant_out_vpc.csv")

    # Guard the display-only reindexing: both outcomes must contain exactly the
    # same 25 complete-case participants before their source IDs are replaced
    # by the contiguous 1--25 plotting index.
    complete_case = pd.read_csv(ROOT / "data" / "derived" / "hift_long_complete_case.csv")
    complete_ids = tuple(sorted(complete_case["id"].astype(int).unique()))
    rpe_ids = tuple(sorted(loo.loc[loo.outcome.eq("RPE"), "omitted_id"].astype(int)))
    lactate_ids = tuple(sorted(loo.loc[loo.outcome.eq("Lactate"), "omitted_id"].astype(int)))
    if len(complete_ids) != 25 or rpe_ids != complete_ids or lactate_ids != complete_ids:
        raise ValueError(
            "Figure 3 LOO rows do not match the 25-participant complete-case sample."
        )

    fig = plt.figure(figsize=(W_DOUBLE, 8.55))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.0, 2.65],
        left=0.125,
        right=0.975,
        top=PLOT_TOP,
        bottom=0.135,
        hspace=0.62,
        wspace=0.44,
    )
    axes = np.array(
        [
            [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])],
            [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])],
        ]
    )

    plot_prior_panel(axes[0, 0], priors, "RPE", BLUE)
    plot_prior_panel(axes[0, 1], priors, "Lactate", VERMILLION)
    plot_loo_panel(axes[1, 0], loo, "RPE", BLUE, show_ylabels=True)
    plot_loo_panel(axes[1, 1], loo, "Lactate", VERMILLION, show_ylabels=True)

    add_panel_label(axes[0, 0], "A", x=-0.15, y=1.075)
    add_panel_label(axes[0, 1], "B", x=-0.15, y=1.075)
    add_panel_label(axes[1, 0], "C", x=-0.15, y=1.045)
    add_panel_label(axes[1, 1], "D", x=-0.15, y=1.045)

    interval_handles = (
        Line2D(
            [0], [0], marker="o", color=BLUE, markerfacecolor=BLUE,
            markeredgecolor="white", linewidth=1.0, markersize=4,
        ),
        Line2D(
            [0], [0], marker="o", color=VERMILLION, markerfacecolor=VERMILLION,
            markeredgecolor="white", linewidth=1.0, markersize=4,
        ),
    )
    band_handles = (
        Patch(facecolor=BLUE, alpha=0.10, edgecolor="none"),
        Patch(facecolor=VERMILLION, alpha=0.10, edgecolor="none"),
    )
    legend_handles = [
        interval_handles,
        Line2D([0], [0], color=INK, linewidth=1.0, linestyle=(0, (4, 3)), label="Full-sample median"),
        band_handles,
    ]
    legend_labels = [
        "Posterior median and 95% CrI",
        "Full-sample median",
        "Full-sample 95% CrI",
    ]
    fig.legend(
        handles=legend_handles,
        labels=legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=3,
        handletextpad=0.55,
        columnspacing=1.5,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)},
    )
    save_figure(fig, "Fig3_prior_sensitivity_and_loo")


def main() -> None:
    apply_house_style()
    figure_1()
    figure_2()
    figure_3()
    print(f"Saved manuscript figures to {OUT}")


if __name__ == "__main__":
    main()
