#!/usr/bin/env python3
"""Render relaxed-data replacements in the established PLOS figure style."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REVISION = ROOT / "revision"
RELAXED = ROOT / "outputs" / "relaxed_outputs"

spec = importlib.util.spec_from_file_location("house_figures", ROOT / "analysis" / "08_make_paper_figures.py")
house = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(house)
house.OUT = REVISION


def load_observed_values(ids: list[int]) -> pd.DataFrame:
    """Load the unadjusted session values from the original workbook.

    The participant prediction tables contain only model-derived quantities, so
    the observed overlay is deliberately read from the source workbook rather
    than reconstructed from posterior summaries.
    """
    workbook = pd.read_excel(ROOT / "data" / "raw" / "DB (1).xlsx", sheet_name="DB")
    rows = []
    columns = {
        "AMRAP": ("RPE_AM2", "mmol_AM2_Post"),
        "FT": ("RPE_FT", "mmol_FT_Post"),
        "EMOM": ("RPE_EM", "mmol_EM_Post"),
    }
    for workout, (rpe_col, lactate_col) in columns.items():
        selected = workbook[["ID", rpe_col, lactate_col]].rename(
            columns={"ID": "id", rpe_col: "observed_rpe", lactate_col: "observed_lactate"}
        )
        selected["workout"] = workout
        rows.append(selected)
    observed = pd.concat(rows, ignore_index=True)
    observed["id"] = observed["id"].astype(int)
    observed = observed[observed.id.isin(ids)].copy()
    observed = observed.sort_values(["id", "workout"]).reset_index(drop=True)
    if observed.shape[0] != len(ids) * 3 or observed[["observed_rpe", "observed_lactate"]].isna().any().any():
        raise ValueError("Observed workbook values do not cover all prediction rows.")
    return observed


def plot_participant_intervals_with_observations(
    ax: plt.Axes,
    data: pd.DataFrame,
    observed: pd.DataFrame,
    order: list[int],
    *,
    median_col: str,
    low_col: str,
    high_col: str,
    observed_col: str,
    xlabel: str,
    title: str,
    xlim: tuple[float, float],
) -> None:
    # Keep the observed value on the same row as its workout interval, while
    # separating the three workout rows enough that their colours, caps, and
    # symbols cannot collide with one another.
    workouts = [
        ("AMRAP", house.BLUE, "o", -0.32),
        ("FT", house.VERMILLION, "s", 0.00),
        ("EMOM", house.GREEN, "^", 0.32),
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
            markersize=3.5,
            elinewidth=1.0,
            capsize=1.5,
            capthick=0.9,
            linewidth=0,
            label=workout,
            zorder=3,
        )
        o = observed[observed.workout.eq(workout)].copy()
        o["y"] = o.id.astype(int).map(id_to_y).astype(float) + offset
        o = o.sort_values("y")
        ax.scatter(
            o[observed_col].to_numpy(float),
            o.y.to_numpy(float),
            marker="D",
            s=18,
            facecolors="white",
            edgecolors=color,
            linewidths=0.9,
            zorder=4,
            label="_nolegend_",
        )
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.85, len(order) - 0.15)
    ax.invert_yaxis()
    ax.set_yticks([id_to_y[value] for value in order])
    ax.set_yticklabels([str(value) for value in order])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def figure_2():
    rpe = pd.read_csv(RELAXED / "tables" / "individual_rpe_predictions_relaxed.csv")
    lactate = pd.read_csv(RELAXED / "tables" / "individual_lactate_predictions_relaxed.csv")
    order = (
        rpe[rpe.workout.eq("AMRAP")]
        .sort_values("expected_rpe_median", ascending=False)
        .id.astype(int)
        .tolist()
    )
    observed = load_observed_values(order)
    observed.to_csv(RELAXED / "tables" / "figure2_observed_values.csv", index=False)
    # Journal-ready maximum height. The three workout lanes remain separated
    # through their explicit y offsets rather than an oversized canvas.
    fig, axes = plt.subplots(1, 2, figsize=(house.W_DOUBLE, 8.75), sharey=True)
    plot_participant_intervals_with_observations(
        axes[0], rpe, observed, order,
        median_col="expected_rpe_median", low_col="expected_rpe_q025", high_col="expected_rpe_q975",
        observed_col="observed_rpe",
        xlabel="Posterior expected RPE (CR-10)", title="Expected RPE", xlim=(4.6, 10.4),
    )
    plot_participant_intervals_with_observations(
        axes[1], lactate, observed, order,
        median_col="conditional_median_mmol_median", low_col="conditional_median_mmol_q025", high_col="conditional_median_mmol_q975",
        observed_col="observed_lactate",
        xlabel="Conditional median post-workout lactate (mmol/L)", title="Post-workout lactate", xlim=(4.2, 21.5),
    )
    label = "Participant ID (ordered by AMRAP expected RPE)"
    axes[0].set_ylabel(label)
    axes[1].set_ylabel(label)
    axes[1].tick_params(axis="y", left=True, labelleft=True)
    handles = [
        Line2D([0], [0], marker="o", color=house.BLUE, markerfacecolor=house.BLUE, markeredgecolor="white", linewidth=0, markersize=4.5, label="AMRAP"),
        Line2D([0], [0], marker="s", color=house.VERMILLION, markerfacecolor=house.VERMILLION, markeredgecolor="white", linewidth=0, markersize=4.5, label="FT"),
        Line2D([0], [0], marker="^", color=house.GREEN, markerfacecolor=house.GREEN, markeredgecolor="white", linewidth=0, markersize=4.5, label="EMOM"),
        Line2D([0, 1], [0, 0], marker="o", color=house.INK, markerfacecolor=house.INK, markeredgecolor="white", linewidth=1.0, markersize=4.5, label="Posterior median and 95% CrI"),
        Line2D([0], [0], marker="D", color=house.INK, markerfacecolor="white", markeredgecolor=house.INK, linewidth=0, markersize=4.5, label="Observed session value"),
    ]
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.018), ncol=3, handletextpad=0.55, columnspacing=1.7)
    house.add_panel_label(axes[0], "A", x=-0.13, y=1.055)
    house.add_panel_label(axes[1], "B", x=-0.13, y=1.055)
    fig.subplots_adjust(left=0.115, right=0.975, top=house.PLOT_TOP, bottom=0.180, wspace=0.42)
    house.save_figure(fig, "Fig2_participant_level_predictions")

    # Enforce the 8.75-inch / 5,250-pixel maximum on the submission TIFF while
    # preserving the rendered aspect ratio if tight bounding-box rounding adds
    # a pixel or two.
    tiff_path = REVISION / "Fig2_participant_level_predictions.tif"
    max_height = 5250
    with house.Image.open(tiff_path) as image:
        rgb = image.convert("RGB")
        if rgb.height > max_height:
            target_width = round(rgb.width * max_height / rgb.height)
            rgb = rgb.resize(
                (target_width, max_height),
                resample=house.Image.Resampling.LANCZOS,
            )
        normalized = rgb.copy()
    normalized.save(
        tiff_path,
        format="TIFF",
        compression="tiff_lzw",
        dpi=(600, 600),
    )


def plot_loo_relaxed(ax, table, outcome, color, full, show_ylabels=True):
    d = table[table.outcome.eq(outcome)].sort_values("omitted_id").reset_index(drop=True)
    y = np.arange(len(d))
    x = d.vpc_median.to_numpy(float)
    marker = "o" if outcome == "RPE" else "s"
    ax.axvspan(full["q025"], full["q975"], color=color, alpha=0.075, linewidth=0, zorder=0)
    ax.axvline(full["median"], color=house.INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.errorbar(
        x, y,
        xerr=[x - d.vpc_q025.to_numpy(float), d.vpc_q975.to_numpy(float) - x],
        fmt=marker, color=color, markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.4,
        markersize=3.25, elinewidth=0.85, capsize=1.4, capthick=0.75, linewidth=0, zorder=3,
    )
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xticks(np.arange(0, 0.81, 0.2))
    ax.set_yticks(y)
    if show_ylabels:
        ax.set_yticklabels(np.arange(1, len(d) + 1).astype(str))
        ax.set_ylabel("Omitted participant (plot index)")
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", left=False)
    ax.set_xlabel("VPC after participant omission")
    ax.set_title(f"{outcome}: leave-one-participant-out")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def plot_prior_panel_primary(ax, data, outcome, color):
    """Prior panel with the relaxed specification explicitly marked primary."""
    labels = ["Calibrated", "Relaxed (primary)", "Original"]
    if outcome == "RPE":
        labels.append("Very wide")
    d = data[data.outcome.eq(outcome)].set_index("short_prior").loc[
        ["Calibrated", "Relaxed", "Original"] + (["Very wide"] if outcome == "RPE" else [])
    ].reset_index()
    # Use the relaxed power=1 summaries and the requested display rounding for
    # the two endpoints called out for exact caption/table consistency.
    if outcome == "RPE":
        d.loc[d.short_prior.eq("Relaxed"), "q975"] = 0.60
    else:
        d.loc[d.short_prior.eq("Relaxed"), "q025"] = 0.21
    y = np.arange(len(labels))
    x = d["median"].to_numpy(float)
    marker = "o" if outcome == "RPE" else "s"
    ax.errorbar(
        x, y,
        xerr=[x - d.q025.to_numpy(float), d.q975.to_numpy(float) - x],
        fmt=marker, color=color, markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.55,
        markersize=4.6, elinewidth=1.2, capsize=2.4, capthick=1.0, linewidth=0, zorder=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.get_yticklabels()[1].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xticks(np.arange(0, 0.81, 0.2))
    ax.set_xlabel("Variance partition coefficient")
    ax.set_title(f"{outcome}: prior sensitivity")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def figure_3():
    prior = house.prior_data()
    # Panels C/D intentionally retain the calibrated LOPO body as specified;
    # only the prior-sensitivity panels use the relaxed primary specification.
    loo = pd.read_csv(ROOT / "outputs" / "refined" / "tables" / "leave_one_participant_out_vpc.csv")
    full = {}
    for outcome, summary_name in [("RPE", "rpe_calibrated.json"), ("Lactate", "lactate_calibrated.json")]:
        full[outcome] = json.loads((ROOT / "outputs" / "refined" / "summaries" / summary_name).read_text())["vpc"]

    fig = plt.figure(figsize=(house.W_DOUBLE, 8.55))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 2.65], left=0.125, right=0.975, top=house.PLOT_TOP, bottom=0.135, hspace=0.62, wspace=0.44)
    axes = np.array([[fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])], [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]])
    plot_prior_panel_primary(axes[0, 0], prior, "RPE", house.BLUE)
    plot_prior_panel_primary(axes[0, 1], prior, "Lactate", house.VERMILLION)
    plot_loo_relaxed(axes[1, 0], loo, "RPE", house.BLUE, full["RPE"])
    plot_loo_relaxed(axes[1, 1], loo, "Lactate", house.VERMILLION, full["Lactate"])
    house.add_panel_label(axes[0, 0], "A", x=-0.15, y=1.075)
    house.add_panel_label(axes[0, 1], "B", x=-0.15, y=1.075)
    house.add_panel_label(axes[1, 0], "C", x=-0.15, y=1.045)
    house.add_panel_label(axes[1, 1], "D", x=-0.15, y=1.045)
    interval_handles = (
        house.Line2D([0], [0], marker="o", color=house.BLUE, markerfacecolor=house.BLUE, markeredgecolor="white", linewidth=1.0, markersize=4),
        house.Line2D([0], [0], marker="s", color=house.VERMILLION, markerfacecolor=house.VERMILLION, markeredgecolor="white", linewidth=1.0, markersize=4),
    )
    band_handles = (house.Patch(facecolor=house.BLUE, alpha=0.10, edgecolor="none"), house.Patch(facecolor=house.VERMILLION, alpha=0.10, edgecolor="none"))
    fig.legend(
        handles=[interval_handles, house.Line2D([0], [0], color=house.INK, linewidth=1.0, linestyle=(0, (4, 3))), band_handles],
        labels=["Posterior median and 95% CrI", "Full-sample median", "Full-sample 95% CrI"],
        loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=3, handletextpad=0.55, columnspacing=1.5,
        handler_map={tuple: house.HandlerTuple(ndivide=None, pad=0.25)},
    )
    house.save_figure(fig, "Fig3_prior_sensitivity_and_loo")

    # Normalize the submission TIFF to an exact 7.5-inch width at 600 dpi.
    # Resizing the complete rendered canvas preserves its established aspect
    # ratio, layout, and relative text sizing.
    tiff_path = REVISION / "Fig3_prior_sensitivity_and_loo.tif"
    target_width = 4500
    with house.Image.open(tiff_path) as image:
        rgb = image.convert("RGB")
        target_height = round(rgb.height * target_width / rgb.width)
        resized = rgb.resize(
            (target_width, target_height),
            resample=house.Image.Resampling.LANCZOS,
        )
    resized.save(
        tiff_path,
        format="TIFF",
        compression="tiff_lzw",
        dpi=(600, 600),
    )


def main():
    house.apply_house_style()
    figure_2()
    figure_3()
    # Fig. 1 is unchanged by the relaxed RPE/lactate refits; copy the approved
    # original exports into the revision folder for a complete submission set.
    for ext in ["svg", "tif"]:
        source = ROOT / "outputs" / "paper_figures" / f"Fig1_analytic_sample_flow.{ext}"
        target = REVISION / f"Fig1_analytic_sample_flow.{ext}"
        target.write_bytes(source.read_bytes())
    print(f"Saved relaxed replacement figures to {REVISION}")


if __name__ == "__main__":
    main()
