#!/usr/bin/env python3
"""Render Comment 09 figures with the established manuscript figure style.

This script only reads archived posterior summaries/predictions and the deposited
workbook.  It does not refit any model or modify manuscript files.  The plotting
functions deliberately reuse the house style from ``08_make_paper_figures.py``
so that the revised figures remain visually comparable with the submitted ones.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision" / "comment09_figures"
OUT.mkdir(parents=True, exist_ok=True)
RELAXED = ROOT / "outputs" / "relaxed_outputs"
TABLES = ROOT / "revision" / "comment03_relaxed_sensitivity" / "tables"

spec = importlib.util.spec_from_file_location(
    "house_figures", ROOT / "analysis" / "08_make_paper_figures.py"
)
house = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(house)
house.OUT = OUT


def participant_mapping() -> pd.DataFrame:
    mapping = pd.read_csv(TABLES / "participant_id_mapping.csv")
    required = {"display_index", "workbook_id"}
    if not required.issubset(mapping.columns):
        raise ValueError(f"Participant mapping is missing {required - set(mapping.columns)}")
    mapping["display_index"] = mapping["display_index"].astype(int)
    mapping["workbook_id"] = mapping["workbook_id"].astype(int)
    if mapping.shape[0] != 25 or mapping.display_index.tolist() != list(range(1, 26)):
        raise ValueError("Comment 03 mapping must contain the 25 display indices 1--25.")
    if mapping.workbook_id.duplicated().any():
        raise ValueError("Comment 03 mapping contains duplicate workbook IDs.")
    return mapping


def observed_values(ids: list[int]) -> pd.DataFrame:
    """Read the unadjusted session values from the deposited workbook."""
    workbook = pd.read_excel(ROOT / "data" / "raw" / "DB (1).xlsx", sheet_name="DB")
    columns = {
        "AMRAP": ("RPE_AM2", "mmol_AM2_Post"),
        "FT": ("RPE_FT", "mmol_FT_Post"),
        "EMOM": ("RPE_EM", "mmol_EM_Post"),
    }
    rows = []
    for workout, (rpe_col, lactate_col) in columns.items():
        row = workbook[["ID", rpe_col, lactate_col]].rename(
            columns={"ID": "id", rpe_col: "observed_rpe", lactate_col: "observed_lactate"}
        )
        row["workout"] = workout
        rows.append(row)
    out = pd.concat(rows, ignore_index=True)
    out["id"] = out["id"].astype(int)
    out = out[out.id.isin(ids)].copy()
    if out.shape[0] != len(ids) * 3:
        raise ValueError("Workbook does not contain all 25 x 3 complete-case sessions.")
    if out[["observed_rpe", "observed_lactate"]].isna().any().any():
        raise ValueError("Observed RPE/lactate values contain missing values.")
    return out


def plot_participant_predictions(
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
    # The original figure used three closely spaced workout lanes.  A modest
    # within-lane offset for observed diamonds keeps symbols distinct without
    # changing their numerical x positions or the participant order.
    workouts = [
        ("AMRAP", house.BLUE, "o", -0.30),
        ("FT", house.VERMILLION, "s", 0.00),
        ("EMOM", house.GREEN, "^", 0.30),
    ]
    id_to_y = {participant: i for i, participant in enumerate(order)}
    for workout, color, marker, offset in workouts:
        d = data[data.workout.eq(workout)].copy()
        d["id"] = d["id"].astype(int)
        d["y"] = d.id.map(id_to_y).astype(float) + offset
        d = d.sort_values("y")
        x = d[median_col].to_numpy(float)
        ax.errorbar(
            x,
            d.y.to_numpy(float),
            xerr=[x - d[low_col].to_numpy(float), d[high_col].to_numpy(float) - x],
            fmt=marker,
            color=color,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.50,
            markersize=4.35,
            elinewidth=1.0,
            capsize=1.8,
            capthick=0.9,
            linewidth=0,
            label=workout,
            zorder=3,
        )
        o = observed[observed.workout.eq(workout)].copy()
        o["id"] = o["id"].astype(int)
        # Keep the observed marker on its workout's interval line, with only a
        # small vertical displacement to prevent it covering the posterior mark.
        o["y"] = o.id.map(id_to_y).astype(float) + offset + 0.085
        o = o.sort_values("y")
        ax.scatter(
            o[observed_col].to_numpy(float),
            o.y.to_numpy(float),
            marker="D",
            s=15,
            facecolors="white",
            edgecolors=color,
            linewidths=0.75,
            alpha=0.80,
            zorder=4,
            label="_nolegend_",
        )
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.78, len(order) - 0.22)
    ax.invert_yaxis()
    ax.set_yticks([id_to_y[value] for value in order])
    ax.set_yticklabels([str(value) for value in order])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def make_fig2() -> None:
    mapping = participant_mapping()
    id_to_display = dict(zip(mapping.workbook_id, mapping.display_index))
    rpe = pd.read_csv(RELAXED / "tables" / "individual_rpe_predictions_relaxed.csv")
    lactate = pd.read_csv(RELAXED / "tables" / "individual_lactate_predictions_relaxed.csv")
    order = (
        rpe[rpe.workout.eq("AMRAP")]
        .sort_values("expected_rpe_median", ascending=False)
        .id.astype(int)
        .tolist()
    )
    if set(order) != set(mapping.workbook_id):
        raise ValueError("Figure 2 prediction IDs do not match the 25-person mapping.")
    observed = observed_values(order)
    observed.to_csv(OUT / "Fig2_observed_session_values.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(house.W_DOUBLE, 8.30), sharey=True)
    plot_participant_predictions(
        axes[0], rpe, observed, order,
        median_col="expected_rpe_median",
        low_col="expected_rpe_q025",
        high_col="expected_rpe_q975",
        observed_col="observed_rpe",
        xlabel="Posterior expected RPE (CR-10)",
        title="Expected RPE",
        xlim=(4.6, 10.4),
    )
    plot_participant_predictions(
        axes[1], lactate, observed, order,
        median_col="conditional_median_mmol_median",
        low_col="conditional_median_mmol_q025",
        high_col="conditional_median_mmol_q975",
        observed_col="observed_lactate",
        xlabel="Conditional median post-workout lactate (mmol/L)",
        title="Post-workout lactate",
        xlim=(4.2, 21.5),
    )
    display_order = [id_to_display[i] for i in order]
    for ax in axes:
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels([str(v) for v in display_order])
        ax.set_ylabel("Participant ID (ordered by AMRAP expected RPE)")
    axes[1].tick_params(axis="y", left=True, labelleft=True)

    handles = [
        Line2D([0], [0], marker="o", color=house.BLUE, markerfacecolor=house.BLUE,
               markeredgecolor="white", linewidth=0, markersize=4.7, label="AMRAP"),
        Line2D([0], [0], marker="s", color=house.VERMILLION, markerfacecolor=house.VERMILLION,
               markeredgecolor="white", linewidth=0, markersize=4.7, label="FT"),
        Line2D([0], [0], marker="^", color=house.GREEN, markerfacecolor=house.GREEN,
               markeredgecolor="white", linewidth=0, markersize=4.7, label="EMOM"),
        Line2D([0, 1], [0, 0], marker="o", color=house.INK, markerfacecolor=house.INK,
               markeredgecolor="white", linewidth=1.0, markersize=4.7,
               label="Posterior median and 95% CrI"),
        Line2D([0], [0], marker="D", color=house.INK, markerfacecolor="white",
               markeredgecolor=house.INK, linewidth=0, markersize=4.1,
               label="Observed session value"),
    ]
    fig.legend(
        handles, [h.get_label() for h in handles], loc="lower center",
        bbox_to_anchor=(0.5, 0.025), ncol=3,
        handletextpad=0.55, columnspacing=1.7,
    )
    house.add_panel_label(axes[0], "A", x=-0.13, y=1.055)
    house.add_panel_label(axes[1], "B", x=-0.13, y=1.055)
    fig.subplots_adjust(left=0.115, right=0.975, top=house.PLOT_TOP,
                        bottom=0.150, wspace=0.42)
    house.save_figure(fig, "Fig2_participant_level_predictions_comment09")


def figure3_prior_data() -> pd.DataFrame:
    rows = [
        ["RPE", "Calibrated", 0.0556092425, 0.2972285, 0.51817795],
        ["RPE", "Relaxed (primary)", 0.106549825, 0.370808, 0.604943625],
        ["RPE", "Original", 0.11462075, 0.3853415, 0.62643065],
        ["RPE", "Very wide", 0.278128275, 0.545123, 0.749994975],
        ["Lactate", "Calibrated", 0.207537025, 0.463326, 0.675216675],
        ["Lactate", "Relaxed (primary)", 0.211354925, 0.4948415, 0.712025575],
        ["Lactate", "Original", 0.2241629, 0.491558, 0.7062349],
    ]
    wide = pd.read_csv(TABLES / "lactate_very_wide_posterior.csv").iloc[0]
    rows.append(["Lactate", "Very wide", float(wide.vpc_q025),
                 float(wide.vpc_median), float(wide.vpc_q975)])
    return pd.DataFrame(rows, columns=["outcome", "label", "q025", "median", "q975"])


def plot_prior_panel(ax: plt.Axes, data: pd.DataFrame, outcome: str, color: str) -> None:
    d = data[data.outcome.eq(outcome)].reset_index(drop=True)
    y = np.arange(len(d))
    x = d["median"].to_numpy(float)
    marker = "o" if outcome == "RPE" else "s"
    ax.errorbar(
        x, y,
        xerr=[x - d.q025.to_numpy(float), d.q975.to_numpy(float) - x],
        fmt=marker, color=color, markerfacecolor=color, markeredgecolor="white",
        markeredgewidth=0.55, markersize=4.6, elinewidth=1.2,
        capsize=2.4, capthick=1.0, linewidth=0, zorder=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(d.label)
    ax.get_yticklabels()[1].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xticks(np.arange(0, 0.81, 0.2))
    ax.set_xlabel("Variance partition coefficient")
    ax.set_title(f"{outcome}: prior sensitivity")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def plot_loo_panel(ax: plt.Axes, table: pd.DataFrame, outcome: str,
                   color: str, full: dict[str, float]) -> None:
    d = table[table.outcome.eq(outcome)].sort_values("display_index").reset_index(drop=True)
    if d.shape[0] != 25 or d.display_index.astype(int).tolist() != list(range(1, 26)):
        raise ValueError(f"{outcome} LOPO rows do not contain display indices 1--25.")
    y = np.arange(len(d))
    x = d.vpc_median.to_numpy(float)
    marker = "o" if outcome == "RPE" else "s"
    ax.axvspan(full["q025"], full["q975"], color=color, alpha=0.075,
               linewidth=0, zorder=0)
    ax.axvline(full["median"], color=house.INK, linewidth=1.0,
               linestyle=(0, (4, 3)), zorder=1)
    ax.errorbar(
        x, y,
        xerr=[x - d.vpc_q025.to_numpy(float), d.vpc_q975.to_numpy(float) - x],
        fmt=marker, color=color, markerfacecolor=color, markeredgecolor="white",
        markeredgewidth=0.4, markersize=3.25, elinewidth=0.85,
        capsize=1.4, capthick=0.75, linewidth=0, zorder=3,
    )
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xticks(np.arange(0, 0.81, 0.2))
    ax.set_yticks(y)
    ax.set_yticklabels(np.arange(1, 26).astype(str))
    ax.set_ylabel("Omitted participant (plot index)")
    ax.set_xlabel("VPC after participant omission")
    ax.set_title(f"{outcome}: leave-one-participant-out")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def make_fig3() -> None:
    mapping = participant_mapping()
    loo = pd.read_csv(TABLES / "relaxed_lopo_enhanced.csv")
    # The enhanced table contains the same estimates for both outcomes and the
    # verified display mapping used in the manuscript.
    if not set(["display_index", "workbook_id"]).issubset(loo.columns):
        loo = loo.merge(mapping, left_on="omitted_id", right_on="workbook_id", how="left")
    else:
        loo["display_index"] = loo["display_index"].astype(int)
    prior = figure3_prior_data()
    full = {
        "RPE": {"q025": 0.106549825, "median": 0.370808, "q975": 0.604943625},
        "Lactate": {"q025": 0.211354925, "median": 0.4948415, "q975": 0.712025575},
    }
    fig = plt.figure(figsize=(house.W_DOUBLE, 8.55))
    grid = fig.add_gridspec(
        2, 2, height_ratios=[1.0, 2.65], left=0.125, right=0.975,
        top=house.PLOT_TOP, bottom=0.135, hspace=0.62, wspace=0.44,
    )
    axes = np.array([
        [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])],
        [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])],
    ])
    plot_prior_panel(axes[0, 0], prior, "RPE", house.BLUE)
    plot_prior_panel(axes[0, 1], prior, "Lactate", house.VERMILLION)
    plot_loo_panel(axes[1, 0], loo, "RPE", house.BLUE, full["RPE"])
    plot_loo_panel(axes[1, 1], loo, "Lactate", house.VERMILLION, full["Lactate"])
    for ax, label, y in [
        (axes[0, 0], "A", 1.075), (axes[0, 1], "B", 1.075),
        (axes[1, 0], "C", 1.045), (axes[1, 1], "D", 1.045),
    ]:
        house.add_panel_label(ax, label, x=-0.15, y=y)

    interval_handles = (
        Line2D([0], [0], marker="o", color=house.BLUE, markerfacecolor=house.BLUE,
               markeredgecolor="white", linewidth=1.0, markersize=4),
        Line2D([0], [0], marker="s", color=house.VERMILLION,
               markerfacecolor=house.VERMILLION, markeredgecolor="white",
               linewidth=1.0, markersize=4),
    )
    band_handles = (
        Patch(facecolor=house.BLUE, alpha=0.10, edgecolor="none"),
        Patch(facecolor=house.VERMILLION, alpha=0.10, edgecolor="none"),
    )
    fig.legend(
        handles=[interval_handles,
                 Line2D([0], [0], color=house.INK, linewidth=1.0,
                        linestyle=(0, (4, 3))), band_handles],
        labels=["Posterior median and 95% CrI", "Full-sample median",
                "Full-sample 95% CrI"],
        loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=3,
        handletextpad=0.55, columnspacing=1.5,
        handler_map={tuple: house.HandlerTuple(ndivide=None, pad=0.25)},
    )
    house.save_figure(fig, "Fig3_prior_sensitivity_and_loo_comment09")


def make_s2_table() -> None:
    """Assemble one machine-readable S2 table without creating S3/S4 tables."""
    power = pd.read_csv(ROOT / "revision" / "power_scaling_audit" / "tables" /
                        "S2_Table_corrected_power_scaling.csv")
    cjs = pd.read_csv(ROOT / "revision" / "power_scaling_audit" / "tables" /
                      "D_CJS_prior_and_likelihood.csv")
    power = power.assign(section="Corrected power scaling")
    cjs = cjs.assign(section="Local sensitivity D_CJS")
    power_out = power.rename(columns={"specification": "prior_specification"})
    cjs_out = cjs.rename(columns={"specification": "prior_specification"})
    columns = ["section", "outcome", "prior_specification", "analysis", "alpha",
               "parameter", "q025", "median", "q975", "component_scaled", "delta",
               "D_CJS"]
    for frame in (power_out, cjs_out):
        for col in columns:
            if col not in frame.columns:
                frame[col] = np.nan
    combined = pd.concat([power_out[columns], cjs_out[columns]], ignore_index=True)
    combined.to_csv(OUT / "S2_Table_comment09.csv", index=False)


def main() -> None:
    house.apply_house_style()
    make_fig2()
    make_fig3()
    make_s2_table()
    print(f"Saved Comment 09 figures and S2 table to {OUT}")


if __name__ == "__main__":
    main()
