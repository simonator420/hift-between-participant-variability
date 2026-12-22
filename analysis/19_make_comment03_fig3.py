#!/usr/bin/env python3
"""Updated Figure 3 for Comment 03 (relaxed-prior LOPO and lactate wide prior)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision" / "comment03_relaxed_sensitivity" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("house_figures", ROOT / "analysis" / "08_make_paper_figures.py")
house = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(house)
house.OUT = OUT


def prior_data() -> pd.DataFrame:
    rows = [
        ["RPE", "Calibrated", 0.0556092425, 0.2972285, 0.51817795],
        ["RPE", "Relaxed (primary)", 0.106549825, 0.370808, 0.604943625],
        ["RPE", "Original", 0.11462075, 0.3853415, 0.62643065],
        ["RPE", "Very wide", 0.278128275, 0.545123, 0.749994975],
        ["Lactate", "Calibrated", 0.207537025, 0.463326, 0.675216675],
        ["Lactate", "Relaxed (primary)", 0.211354925, 0.4948415, 0.712025575],
        ["Lactate", "Original", 0.2241629, 0.491558, 0.7062349],
    ]
    wide = pd.read_csv(ROOT / "revision" / "comment03_relaxed_sensitivity" / "tables" / "lactate_very_wide_posterior.csv").iloc[0]
    rows.append(["Lactate", "Very wide", float(wide.vpc_q025), float(wide.vpc_median), float(wide.vpc_q975)])
    return pd.DataFrame(rows, columns=["outcome", "label", "q025", "median", "q975"])


def prior_panel(ax, data, outcome, color):
    d = data[data.outcome.eq(outcome)].reset_index(drop=True)
    y = np.arange(len(d))
    x = d["median"].to_numpy(float)
    marker = "o" if outcome == "RPE" else "s"
    ax.errorbar(x, y, xerr=[x - d.q025, d.q975 - x], fmt=marker,
                color=color, markerfacecolor=color, markeredgecolor="white",
                markeredgewidth=0.55, markersize=4.6, elinewidth=1.2,
                capsize=2.4, capthick=1.0, linewidth=0, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(d.label)
    ax.get_yticklabels()[1].set_fontweight("bold")
    ax.invert_yaxis(); ax.set_xlim(0, 0.8); ax.set_xticks(np.arange(0, 0.81, 0.2))
    ax.set_xlabel("Variance partition coefficient")
    ax.set_title(f"{outcome}: prior sensitivity")
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)


def loo_panel(ax, table, outcome, color, full, show_labels):
    d = table[table.outcome.eq(outcome)].sort_values("omitted_id").reset_index(drop=True)
    y = np.arange(len(d)); x = d.vpc_median.to_numpy(float)
    marker = "o" if outcome == "RPE" else "s"
    ax.axvspan(full["q025"], full["q975"], color=color, alpha=0.075, linewidth=0, zorder=0)
    ax.axvline(full["median"], color=house.INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.errorbar(x, y, xerr=[x - d.vpc_q025, d.vpc_q975 - x], fmt=marker,
                color=color, markerfacecolor=color, markeredgecolor="white",
                markeredgewidth=0.4, markersize=3.25, elinewidth=0.85,
                capsize=1.4, capthick=0.75, linewidth=0, zorder=3)
    ax.set_ylim(-0.7, len(d) - 0.3); ax.invert_yaxis(); ax.set_xlim(0, 0.8)
    ax.set_xticks(np.arange(0, 0.81, 0.2)); ax.set_yticks(y)
    if show_labels:
        ax.set_yticklabels(np.arange(1, len(d) + 1).astype(str))
        ax.set_ylabel("Omitted participant (plot index)")
    else:
        ax.set_yticklabels([]); ax.tick_params(axis="y", left=False)
    ax.set_xlabel("VPC after participant omission")
    ax.set_title(f"{outcome}: leave-one-participant-out")
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)


def main():
    house.apply_house_style()
    prior = prior_data()
    loo = pd.read_csv(ROOT / "outputs" / "relaxed_outputs" / "loo" / "relaxed_leave_one_participant_out_vpc.csv")
    expected = sorted(pd.read_csv(ROOT / "data" / "derived" / "hift_long_complete_case.csv").id.astype(int).unique())
    assert sorted(loo.loc[loo.outcome.eq("RPE"), "omitted_id"].astype(int)) == expected
    assert sorted(loo.loc[loo.outcome.eq("Lactate"), "omitted_id"].astype(int)) == expected
    full = {
        "RPE": {"q025": 0.106549825, "median": 0.370808, "q975": 0.604943625},
        "Lactate": {"q025": 0.211354925, "median": 0.4948415, "q975": 0.712025575},
    }
    fig = plt.figure(figsize=(house.W_DOUBLE, 8.55))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 2.65], left=0.125,
                            right=0.975, top=house.PLOT_TOP, bottom=0.135,
                            hspace=0.62, wspace=0.44)
    axes = np.array([[fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])],
                     [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]])
    prior_panel(axes[0, 0], prior, "RPE", house.BLUE)
    prior_panel(axes[0, 1], prior, "Lactate", house.VERMILLION)
    loo_panel(axes[1, 0], loo, "RPE", house.BLUE, full["RPE"], True)
    loo_panel(axes[1, 1], loo, "Lactate", house.VERMILLION, full["Lactate"], True)
    for ax, label, y in [(axes[0, 0], "A", 1.075), (axes[0, 1], "B", 1.075),
                          (axes[1, 0], "C", 1.045), (axes[1, 1], "D", 1.045)]:
        house.add_panel_label(ax, label, x=-0.15, y=y)
    interval_handles = (Line2D([0], [0], marker="o", color=house.BLUE, markerfacecolor=house.BLUE,
                               markeredgecolor="white", linewidth=1.0, markersize=4),
                        Line2D([0], [0], marker="s", color=house.VERMILLION, markerfacecolor=house.VERMILLION,
                               markeredgecolor="white", linewidth=1.0, markersize=4))
    band_handles = (Patch(facecolor=house.BLUE, alpha=0.10, edgecolor="none"),
                    Patch(facecolor=house.VERMILLION, alpha=0.10, edgecolor="none"))
    fig.legend(handles=[interval_handles, Line2D([0], [0], color=house.INK, linewidth=1.0, linestyle=(0, (4, 3))), band_handles],
               labels=["Posterior median and 95% CrI", "Full-sample median", "Full-sample 95% CrI"],
               loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=3,
               handletextpad=0.55, columnspacing=1.5,
               handler_map={tuple: house.HandlerTuple(ndivide=None, pad=0.25)})
    house.save_figure(fig, "Fig3_prior_sensitivity_and_loo_comment03")
    tiff = OUT / "Fig3_prior_sensitivity_and_loo_comment03.tif"
    with house.Image.open(tiff) as image:
        rgb = image.convert("RGB")
        target_width = 4500
        target_height = round(rgb.height * target_width / rgb.width)
        rgb = rgb.resize((target_width, target_height), resample=house.Image.Resampling.LANCZOS)
    rgb.save(tiff, format="TIFF", compression="tiff_lzw", dpi=(600, 600))
    print(json.dumps({"outputs": [str(OUT / f"Fig3_prior_sensitivity_and_loo_comment03.{x}") for x in ("svg", "pdf", "png", "tif")]}, indent=2))


if __name__ == "__main__":
    main()
