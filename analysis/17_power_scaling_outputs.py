#!/usr/bin/env python3
"""Create comparison tables and figures for the corrected power-scaling audit."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cmdstanpy import from_csv


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision" / "power_scaling_audit"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
SUMMARIES = OUT / "summaries"
COLORS = {0.50: "#8C2D04", 0.75: "#D95F0E", 1.00: "#1F4E79", 1.25: "#31A354", 1.50: "#006D2C"}


def smooth_histogram_density(draws: np.ndarray, lower=0.0, upper=0.9, bins=120):
    """Dependency-free density display based on a smoothed fine histogram."""
    density, edges = np.histogram(draws, bins=bins, range=(lower, upper), density=True)
    radius = 8
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / 2.2) ** 2)
    kernel /= kernel.sum()
    density = np.convolve(density, kernel, mode="same")
    grid = (edges[:-1] + edges[1:]) / 2
    return grid, density


def fit_module():
    path = ROOT / "analysis" / "15_corrected_power_scaling.py"
    spec = importlib.util.spec_from_file_location("corrected_power_scaling", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_fit(fit_name: str):
    manifest = OUT / "fits" / fit_name / "csv_manifest.json"
    return from_csv(json.loads(manifest.read_text())["csv_files"])


def save_figure(fig, stem: str):
    for suffix in ("png", "pdf", "svg"):
        kwargs = {"dpi": 300} if suffix == "png" else {}
        fig.savefig(FIGURES / f"{stem}.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def original_prior_long() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "outputs" / "prior_power_scaling" / "tables" / "prior_power_scaling_summary.csv")
    d = d[d.distribution == "posterior"].copy()
    d = d.rename(columns={"prior_power": "alpha"})
    d["parameter"] = d.parameter.replace(
        {"sigma_person": "participant_SD", "sigma_residual": "residual_SD"}
    )
    return d[["outcome", "specification", "alpha", "parameter", "q025", "median", "q975"]]


def original_likelihood_long() -> pd.DataFrame:
    wide = pd.read_csv(ROOT / "outputs" / "power_scaling" / "tables" / "power_scaling_summary.csv")
    parameter_map = {
        "vpc": "VPC",
        "sigma_person": "participant_SD",
        "sigma_residual": "residual_SD",
        "log_intercept": "log_intercept",
        "ft_effect": "FT_effect",
        "emom_effect": "EMOM_effect",
        "work_effect": "work_effect",
        "baseline_effect": "baseline_effect",
    }
    rows = []
    for _, row in wide.iterrows():
        for old, new in parameter_map.items():
            if f"{old}_median" in wide.columns and pd.notna(row.get(f"{old}_median")):
                rows.append(
                    {
                        "outcome": row.outcome,
                        "specification": row.specification,
                        "alpha": row.likelihood_power,
                        "parameter": new,
                        "q025": row[f"{old}_q025"],
                        "median": row[f"{old}_median"],
                        "q975": row[f"{old}_q975"],
                    }
                )
    return pd.DataFrame(rows)


def comparison_tables(new: pd.DataFrame):
    for component, original, analysis in (
        ("prior", original_prior_long(), "prior_power_posterior"),
        ("likelihood", original_likelihood_long(), "likelihood_power_posterior"),
    ):
        corrected = new[new.analysis == analysis][
            ["outcome", "specification", "alpha", "parameter", "q025", "median", "q975"]
        ]
        merged = original.merge(
            corrected,
            on=["outcome", "specification", "alpha", "parameter"],
            how="outer",
            suffixes=("_original", "_corrected"),
        )
        for q in ("q025", "median", "q975"):
            merged[f"{q}_difference_corrected_minus_original"] = (
                merged[f"{q}_corrected"] - merged[f"{q}_original"]
            )
        merged.to_csv(TABLES / f"original_vs_corrected_{component}_power_scaling.csv", index=False)


def plot_original_corrected_vpc(new: pd.DataFrame):
    old = original_prior_long()
    new = new[(new.analysis == "prior_power_posterior") & (new.parameter == "VPC")]
    old = old[old.parameter == "VPC"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), sharex=True, sharey=True)
    for ax, outcome, specification in zip(
        axes.flat,
        ("RPE", "RPE", "Lactate", "Lactate"),
        ("calibrated", "relaxed", "calibrated", "relaxed"),
    ):
        o = old[(old.outcome == outcome) & (old.specification == specification)].sort_values("alpha")
        c = new[(new.outcome == outcome) & (new.specification == specification)].sort_values("alpha")
        ax.plot(o.alpha, o["median"], "o--", color="#A63603", lw=1.7, label="Original implementation")
        ax.fill_between(o.alpha, o.q025, o.q975, color="#A63603", alpha=0.10)
        ax.plot(c.alpha, c["median"], "o-", color="#1F4E79", lw=2.0, label="Corrected implementation")
        ax.fill_between(c.alpha, c.q025, c.q975, color="#1F4E79", alpha=0.14)
        ax.axvline(1.0, color="#777777", ls=":", lw=1)
        ax.set_title(f"{outcome} - {specification}", fontweight="bold")
        ax.grid(axis="y", color="#E6E6E6", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1, :]:
        ax.set_xlabel("Prior power alpha")
    for ax in axes[:, 0]:
        ax.set_ylabel("VPC posterior median and 95% CrI")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle("Original and corrected prior power-scaling", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_figure(fig, "original_vs_corrected_prior_power_vpc")


def plot_vpc_distributions():
    module = fit_module()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4))
    for ax, outcome, specification in zip(
        axes.flat,
        ("RPE", "RPE", "Lactate", "Lactate"),
        ("calibrated", "relaxed", "calibrated", "relaxed"),
    ):
        for alpha, color in COLORS.items():
            name = f"{outcome.lower()}_{specification}_prior_posterior_alpha_{alpha:.2f}"
            draws = module.parameter_draws(load_fit(name), outcome)["VPC"]
            grid, density = smooth_histogram_density(draws)
            ax.plot(grid, density, color=color, lw=1.7, label=f"alpha = {alpha:.2f}")
        ax.set_title(f"{outcome} - {specification}", fontweight="bold")
        ax.set_xlabel("VPC")
        ax.set_ylabel("Posterior density")
        ax.set_xlim(0, 0.9)
        ax.grid(axis="y", color="#E6E6E6", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Corrected prior-powered posterior distributions", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_figure(fig, "corrected_prior_power_posterior_vpc_distributions")


def plot_dcjs():
    d = pd.read_csv(TABLES / "D_CJS_prior_and_likelihood.csv")
    keep = {
        "RPE": ["VPC", "participant_SD", "FT_effect", "EMOM_effect", "work_effect"],
        "Lactate": [
            "VPC", "participant_SD", "residual_SD", "log_intercept",
            "FT_effect", "EMOM_effect", "work_effect", "baseline_effect",
        ],
    }
    labels = {
        "participant_SD": "Participant SD", "residual_SD": "Residual SD",
        "log_intercept": "Log intercept", "FT_effect": "FT", "EMOM_effect": "EMOM",
        "work_effect": "Work", "baseline_effect": "Baseline", "VPC": "VPC",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0))
    for ax, outcome, specification in zip(
        axes.flat,
        ("RPE", "RPE", "Lactate", "Lactate"),
        ("calibrated", "relaxed", "calibrated", "relaxed"),
    ):
        s = d[(d.outcome == outcome) & (d.specification == specification) & d.parameter.isin(keep[outcome])]
        pivot = s.pivot(index="parameter", columns="component_scaled", values="D_CJS").reindex(keep[outcome])
        y = np.arange(len(pivot))
        ax.barh(y - 0.18, pivot["prior"], height=0.34, color="#1F4E79", label="Prior")
        ax.barh(y + 0.18, pivot["likelihood"], height=0.34, color="#D95F0E", label="Likelihood")
        ax.axvline(0.05, color="#555555", ls="--", lw=1, label="0.05 reference")
        ax.set_yticks(y, [labels[x] for x in pivot.index])
        ax.invert_yaxis()
        ax.set_xlabel("D_CJS")
        ax.set_title(f"{outcome} - {specification}", fontweight="bold")
        ax.grid(axis="x", color="#E6E6E6", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Local prior and likelihood sensitivity", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_figure(fig, "D_CJS_principal_parameters")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    new = pd.read_csv(TABLES / "corrected_power_scaling_all_parameters.csv")
    comparison_tables(new)
    plot_original_corrected_vpc(new)
    plot_vpc_distributions()
    plot_dcjs()

    diagnostics = pd.read_csv(TABLES / "mcmc_diagnostics.csv")
    cjs = pd.read_csv(TABLES / "D_CJS_prior_and_likelihood.csv")
    summary = {
        "number_of_unique_fits": int(len(diagnostics)),
        "max_rhat": float(diagnostics.max_rhat.max()),
        "minimum_bulk_ess": float(diagnostics.min_ess_bulk.min()),
        "minimum_tail_ess": float(diagnostics.min_ess_tail.min()),
        "total_divergences": int(diagnostics.divergences.sum()),
        "total_treedepth_hits": int(diagnostics.treedepth_hits.sum()),
        "minimum_ebfmi": float(diagnostics.min_ebfmi.min()),
        "local_psis_pareto_k_max": float(cjs[["pareto_k_lower", "pareto_k_upper"]].max().max()),
    }
    (SUMMARIES / "audit_results_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
