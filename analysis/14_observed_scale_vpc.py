#!/usr/bin/env python3
"""Observed-scale ordinal RPE VPC from complete posterior draws."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cmdstanpy import from_csv


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "derived" / "hift_long_complete_case.csv"
FIT_ROOT = ROOT / "outputs" / "power_scaling" / "fits"
OUT = ROOT / "outputs" / "observed_scale_vpc"
LEVELS = np.arange(5, 11, dtype=float)
FORMATS = ["AMRAP", "FT", "EMOM"]


def q(x):
    z = np.quantile(np.asarray(x, dtype=float), [0.025, 0.5, 0.975])
    return {"q025": float(z[0]), "median": float(z[1]), "q975": float(z[2])}


def latest_fit(name: str):
    directory = FIT_ROOT / name
    groups = {}
    for path in directory.glob("ordinal_power_scaled-*.csv"):
        match = re.search(r"-(\d{14})_(\d)\.csv$", path.name)
        if match:
            groups.setdefault(match.group(1), []).append(path)
    timestamp = max(groups)
    files = sorted(groups[timestamp], key=lambda p: int(re.search(r"_(\d)\.csv$", p.name).group(1)))
    return from_csv([str(path) for path in files]), timestamp


def probabilities(eta: np.ndarray, cutpoints: np.ndarray) -> np.ndarray:
    # Return draws x observations x categories.
    z = np.clip(cutpoints[:, :, None] - eta[:, None, :], -40, 40)
    cdf = 1.0 / (1.0 + np.exp(-z))
    probs = np.concatenate([cdf[:, 0:1, :], np.diff(cdf, axis=1), 1.0 - cdf[:, -1:, :]], axis=1)
    return probs.transpose(0, 2, 1)


def components(mu: np.ndarray, conditional_variance: np.ndarray) -> dict[str, np.ndarray]:
    # Participant-level variance is evaluated over the 25 posterior expected
    # means. The denominator is the corresponding posterior predictive variance
    # by the law of total variance. ddof=0 targets the model-implied population
    # variance rather than an unbiased finite-sample estimator.
    between = np.var(mu, axis=1, ddof=0)
    within = conditional_variance.mean(axis=1)
    total = between + within
    return {
        "between_variance": between,
        "within_variance": within,
        "total_variance": total,
        "observed_scale_vpc": between / total,
    }


def evaluate(name: str, fit, data: pd.DataFrame, specification: str):
    ids = sorted(data.id.astype(int).unique())
    index = data.id.astype(int).map({pid: i for i, pid in enumerate(ids)}).to_numpy()
    beta = fit.stan_variable("beta")
    cutpoints = fit.stan_variable("cutpoints")
    person = fit.stan_variable("person_effect")
    draws = []
    format_components = {}
    for fmt in FORMATS:
        fixed = np.zeros(len(beta)) if fmt == "AMRAP" else beta[:, 0 if fmt == "FT" else 1]
        eta = fixed[:, None] + person
        probs = probabilities(eta, cutpoints)
        mean = probs @ LEVELS
        second = probs @ (LEVELS ** 2)
        cond_var = second - mean ** 2
        result = components(mean, cond_var)
        format_components[fmt] = result
        for draw, (b, w, t, v) in enumerate(zip(result["between_variance"], result["within_variance"], result["total_variance"], result["observed_scale_vpc"])):
            draws.append({"specification": specification, "scenario": "common_work", "format": fmt, "draw": draw, "between_variance": b, "within_variance": w, "total_variance": t, "observed_scale_vpc": v})

    pooled_between = np.mean([format_components[fmt]["between_variance"] for fmt in FORMATS], axis=0)
    pooled_within = np.mean([format_components[fmt]["within_variance"] for fmt in FORMATS], axis=0)
    pooled_total = pooled_between + pooled_within
    pooled_vpc = pooled_between / pooled_total
    for draw, (b, w, t, v) in enumerate(zip(pooled_between, pooled_within, pooled_total, pooled_vpc)):
        draws.append({"specification": specification, "scenario": "common_work", "format": "Pooled across formats", "draw": draw, "between_variance": b, "within_variance": w, "total_variance": t, "observed_scale_vpc": v})

    # Optional descriptive actual-design calculation; the primary estimate is
    # the common-work result above because it does not fold observed workload
    # differences into participant-level variation.
    ft = (data.workout == "FT").astype(float).to_numpy()
    emom = (data.workout == "EMOM").astype(float).to_numpy()
    work = data.work_repetitions_z.to_numpy(float)
    eta = beta[:, 0, None] * ft + beta[:, 1, None] * emom + beta[:, 2, None] * work + person[:, index]
    probs = probabilities(eta, cutpoints)
    mean = probs @ LEVELS
    second = probs @ (LEVELS ** 2)
    cond_var = second - mean ** 2
    mean_by_person = mean.reshape(len(mean), len(ids), len(FORMATS)).mean(axis=2)
    var_by_person = cond_var.reshape(len(mean), len(ids), len(FORMATS)).mean(axis=2)
    actual = components(mean_by_person, var_by_person)
    for draw, (b, w, t, v) in enumerate(zip(actual["between_variance"], actual["within_variance"], actual["total_variance"], actual["observed_scale_vpc"])):
        draws.append({"specification": specification, "scenario": "observed_design", "format": "Pooled across formats", "draw": draw, "between_variance": b, "within_variance": w, "total_variance": t, "observed_scale_vpc": v})
    return draws


def main():
    for directory in [OUT / "tables", OUT / "summaries", OUT / "figures"]:
        directory.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA)
    rows = []
    timestamps = {}
    for specification in ["calibrated", "relaxed"]:
        fit, timestamp = latest_fit(f"rpe_{specification}_power_1.00")
        timestamps[specification] = timestamp
        rows.extend(evaluate(f"rpe_{specification}_power_1.00", fit, data, specification))
    draws = pd.DataFrame(rows)
    draws.to_csv(OUT / "tables" / "observed_scale_vpc_draws.csv", index=False)

    summary_rows = []
    for (specification, scenario, fmt), group in draws.groupby(["specification", "scenario", "format"], sort=False):
        values = q(group.observed_scale_vpc.to_numpy())
        values = {f"observed_scale_vpc_{key}": value for key, value in values.items()}
        for component in ["between_variance", "within_variance", "total_variance"]:
            values[f"{component}_median"] = float(group[component].median())
        summary_rows.append({"specification": specification, "scenario": scenario, "format": fmt, **values})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "tables" / "observed_scale_vpc_summary.csv", index=False)
    (OUT / "summaries" / "observed_scale_vpc_metadata.json").write_text(json.dumps({
        "definition": "variance of posterior expected participant means divided by total posterior predictive variance on RPE categories 5-10",
        "participant_variance_ddof": 0,
        "common_work": "work_z=0; format-specific fixed effects retained; pooled result averages between and within components across AMRAP, FT, and EMOM",
        "actual_design": "descriptive secondary calculation using observed workout and work_z; not the primary estimand",
        "fit_timestamps": timestamps,
        "n_participants": 25,
        "n_formats": 3,
    }, indent=2) + "\n")

    primary = summary[summary.scenario.eq("common_work")]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    colors = {"calibrated": "#8F1D2C", "relaxed": "#145A7A"}
    offsets = {"calibrated": -0.12, "relaxed": 0.12}
    ybase = {"AMRAP": 0, "FT": 1, "EMOM": 2, "Pooled across formats": 3}
    for _, row in primary.iterrows():
        y = ybase[row["format"]] + offsets[row["specification"]]
        ax.errorbar(row["observed_scale_vpc_median"], y,
                    xerr=[[row["observed_scale_vpc_median"] - row["observed_scale_vpc_q025"]], [row["observed_scale_vpc_q975"] - row["observed_scale_vpc_median"]]],
                    fmt="o", color=colors[row["specification"]], capsize=3, markersize=5)
    ax.set_yticks(range(4), ["AMRAP", "FT", "EMOM", "Pooled across formats"])
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Observed-scale VPC (median and 95% CrI)")
    ax.set_ylabel("Common prescribed work (work_z = 0)")
    ax.grid(axis="x", color="#E5E7EB", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([0], [0], marker="o", color=c, linestyle="", label=s.capitalize()) for s, c in colors.items()]
    ax.legend(handles=handles, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "observed_scale_vpc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
