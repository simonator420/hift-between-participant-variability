#!/usr/bin/env python3
"""Power-scale the priors while keeping the likelihood at full weight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, set_cmdstan_path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "prior_power_scaling"
FIT_ROOT = OUT / "fits"
MODEL_DIR = ROOT / "analysis" / "models"
POWERS = [0.50, 0.75, 1.00, 1.25, 1.50]
LEVELS = np.arange(5, 11)
SEED = 20261114


def q(x):
    z = np.quantile(np.asarray(x, dtype=float), [0.025, 0.5, 0.975])
    return {"q025": float(z[0]), "median": float(z[1]), "q975": float(z[2])}


def diagnostics(fit):
    s = fit.summary(); mv = fit.method_variables()
    return {
        "max_rhat": float(np.nanmax(np.asarray(s.R_hat, dtype=float))),
        "min_ess_bulk": float(np.nanmin(np.asarray(s.ESS_bulk, dtype=float))),
        "divergences": int(np.asarray(mv["divergent__"]).sum()),
    }


def sample(model, data, name, prior_only, quick):
    path = FIT_ROOT / name; path.mkdir(parents=True, exist_ok=True)
    iters = 500 if quick else 2000
    return model.sample(
        data=data, chains=4, parallel_chains=4,
        iter_warmup=iters, iter_sampling=iters,
        seed=SEED, adapt_delta=0.99, max_treedepth=15,
        inits=0, output_dir=str(path), show_progress=False,
    )


def common_data(d):
    ids = sorted(d.id.astype(int).unique().tolist())
    lookup = {pid: i + 1 for i, pid in enumerate(ids)}
    participant = d.id.map(lookup).to_numpy(int)
    ft = (d.workout == "FT").astype(float).to_numpy()
    emom = (d.workout == "EMOM").astype(float).to_numpy()
    work = d.work_repetitions_z.to_numpy(float)
    return ids, participant, ft, emom, work


def rpe_data(d, spec, prior_power, prior_only):
    ids, participant, ft, emom, work = common_data(d)
    lookup = {value: i + 1 for i, value in enumerate(LEVELS)}
    return {
        "N": len(d), "J": len(ids), "K": len(LEVELS), "P": 3,
        "y": d.rpe.astype(int).map(lookup).to_numpy(int),
        "participant": participant, "X": np.column_stack([ft, emom, work]),
        "beta_prior_sd": [0.75, 0.75, 0.50],
        "person_prior_sd": 1.25 if spec == "relaxed" else 0.75,
        "prior_power": prior_power, "prior_only": prior_only,
    }


def lactate_data(d, spec, prior_power, prior_only):
    ids, participant, ft, emom, work = common_data(d)
    log_pre = np.log(d.lactate_pre)
    baseline = ((log_pre - log_pre.mean()) / log_pre.std(ddof=1)).to_numpy()
    relaxed = spec == "relaxed"
    return {
        "N": len(d), "J": len(ids), "P": 4,
        "y_log": np.log(d.lactate_post).to_numpy(), "participant": participant,
        "X": np.column_stack([ft, emom, work, baseline]),
        "alpha_prior_mean": float(np.log(10)), "alpha_prior_sd": 0.50 if relaxed else 0.20,
        "beta_prior_sd": [0.40, 0.40, 0.30, 0.30] if relaxed else [0.15, 0.15, 0.10, 0.10],
        "person_prior_sd": 0.40 if relaxed else 0.15,
        "residual_prior_sd": 0.50 if relaxed else 0.20,
        "prior_power": prior_power, "prior_only": prior_only,
    }


def parameter_draws(fit, outcome):
    beta = fit.stan_variable("beta")
    if outcome == "RPE":
        return {
            "sigma_person": fit.stan_variable("sigma_person"),
            "VPC": fit.stan_variable("vpc"),
            "FT_effect": beta[:, 0], "EMOM_effect": beta[:, 1], "work_effect": beta[:, 2],
        }
    return {
        "sigma_person": fit.stan_variable("sigma_person"),
        "sigma_residual": fit.stan_variable("sigma_residual"),
        "VPC": fit.stan_variable("vpc"), "log_intercept": fit.stan_variable("alpha"),
        "FT_effect": beta[:, 0], "EMOM_effect": beta[:, 1],
        "work_effect": beta[:, 2], "baseline_effect": beta[:, 3],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    for p in [OUT / "summaries", OUT / "tables", OUT / "figures"]: p.mkdir(parents=True, exist_ok=True)
    set_cmdstan_path(str(Path.home() / ".cmdstan" / "cmdstan-2.36.0"))
    d = pd.read_csv(ROOT / "data" / "derived" / "hift_long_complete_case.csv")
    r_model = CmdStanModel(stan_file=str(MODEL_DIR / "ordinal_prior_power_scaled.stan"))
    l_model = CmdStanModel(stan_file=str(MODEL_DIR / "log_lactate_prior_power_scaled.stan"))
    rows, contraction = [], []
    for spec in ["calibrated", "relaxed"]:
        for outcome, model, data_fn in [("RPE", r_model, rpe_data), ("Lactate", l_model, lactate_data)]:
            for power in POWERS:
                base = f"{outcome.lower()}_{spec}_prior_power_{power:.2f}"
                prior_fit = sample(model, data_fn(d, spec, power, 1), base + "_prior", True, args.quick)
                post_fit = sample(model, data_fn(d, spec, power, 0), base + "_posterior", False, args.quick)
                prior_draws, post_draws = parameter_draws(prior_fit, outcome), parameter_draws(post_fit, outcome)
                for dist, fit, draws in [("prior", prior_fit, prior_draws), ("posterior", post_fit, post_draws)]:
                    for parameter, values in draws.items():
                        rows.append({
                            "outcome": outcome, "specification": spec, "prior_power": power,
                            "distribution": dist, "parameter": parameter, **q(values), **diagnostics(fit),
                        })
                for parameter in prior_draws:
                    pq, qq = q(prior_draws[parameter]), q(post_draws[parameter])
                    contraction.append({
                        "outcome": outcome, "specification": spec, "prior_power": power,
                        "parameter": parameter,
                        "prior_median": pq["median"], "posterior_median": qq["median"],
                        "prior_width": pq["q975"] - pq["q025"],
                        "posterior_width": qq["q975"] - qq["q025"],
                        "width_ratio_posterior_to_prior": (qq["q975"] - qq["q025"]) / (pq["q975"] - pq["q025"]),
                    })
    pd.DataFrame(rows).to_csv(OUT / "tables" / "prior_power_scaling_summary.csv", index=False)
    pd.DataFrame(contraction).to_csv(OUT / "tables" / "prior_power_scaling_contraction.csv", index=False)
    (OUT / "summaries" / "prior_power_scaling_results.json").write_text(json.dumps(rows, indent=2) + "\n")

    summary = pd.DataFrame(rows)
    vpc = summary[summary.parameter == "VPC"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    colors = {"calibrated": "#8F1D2C", "relaxed": "#145A7A"}
    for ax, outcome in zip(axes, ["RPE", "Lactate"]):
        for spec, color in colors.items():
            s = vpc[(vpc.outcome == outcome) & (vpc.specification == spec)]
            pri = s[s.distribution == "prior"].sort_values("prior_power")
            pos = s[s.distribution == "posterior"].sort_values("prior_power")
            ax.plot(pos.prior_power, pos["median"], marker="o", color=color, label=f"{spec.capitalize()} posterior")
            ax.fill_between(pos.prior_power, pos["q025"], pos["q975"], color=color, alpha=0.12)
            ax.plot(pri.prior_power, pri["median"], marker="x", linestyle="--", color=color, alpha=0.65, label=f"{spec.capitalize()} prior")
        ax.set_title(outcome)
        ax.set_xlabel("Prior power")
        ax.grid(axis="y", color="#E5E7EB", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("VPC (median and 95% CrI)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "prior_power_scaling_vpc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
