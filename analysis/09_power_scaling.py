#!/usr/bin/env python3
"""Power-scaling sensitivity for the refined RPE and lactate models.

The script fits the relaxed specifications proposed as primary analyses and the
calibrated specifications retained as a sensitivity analysis.  The likelihood
is raised to a set of powers while the priors are held fixed.  It writes
posterior summaries, prior-to-posterior contraction tables, and density/trace
figures without modifying manuscript files.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, set_cmdstan_path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "power_scaling"
FIT_ROOT = OUT / "fits"
MODEL_DIR = Path(os.environ.get("HIFT_MODEL_DIR", str(ROOT / "analysis" / "models")))
SEED = 20261114
POWERS = [0.50, 0.75, 1.00, 1.25, 1.50]
LEVELS = np.arange(5, 11)


def q(x: np.ndarray) -> dict[str, float]:
    z = np.quantile(np.asarray(x, dtype=float), [0.025, 0.5, 0.975])
    return {"q025": float(z[0]), "median": float(z[1]), "q975": float(z[2])}


def diagnostics(fit) -> dict[str, float | int]:
    s = fit.summary()
    rh = np.asarray(s.R_hat, dtype=float)
    ess = np.asarray(s.ESS_bulk, dtype=float)
    mv = fit.method_variables()
    return {
        "max_rhat": float(np.nanmax(rh)),
        "min_ess_bulk": float(np.nanmin(ess)),
        "divergences": int(np.asarray(mv["divergent__"]).sum()),
        "max_treedepth_observed": int(np.asarray(mv["treedepth__"]).max()),
    }


def sample(model, data: dict, name: str, *, prior_only: bool, quick: bool):
    path = FIT_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    iters = 500 if quick else 2000
    warmup = 500 if quick else 2000
    return model.sample(
        data=data,
        chains=4,
        parallel_chains=4,
        iter_warmup=warmup,
        iter_sampling=iters,
        seed=SEED,
        adapt_delta=0.99,
        max_treedepth=15,
        inits=0,
        output_dir=str(path),
        show_progress=False,
    )


def common_data(d: pd.DataFrame):
    ids = sorted(d.id.astype(int).unique().tolist())
    lookup = {pid: i + 1 for i, pid in enumerate(ids)}
    participant = d.id.map(lookup).to_numpy(int)
    ft = (d.workout == "FT").astype(float).to_numpy()
    emom = (d.workout == "EMOM").astype(float).to_numpy()
    work = d.work_repetitions_z.to_numpy(float)
    return ids, participant, ft, emom, work


def rpe_data(d: pd.DataFrame, spec: str, power: float, prior_only: int) -> dict:
    ids, participant, ft, emom, work = common_data(d)
    level_lookup = {v: i + 1 for i, v in enumerate(LEVELS)}
    return {
        "N": len(d),
        "J": len(ids),
        "K": len(LEVELS),
        "P": 3,
        "y": d.rpe.astype(int).map(level_lookup).to_numpy(int),
        "participant": participant,
        "X": np.column_stack([ft, emom, work]),
        "beta_prior_sd": [0.75, 0.75, 0.50],
        "person_prior_sd": 1.25 if spec == "relaxed" else 0.75,
        "likelihood_power": power,
        "prior_only": prior_only,
    }


def lactate_data(d: pd.DataFrame, spec: str, power: float, prior_only: int) -> dict:
    ids, participant, ft, emom, work = common_data(d)
    log_pre = np.log(d.lactate_pre)
    baseline = ((log_pre - log_pre.mean()) / log_pre.std(ddof=1)).to_numpy()
    relaxed = spec == "relaxed"
    return {
        "N": len(d),
        "J": len(ids),
        "P": 4,
        "y_log": np.log(d.lactate_post).to_numpy(),
        "participant": participant,
        "X": np.column_stack([ft, emom, work, baseline]),
        "alpha_prior_mean": float(np.log(10)),
        "alpha_prior_sd": 0.50 if relaxed else 0.20,
        "beta_prior_sd": [0.40, 0.40, 0.30, 0.30] if relaxed else [0.15, 0.15, 0.10, 0.10],
        "person_prior_sd": 0.40 if relaxed else 0.15,
        "residual_prior_sd": 0.50 if relaxed else 0.20,
        "likelihood_power": power,
        "prior_only": prior_only,
    }


def parameter_draws(fit, outcome: str) -> dict[str, np.ndarray]:
    if outcome == "RPE":
        beta = fit.stan_variable("beta")
        return {
            "sigma_person": fit.stan_variable("sigma_person"),
            "VPC": fit.stan_variable("vpc"),
            "FT effect": beta[:, 0],
            "EMOM effect": beta[:, 1],
            "Work effect": beta[:, 2],
        }
    beta = fit.stan_variable("beta")
    return {
        "sigma_person": fit.stan_variable("sigma_person"),
        "sigma_residual": fit.stan_variable("sigma_residual"),
        "VPC": fit.stan_variable("vpc"),
        "log intercept": fit.stan_variable("alpha"),
        "FT effect": beta[:, 0],
        "EMOM effect": beta[:, 1],
        "Work effect": beta[:, 2],
        "Baseline effect": beta[:, 3],
    }


def summarize_fit(fit, outcome: str, spec: str, power: float, prior_only: bool) -> dict:
    draws = parameter_draws(fit, outcome)
    out: dict = {
        "outcome": outcome,
        "specification": spec,
        "likelihood_power": power,
        "prior_only": prior_only,
        "diagnostics": diagnostics(fit),
        "parameters": {name: q(values) for name, values in draws.items()},
    }
    return out


def contraction(prior_draws: dict[str, np.ndarray], posterior_draws: dict[str, np.ndarray], outcome: str, spec: str) -> list[dict]:
    rows = []
    for name, prior in prior_draws.items():
        post = posterior_draws[name]
        pq, qq = q(prior), q(post)
        prior_width = pq["q975"] - pq["q025"]
        post_width = qq["q975"] - qq["q025"]
        prior_sd = float(np.std(prior, ddof=1))
        post_sd = float(np.std(post, ddof=1))
        rows.append({
            "outcome": outcome,
            "specification": spec,
            "parameter": name,
            "prior_q025": pq["q025"], "prior_median": pq["median"], "prior_q975": pq["q975"],
            "posterior_q025": qq["q025"], "posterior_median": qq["median"], "posterior_q975": qq["q975"],
            "prior_sd": prior_sd, "posterior_sd": post_sd,
            "sd_ratio_posterior_to_prior": post_sd / prior_sd,
            "width_ratio_posterior_to_prior": post_width / prior_width,
        })
    return rows


def density(ax, x: np.ndarray, label: str, color: str):
    x = np.asarray(x, dtype=float)
    # Histogram-based density keeps the analysis independent of SciPy, whose
    # import is not needed for the model fits and can be expensive on macOS.
    hist, edges = np.histogram(x, bins=70, density=True)
    grid = (edges[:-1] + edges[1:]) / 2
    y = hist
    ax.plot(grid, y, lw=1.8, color=color, label=label)
    ax.fill_between(grid, 0, y, color=color, alpha=0.12)


def overlay_figure(prior_store: dict, posterior_store: dict, spec: str, outcome: str):
    names = list(prior_store.keys())
    ncol = 3
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.0 * nrow), squeeze=False)
    for ax, name in zip(axes.flat, names):
        density(ax, prior_store[name], "Prior", "#6B7280")
        density(ax, posterior_store[name], "Posterior (power 1.0)", "#1C5D85")
        ax.set_title(name)
        ax.grid(axis="y", color="#E5E7EB", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Prior–posterior densities · {outcome} · {spec} specification", y=1.01, fontsize=13)
    fig.tight_layout()
    path = OUT / "figures" / f"prior_posterior_{outcome.lower()}_{spec}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def power_figure(summary: pd.DataFrame, outcome: str, parameter: str, filename: str, ylabel: str):
    d = summary[summary.outcome == outcome]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for spec, color in [("calibrated", "#8F1D2C"), ("relaxed", "#145A7A")]:
        s = d[d.specification == spec].sort_values("likelihood_power")
        if s.empty:
            continue
        ax.plot(s.likelihood_power, s[f"{parameter}_median"], marker="o", lw=1.8, color=color, label=spec.capitalize())
        ax.fill_between(s.likelihood_power, s[f"{parameter}_q025"], s[f"{parameter}_q975"], color=color, alpha=0.14)
    ax.axvline(1, color="#4B5563", lw=0.9, ls="--")
    ax.set_xlabel("Likelihood power")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="500 warmup + 500 sampling iterations; not publication-ready")
    args = parser.parse_args()
    for p in [OUT / "summaries", OUT / "tables", OUT / "figures"]:
        p.mkdir(parents=True, exist_ok=True)
    set_cmdstan_path(str(Path.home() / ".cmdstan" / "cmdstan-2.36.0"))
    d = pd.read_csv(ROOT / "data" / "derived" / "hift_long_complete_case.csv")
    r_model = CmdStanModel(stan_file=str(MODEL_DIR / "ordinal_power_scaled.stan"))
    l_model = CmdStanModel(stan_file=str(MODEL_DIR / "log_lactate_power_scaled.stan"))

    all_results: list[dict] = []
    contraction_rows: list[dict] = []
    prior_store: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    posterior_at_one: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for spec in ["calibrated", "relaxed"]:
        for outcome, model, data_fn in [
            ("RPE", r_model, rpe_data),
            ("Lactate", l_model, lactate_data),
        ]:
            prior_name = f"{outcome.lower()}_{spec}_prior_power"
            prior_fit = sample(model, data_fn(d, spec, 0.0, 1), prior_name, prior_only=True, quick=args.quick)
            prior_draws = parameter_draws(prior_fit, outcome)
            prior_store[(outcome, spec)] = prior_draws
            all_results.append(summarize_fit(prior_fit, outcome, spec, 0.0, True))

            for power in POWERS:
                name = f"{outcome.lower()}_{spec}_power_{power:.2f}"
                fit = sample(model, data_fn(d, spec, power, 0), name, prior_only=False, quick=args.quick)
                post_draws = parameter_draws(fit, outcome)
                all_results.append(summarize_fit(fit, outcome, spec, power, False))
                if power == 1.0:
                    posterior_at_one[(outcome, spec)] = post_draws
                    contraction_rows.extend(contraction(prior_draws, post_draws, outcome, spec))

    (OUT / "summaries" / "power_scaling_results.json").write_text(json.dumps(all_results, indent=2) + "\n")
    (OUT / "tables" / "prior_posterior_contraction.csv").write_text(pd.DataFrame(contraction_rows).to_csv(index=False))

    rows = []
    for result in all_results:
        if result["prior_only"]:
            continue
        row = {
            "outcome": result["outcome"],
            "specification": result["specification"],
            "likelihood_power": result["likelihood_power"],
            "max_rhat": result["diagnostics"]["max_rhat"],
            "min_ess_bulk": result["diagnostics"]["min_ess_bulk"],
            "divergences": result["diagnostics"]["divergences"],
        }
        for name, values in result["parameters"].items():
            key = name.lower().replace(" ", "_")
            row[f"{key}_q025"] = values["q025"]
            row[f"{key}_median"] = values["median"]
            row[f"{key}_q975"] = values["q975"]
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "tables" / "power_scaling_summary.csv", index=False)

    for outcome in ["RPE", "Lactate"]:
        for spec in ["calibrated", "relaxed"]:
            overlay_figure(prior_store[(outcome, spec)], posterior_at_one[(outcome, spec)], spec, outcome)

    power_figure(summary, "RPE", "vpc", "power_scaling_rpe_vpc.png", "VPC")
    power_figure(summary, "Lactate", "vpc", "power_scaling_lactate_vpc.png", "VPC")
    power_figure(summary, "RPE", "sigma_person", "power_scaling_rpe_sigma.png", "Participant SD (latent logistic scale)")
    power_figure(summary, "Lactate", "sigma_person", "power_scaling_lactate_sigma.png", "Participant SD (log mmol/L)")

    print(summary.to_string(index=False))
    print("\nWrote", OUT)


if __name__ == "__main__":
    main()
