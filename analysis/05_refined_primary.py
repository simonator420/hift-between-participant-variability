#!/usr/bin/env python3
"""Physiologically calibrated priors, individual predictions, and targeted PPCs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, set_cmdstan_path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "refined"
FIT_ROOT = Path(os.environ.get("HIFT_FIT_ROOT", str(OUT / "fits")))
MODEL_DIR = Path(os.environ.get("HIFT_MODEL_DIR", str(ROOT / "analysis" / "models")))
SEED = 20260926
LEVELS = np.arange(5, 11)
WORKOUTS = ["AMRAP", "FT", "EMOM"]


def q(x: np.ndarray) -> dict[str, float]:
    z = np.quantile(x, [0.025, 0.5, 0.975])
    return {"q025": float(z[0]), "median": float(z[1]), "q975": float(z[2])}


def probs(eta: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    # eta: draws, cuts: draws x (K-1)
    cum = 1 / (1 + np.exp(-(cuts - eta[:, None])))
    return np.column_stack([cum[:, 0], np.diff(cum, axis=1), 1 - cum[:, -1]])


def common_data(d: pd.DataFrame):
    ids = sorted(d.id.astype(int).unique().tolist())
    idx = {pid: i + 1 for i, pid in enumerate(ids)}
    participant = d.id.map(idx).to_numpy(int)
    ft = (d.workout == "FT").astype(float).to_numpy()
    emom = (d.workout == "EMOM").astype(float).to_numpy()
    work = d.work_repetitions_z.to_numpy(float)
    return ids, participant, ft, emom, work


def diagnostics(fit) -> dict:
    s = fit.summary()
    mv = fit.method_variables()
    return {
        "max_rhat": float(s.R_hat.max()), "min_ess_bulk": float(s.ESS_bulk.min()),
        "min_ess_tail": float(s.ESS_tail.min()),
        "divergences": int(np.asarray(mv["divergent__"]).sum()),
        "max_treedepth_observed": int(np.asarray(mv["treedepth__"]).max()),
    }


def sample(model, data: dict, name: str, prior: bool = False):
    path = FIT_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return model.sample(
        data=data, chains=4, parallel_chains=4,
        iter_warmup=1000 if prior else 2000,
        iter_sampling=1000 if prior else 2000,
        seed=SEED, adapt_delta=0.99, max_treedepth=15,
        inits=0, output_dir=str(path), show_progress=False,
    )


def rpe_data(d: pd.DataFrame, person_sd: float, prior_only: int) -> dict:
    ids, participant, ft, emom, work = common_data(d)
    lookup = {v: i + 1 for i, v in enumerate(LEVELS)}
    return {
        "N": len(d), "J": len(ids), "K": len(LEVELS), "P": 3,
        "y": d.rpe.astype(int).map(lookup).to_numpy(int),
        "participant": participant, "X": np.column_stack([ft, emom, work]),
        "beta_prior_sd": [0.75, 0.75, 0.50],
        "person_prior_sd": person_sd, "prior_only": prior_only,
    }


def lactate_data(d: pd.DataFrame, relaxed: bool, prior_only: int) -> dict:
    ids, participant, ft, emom, work = common_data(d)
    log_pre = np.log(d.lactate_pre)
    baseline = ((log_pre - log_pre.mean()) / log_pre.std(ddof=1)).to_numpy()
    return {
        "N": len(d), "J": len(ids), "P": 4,
        "y_log": np.log(d.lactate_post).to_numpy(), "participant": participant,
        "X": np.column_stack([ft, emom, work, baseline]),
        "alpha_prior_mean": float(np.log(10)),
        "alpha_prior_sd": 0.50 if relaxed else 0.20,
        "beta_prior_sd": [0.40, 0.40, 0.30, 0.30] if relaxed else [0.15, 0.15, 0.10, 0.10],
        "person_prior_sd": 0.40 if relaxed else 0.15,
        "residual_prior_sd": 0.50 if relaxed else 0.20,
        "prior_only": prior_only,
    }


def summarize_rpe(fit, name: str) -> dict:
    beta = fit.stan_variable("beta")
    return {
        "model": name, "sigma_person": q(fit.stan_variable("sigma_person")),
        "vpc": q(fit.stan_variable("vpc")), "diagnostics": diagnostics(fit),
        "coefficients": {
            label: q(beta[:, i]) for i, label in enumerate(["workout_FT", "workout_EMOM", "work_z"])
        },
    }


def summarize_lactate(fit, name: str) -> dict:
    beta = fit.stan_variable("beta")
    return {
        "model": name, "sigma_person_log_mmol": q(fit.stan_variable("sigma_person")),
        "sigma_residual_log_mmol": q(fit.stan_variable("sigma_residual")),
        "vpc": q(fit.stan_variable("vpc")), "diagnostics": diagnostics(fit),
        "alpha": q(fit.stan_variable("alpha")),
        "coefficients": {
            label: q(beta[:, i]) for i, label in enumerate(["workout_FT", "workout_EMOM", "work_z", "baseline_z"])
        },
    }


def prior_checks(rpe_fit, lac_fit, d: pd.DataFrame) -> dict:
    ry = rpe_fit.stan_variable("y_rep").astype(int)
    ly = lac_fit.stan_variable("y_rep_mmol")
    cuts = rpe_fit.stan_variable("cutpoints")
    sig = rpe_fit.stan_variable("sigma_person")
    low = probs(-sig, cuts) @ LEVELS
    high = probs(sig, cuts) @ LEVELS
    return {
        "rpe": {
            "replicated_mean": q(LEVELS[ry - 1].mean(axis=1)),
            "expected_difference_plus_vs_minus_one_person_sd": q(high - low),
            "probability_any_category": {
                str(level): float(np.mean(np.any(ry == i + 1, axis=1)))
                for i, level in enumerate(LEVELS)
            },
        },
        "lactate": {
            "replicated_geometric_mean_mmol": q(np.exp(np.log(ly).mean(axis=1))),
            "replicated_max_mmol": q(ly.max(axis=1)),
            "replicated_min_mmol": q(ly.min(axis=1)),
            "share_of_values_between_0_5_and_30_mmol": q(((ly >= 0.5) & (ly <= 30)).mean(axis=1)),
            "share_of_values_above_30_mmol": q((ly > 30).mean(axis=1)),
        },
        "physiological_reference": {
            "typical_postexercise_range_mmol": "approximately 5–15",
            "broad_plausibility_envelope_mmol": "0.5–30",
            "rationale": "The envelope deliberately exceeds typical HIFT values and includes unusual high-intensity observations near 20–26 mmol/L.",
        },
    }


def individual_predictions(rpe_fit, lac_fit, d: pd.DataFrame) -> dict:
    ids = sorted(d.id.astype(int).unique().tolist())
    r_beta = rpe_fit.stan_variable("beta")
    cuts = rpe_fit.stan_variable("cutpoints")
    r_u = rpe_fit.stan_variable("person_effect")
    l_alpha = lac_fit.stan_variable("alpha")
    l_beta = lac_fit.stan_variable("beta")
    l_u = lac_fit.stan_variable("person_effect")
    l_resid = lac_fit.stan_variable("sigma_residual")
    rng = np.random.default_rng(SEED)
    r_rows, l_rows = [], []
    for j, workout in enumerate(WORKOUTS):
        r_fixed = np.zeros(len(r_beta)) if workout == "AMRAP" else r_beta[:, j - 1]
        l_fixed = l_alpha.copy() if workout == "AMRAP" else l_alpha + l_beta[:, j - 1]
        for k, pid in enumerate(ids):
            pr = probs(r_fixed + r_u[:, k], cuts)
            expected = pr @ LEVELS
            rrow = {"id": pid, "workout": workout, **{f"expected_rpe_{a}": b for a, b in q(expected).items()}}
            for ci, level in enumerate(LEVELS):
                pq = q(pr[:, ci])
                for key, val in pq.items(): rrow[f"p_rpe_{level}_{key}"] = val
            r_rows.append(rrow)

            mu = l_fixed + l_u[:, k]
            median = np.exp(mu)
            arithmetic_mean = np.exp(mu + 0.5 * l_resid**2)
            future = np.exp(rng.normal(mu, l_resid))
            l_rows.append({
                "id": pid, "workout": workout,
                **{f"conditional_median_mmol_{a}": b for a, b in q(median).items()},
                **{f"conditional_mean_mmol_{a}": b for a, b in q(arithmetic_mean).items()},
                **{f"future_session_mmol_{a}": b for a, b in q(future).items()},
            })
    r_df, l_df = pd.DataFrame(r_rows), pd.DataFrame(l_rows)
    r_df.to_csv(OUT / "tables" / "individual_rpe_predictions.csv", index=False)
    l_df.to_csv(OUT / "tables" / "individual_lactate_predictions.csv", index=False)

    r_sigma = rpe_fit.stan_variable("sigma_person")
    l_sigma = lac_fit.stan_variable("sigma_person")
    hypothetical = {}
    for j, workout in enumerate(WORKOUTS):
        r_fixed = np.zeros(len(r_beta)) if workout == "AMRAP" else r_beta[:, j - 1]
        r_low = probs(r_fixed - r_sigma, cuts) @ LEVELS
        r_high = probs(r_fixed + r_sigma, cuts) @ LEVELS
        l_fixed = l_alpha.copy() if workout == "AMRAP" else l_alpha + l_beta[:, j - 1]
        l_low, l_high = np.exp(l_fixed - l_sigma), np.exp(l_fixed + l_sigma)
        hypothetical[workout] = {
            "rpe_expected_low_minus_one_sd": q(r_low),
            "rpe_expected_high_plus_one_sd": q(r_high),
            "rpe_expected_difference": q(r_high - r_low),
            "lactate_median_low_minus_one_sd": q(l_low),
            "lactate_median_high_plus_one_sd": q(l_high),
            "lactate_high_to_low_ratio": q(l_high / l_low),
        }
    return {"hypothetical_participants": hypothetical}


def posterior_predictive(rpe_fit, lac_fit, d: pd.DataFrame) -> dict:
    ry = rpe_fit.stan_variable("y_rep").astype(int)
    ly = lac_fit.stan_variable("y_rep_mmol")
    result = {"rpe_by_workout": {}, "lactate_by_workout": {}}
    for workout in WORKOUTS:
        mask = (d.workout == workout).to_numpy()
        result["rpe_by_workout"][workout] = {
            str(level): {
                "observed": int((d.loc[mask, "rpe"] == level).sum()),
                "replicated_count": q((ry[:, mask] == i + 1).sum(axis=1)),
            } for i, level in enumerate(LEVELS)
        }
        obs = d.loc[mask, "lactate_post"].to_numpy()
        rep = ly[:, mask]
        result["lactate_by_workout"][workout] = {
            "observed_mean": float(obs.mean()), "replicated_mean": q(rep.mean(axis=1)),
            "observed_sd": float(obs.std(ddof=1)), "replicated_sd": q(rep.std(axis=1, ddof=1)),
            "observed_min": float(obs.min()), "replicated_min": q(rep.min(axis=1)),
            "observed_max": float(obs.max()), "replicated_max": q(rep.max(axis=1)),
        }
    obs_rpe_between = d.groupby("id").rpe.mean().std(ddof=1)
    obs_lac_between = d.groupby("id").lactate_post.mean().std(ddof=1)
    rmat = ry.reshape(ry.shape[0], len(d.id.unique()), 3)
    lmat = ly.reshape(ly.shape[0], len(d.id.unique()), 3)
    result["between_participant"] = {
        "rpe_sd_of_participant_means_observed": float(obs_rpe_between),
        "rpe_sd_of_participant_means_replicated": q(LEVELS[rmat - 1].mean(axis=2).std(axis=1, ddof=1)),
        "lactate_sd_of_participant_means_observed": float(obs_lac_between),
        "lactate_sd_of_participant_means_replicated": q(lmat.mean(axis=2).std(axis=1, ddof=1)),
    }
    return result


def prediction_figure() -> None:
    r = pd.read_csv(OUT / "tables" / "individual_rpe_predictions.csv")
    l = pd.read_csv(OUT / "tables" / "individual_lactate_predictions.csv")
    r = r[r.workout == "AMRAP"].sort_values("expected_rpe_median").reset_index(drop=True)
    l = l[l.workout == "AMRAP"].set_index("id").loc[r.id].reset_index()
    y = np.arange(len(r))
    fig, axes = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
    axes[0].errorbar(r.expected_rpe_median, y,
                     xerr=[r.expected_rpe_median-r.expected_rpe_q025, r.expected_rpe_q975-r.expected_rpe_median],
                     fmt="o", ms=4, capsize=2, color="#8F1D2C", ecolor="#C9858D")
    axes[0].set_xlabel("Expected RPE at AMRAP and mean work")
    axes[0].set_yticks(y, r.id.astype(str)); axes[0].set_ylabel("Participant ID")
    axes[1].errorbar(l.conditional_median_mmol_median, y,
                     xerr=[l.conditional_median_mmol_median-l.conditional_median_mmol_q025,
                           l.conditional_median_mmol_q975-l.conditional_median_mmol_median],
                     fmt="o", ms=4, capsize=2, color="#145A7A", ecolor="#7CA5B8")
    axes[1].set_xlabel("Median lactate at AMRAP, mean work and mean baseline (mmol/L)")
    for ax in axes: ax.grid(axis="x", color="#E0E0E0", lw=0.7)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "individual_predictions_amrap.png", dpi=280, bbox_inches="tight")
    plt.close(fig)


def ppc_figure(ppc: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for j, workout in enumerate(WORKOUTS):
        ax = axes[0, j]
        item = ppc["rpe_by_workout"][workout]
        obs = np.array([item[str(x)]["observed"] for x in LEVELS])
        med = np.array([item[str(x)]["replicated_count"]["median"] for x in LEVELS])
        lo = np.array([item[str(x)]["replicated_count"]["q025"] for x in LEVELS])
        hi = np.array([item[str(x)]["replicated_count"]["q975"] for x in LEVELS])
        ax.errorbar(LEVELS, med, yerr=[med-lo, hi-med], fmt="o", color="#1C5D85", capsize=3, label="Replicated")
        ax.scatter(LEVELS, obs, marker="x", s=55, color="#B1202D", label="Observed")
        ax.set_title(f"RPE · {workout}"); ax.set_xlabel("Category"); ax.set_ylabel("Count")
        if j == 0: ax.legend(frameon=False, fontsize=8)
        ax = axes[1, j]
        item = ppc["lactate_by_workout"][workout]
        stats = ["mean", "sd", "min", "max"]
        med = np.array([item[f"replicated_{s}"]["median"] for s in stats])
        lo = np.array([item[f"replicated_{s}"]["q025"] for s in stats])
        hi = np.array([item[f"replicated_{s}"]["q975"] for s in stats])
        obs = np.array([item[f"observed_{s}"] for s in stats])
        x = np.arange(4)
        ax.errorbar(x, med, yerr=[med-lo, hi-med], fmt="o", color="#1C5D85", capsize=3)
        ax.scatter(x, obs, marker="x", s=55, color="#B1202D")
        ax.set_xticks(x, ["Mean", "SD", "Min", "Max"]); ax.set_title(f"Lactate · {workout}")
        ax.set_ylabel("mmol/L")
    fig.tight_layout()
    fig.savefig(OUT / "diagnostics" / "targeted_posterior_predictive_checks.png", dpi=280, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    for x in [OUT / "summaries", OUT / "tables", OUT / "figures", OUT / "diagnostics"]:
        x.mkdir(parents=True, exist_ok=True)
    set_cmdstan_path(str(Path.home() / ".cmdstan" / "cmdstan-2.36.0"))
    d = pd.read_csv(ROOT / "data" / "derived" / "hift_long_complete_case.csv")
    r_model = CmdStanModel(stan_file=str(MODEL_DIR / "ordinal_calibrated.stan"))
    l_model = CmdStanModel(stan_file=str(MODEL_DIR / "log_lactate_calibrated.stan"))

    r_prior = sample(r_model, rpe_data(d, 0.75, 1), "rpe_calibrated_prior", True)
    l_prior = sample(l_model, lactate_data(d, False, 1), "lactate_calibrated_prior", True)
    prior = prior_checks(r_prior, l_prior, d)
    (OUT / "diagnostics" / "calibrated_prior_predictive.json").write_text(json.dumps(prior, indent=2) + "\n")

    r_fit = sample(r_model, rpe_data(d, 0.75, 0), "rpe_calibrated")
    r_relaxed = sample(r_model, rpe_data(d, 1.25, 0), "rpe_calibrated_relaxed")
    l_fit = sample(l_model, lactate_data(d, False, 0), "lactate_calibrated")
    l_relaxed = sample(l_model, lactate_data(d, True, 0), "lactate_calibrated_relaxed")

    results = {
        "rpe_calibrated": summarize_rpe(r_fit, "rpe_calibrated"),
        "rpe_calibrated_relaxed": summarize_rpe(r_relaxed, "rpe_calibrated_relaxed"),
        "lactate_calibrated": summarize_lactate(l_fit, "lactate_calibrated"),
        "lactate_calibrated_relaxed": summarize_lactate(l_relaxed, "lactate_calibrated_relaxed"),
    }
    for name, obj in results.items():
        (OUT / "summaries" / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")

    individual = individual_predictions(r_fit, l_fit, d)
    (OUT / "summaries" / "hypothetical_participants.json").write_text(json.dumps(individual, indent=2) + "\n")
    ppc = posterior_predictive(r_fit, l_fit, d)
    (OUT / "diagnostics" / "targeted_posterior_predictive_checks.json").write_text(json.dumps(ppc, indent=2) + "\n")
    prediction_figure(); ppc_figure(ppc)

    original_rpe = json.loads((ROOT / "outputs" / "summaries" / "rpe_ordinal_complete.json").read_text())
    original_lac = json.loads((ROOT / "outputs" / "summaries" / "lactate_gaussian_complete.json").read_text())
    compare = pd.DataFrame([
        {"outcome": "RPE", "prior": "original half-Student-t(3,0,1)", **original_rpe["vpc"]},
        {"outcome": "RPE", "prior": "calibrated half-Normal(0,0.75)", **results["rpe_calibrated"]["vpc"]},
        {"outcome": "RPE", "prior": "relaxed half-Normal(0,1.25)", **results["rpe_calibrated_relaxed"]["vpc"]},
        {"outcome": "Lactate", "prior": "original standardized half-Student-t(3,0,1)", **original_lac["vpc"]},
        {"outcome": "Lactate", "prior": "calibrated log-scale half-Normal(0,0.15/0.20)", **results["lactate_calibrated"]["vpc"]},
        {"outcome": "Lactate", "prior": "relaxed log-scale half-Normal(0,0.40/0.50)", **results["lactate_calibrated_relaxed"]["vpc"]},
    ])
    compare.to_csv(OUT / "tables" / "prior_sensitivity_comparison.csv", index=False)
    print(json.dumps({"prior_predictive": prior, "posterior": results}, indent=2))


if __name__ == "__main__":
    main()
