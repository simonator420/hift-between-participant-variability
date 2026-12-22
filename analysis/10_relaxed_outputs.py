#!/usr/bin/env python3
"""Export complete summaries, predictions, draws, and PPCs for relaxed fits."""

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
POWER_FITS = ROOT / "outputs" / "power_scaling" / "fits"
REFINED_FITS = ROOT / "outputs" / "refined" / "fits"
OUT = ROOT / "outputs" / "relaxed_outputs"
LEVELS = np.arange(5, 11)
WORKOUTS = ["AMRAP", "FT", "EMOM"]


def q(x: np.ndarray) -> dict[str, float]:
    z = np.quantile(np.asarray(x, dtype=float), [0.025, 0.5, 0.975])
    return {"q025": float(z[0]), "median": float(z[1]), "q975": float(z[2])}


def diagnostics(fit) -> dict[str, float | int]:
    s = fit.summary()
    mv = fit.method_variables()
    return {
        "max_rhat": float(np.nanmax(np.asarray(s.R_hat, dtype=float))),
        "min_ess_bulk": float(np.nanmin(np.asarray(s.ESS_bulk, dtype=float))),
        "min_ess_tail": float(np.nanmin(np.asarray(s.ESS_tail, dtype=float))),
        "divergences": int(np.asarray(mv["divergent__"]).sum()),
        "max_treedepth_observed": int(np.asarray(mv["treedepth__"]).max()),
    }


def latest_chain_group(directory: Path, stem: str) -> list[str]:
    pattern = re.compile(re.escape(stem) + r"-(\d{14})_(\d)\.csv$")
    groups: dict[str, list[Path]] = {}
    for path in directory.glob(f"{stem}-*.csv"):
        match = pattern.match(path.name)
        if match:
            groups.setdefault(match.group(1), []).append(path)
    if not groups:
        raise FileNotFoundError(f"No chain files found in {directory} for {stem}")
    timestamp = max(groups)
    files = sorted(groups[timestamp], key=lambda p: int(pattern.match(p.name).group(2)))
    if len(files) != 4:
        raise RuntimeError(f"Expected four chains for {stem}-{timestamp}, found {len(files)}")
    return [str(p) for p in files]


def load_power_fit(name: str, stem: str):
    return from_csv(latest_chain_group(POWER_FITS / name, stem))


def load_refined_fit(name: str, stem: str):
    return from_csv(latest_chain_group(REFINED_FITS / name, stem))


def logistic_probs(eta: np.ndarray, cutpoints: np.ndarray) -> np.ndarray:
    # eta is draws x observations; cutpoints is draws x (K-1).
    single_observation = np.asarray(eta).ndim == 1
    if single_observation:
        eta = np.asarray(eta)[:, None]
    z = np.clip(cutpoints[:, :, None] - eta[:, None, :], -40, 40)
    cdf = 1.0 / (1.0 + np.exp(-z))
    first = cdf[:, 0, :]
    middle = np.diff(cdf, axis=1)
    last = 1.0 - cdf[:, -1, :]
    out = np.concatenate([first[:, None, :], middle, last[:, None, :]], axis=1)
    return out[:, :, 0] if single_observation else out


def common_data(d: pd.DataFrame):
    ids = sorted(d.id.astype(int).unique().tolist())
    lookup = {pid: i for i, pid in enumerate(ids)}
    participant = d.id.map(lookup).to_numpy(int)
    ft = (d.workout == "FT").astype(float).to_numpy()
    emom = (d.workout == "EMOM").astype(float).to_numpy()
    return ids, participant, ft, emom


def parameter_draws(fit, outcome: str) -> dict[str, np.ndarray]:
    beta = fit.stan_variable("beta")
    if outcome == "RPE":
        return {
            "sigma_person": fit.stan_variable("sigma_person"),
            "VPC": fit.stan_variable("vpc"),
            "FT_effect": beta[:, 0],
            "EMOM_effect": beta[:, 1],
            "work_effect": beta[:, 2],
        }
    return {
        "sigma_person": fit.stan_variable("sigma_person"),
        "sigma_residual": fit.stan_variable("sigma_residual"),
        "VPC": fit.stan_variable("vpc"),
        "log_intercept": fit.stan_variable("alpha"),
        "FT_effect": beta[:, 0],
        "EMOM_effect": beta[:, 1],
        "work_effect": beta[:, 2],
        "baseline_effect": beta[:, 3],
    }


def write_relaxed_summary(r_fit, l_fit):
    rows = []
    for outcome, fit in [("RPE", r_fit), ("Lactate", l_fit)]:
        for name, draws in parameter_draws(fit, outcome).items():
            rows.append({"outcome": outcome, "parameter": name, **q(draws)})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "tables" / "relaxed_parameter_summary.csv", index=False)
    diagnostics_out = {
        "RPE": diagnostics(r_fit),
        "Lactate": diagnostics(l_fit),
        "n_participants": int(r_fit.stan_variable("person_effect").shape[1]),
        "n_observations": 75,
        "likelihood_power": 1.0,
    }
    (OUT / "summaries" / "relaxed_diagnostics.json").write_text(json.dumps(diagnostics_out, indent=2) + "\n")


def write_draws(r_prior, r_post, l_prior, l_post):
    rows = []
    contraction_rows = []
    for outcome, dist, fit in [
        ("RPE", "prior", r_prior), ("RPE", "posterior", r_post),
        ("Lactate", "prior", l_prior), ("Lactate", "posterior", l_post),
    ]:
        for parameter, values in parameter_draws(fit, outcome).items():
            rows.extend(
                {"outcome": outcome, "distribution": dist, "parameter": parameter,
                 "draw": i, "value": float(value)}
                for i, value in enumerate(values)
            )
    for outcome, prior_fit, post_fit in [("RPE", r_prior, r_post), ("Lactate", l_prior, l_post)]:
        prior = parameter_draws(prior_fit, outcome)
        post = parameter_draws(post_fit, outcome)
        for parameter in prior:
            pq, qq = q(prior[parameter]), q(post[parameter])
            prior_width = pq["q975"] - pq["q025"]
            post_width = qq["q975"] - qq["q025"]
            contraction_rows.append({
                "outcome": outcome,
                "parameter": parameter,
                "prior_q025": pq["q025"], "prior_median": pq["median"], "prior_q975": pq["q975"],
                "posterior_q025": qq["q025"], "posterior_median": qq["median"], "posterior_q975": qq["q975"],
                "width_ratio_posterior_to_prior": post_width / prior_width,
            })
    pd.DataFrame(rows).to_csv(OUT / "tables" / "relaxed_prior_posterior_draws.csv", index=False)
    pd.DataFrame(contraction_rows).to_csv(OUT / "tables" / "relaxed_prior_posterior_contraction.csv", index=False)


def individual_predictions(r_fit, l_fit, d: pd.DataFrame):
    ids, participant, ft, emom = common_data(d)
    r_beta, r_cuts, r_person = r_fit.stan_variable("beta"), r_fit.stan_variable("cutpoints"), r_fit.stan_variable("person_effect")
    l_alpha, l_beta = l_fit.stan_variable("alpha"), l_fit.stan_variable("beta")
    l_person, l_resid = l_fit.stan_variable("person_effect"), l_fit.stan_variable("sigma_residual")
    r_rows, l_rows = [], []
    for workout in WORKOUTS:
        fixed_r = np.zeros(len(r_beta)) if workout == "AMRAP" else r_beta[:, 0 if workout == "FT" else 1]
        fixed_l = l_alpha if workout == "AMRAP" else l_alpha + l_beta[:, 0 if workout == "FT" else 1]
        for j, pid in enumerate(ids):
            r_pr = logistic_probs(fixed_r + r_person[:, j], r_cuts)
            r_expected = r_pr @ LEVELS
            r_row = {"id": pid, "workout": workout, **{f"expected_rpe_{k}": v for k, v in q(r_expected).items()}}
            for i, level in enumerate(LEVELS):
                for k, v in q(r_pr[:, i]).items():
                    r_row[f"p_rpe_{level}_{k}"] = v
            r_rows.append(r_row)

            mu = fixed_l + l_person[:, j]
            median = np.exp(mu)
            expected = np.exp(mu + 0.5 * l_resid**2)
            l_rows.append({
                "id": pid, "workout": workout,
                **{f"conditional_median_mmol_{k}": v for k, v in q(median).items()},
                **{f"expected_mmol_{k}": v for k, v in q(expected).items()},
            })
    r_out, l_out = pd.DataFrame(r_rows), pd.DataFrame(l_rows)
    r_out.to_csv(OUT / "tables" / "individual_rpe_predictions_relaxed.csv", index=False)
    l_out.to_csv(OUT / "tables" / "individual_lactate_predictions_relaxed.csv", index=False)

    # A compact figure for the primary AMRAP/mean-work contrast.
    rr = r_out[r_out.workout == "AMRAP"].sort_values("expected_rpe_median").reset_index(drop=True)
    ll = l_out[l_out.workout == "AMRAP"].set_index("id").loc[rr.id].reset_index()
    y = np.arange(len(rr))
    fig, axes = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
    axes[0].errorbar(rr.expected_rpe_median, y,
                     xerr=[rr.expected_rpe_median - rr.expected_rpe_q025, rr.expected_rpe_q975 - rr.expected_rpe_median],
                     fmt="o", ms=4, capsize=2, color="#8F1D2C", ecolor="#C9858D")
    axes[0].set_xlabel("Expected RPE at AMRAP and mean work")
    axes[0].set_ylabel("Participant ID")
    axes[0].set_yticks(y, rr.id.astype(str))
    axes[1].errorbar(ll.expected_mmol_median, y,
                     xerr=[ll.expected_mmol_median - ll.expected_mmol_q025, ll.expected_mmol_q975 - ll.expected_mmol_median],
                     fmt="o", ms=4, capsize=2, color="#145A7A", ecolor="#7CA5B8")
    axes[1].set_xlabel("Expected post-workout lactate (mmol/L)")
    for ax in axes:
        ax.grid(axis="x", color="#E0E0E0", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "individual_predictions_relaxed.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ppc(r_fit, l_fit, d: pd.DataFrame):
    r_rep = LEVELS[r_fit.stan_variable("y_rep").astype(int) - 1]
    l_rep = l_fit.stan_variable("y_rep_mmol")
    r_rows, l_rows = [], []
    for workout in WORKOUTS:
        mask = (d.workout == workout).to_numpy()
        observed = d.loc[mask, "rpe"].to_numpy()
        for i, level in enumerate(LEVELS):
            counts = (r_rep[:, mask] == level).sum(axis=1)
            r_rows.append({
                "workout": workout, "category": int(level), "observed_count": int((observed == level).sum()),
                "replicated_q025": q(counts)["q025"], "replicated_median": q(counts)["median"], "replicated_q975": q(counts)["q975"],
            })
        obs_l = d.loc[mask, "lactate_post"].to_numpy()
        for stat in ["mean", "sd", "min", "max"]:
            rep_stat = getattr(l_rep[:, mask], stat)(axis=1) if stat != "sd" else l_rep[:, mask].std(axis=1, ddof=1)
            obs_stat = float(getattr(obs_l, stat)()) if stat != "sd" else float(obs_l.std(ddof=1))
            l_rows.append({"workout": workout, "statistic": stat, "observed": obs_stat, **{f"replicated_{k}": v for k, v in q(rep_stat).items()}})

    ids = sorted(d.id.astype(int).unique().tolist())
    between_rows = []
    for outcome, rep, col in [("RPE", r_rep, "rpe"), ("Lactate", l_rep, "lactate_post")]:
        observed_means = d.groupby("id")[col].mean().to_numpy()
        replicated_means = np.column_stack([rep[:, d.id.to_numpy() == pid].mean(axis=1) for pid in ids])
        between_rows.append({
            "outcome": outcome,
            "observed_sd_of_participant_means": float(observed_means.std(ddof=1)),
            **{f"replicated_{k}": v for k, v in q(replicated_means.std(axis=1, ddof=1)).items()},
        })
    result = {"RPE_by_workout": r_rows, "Lactate_by_workout": l_rows, "between_participant": between_rows}
    (OUT / "diagnostics" / "relaxed_posterior_predictive_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame(r_rows).to_csv(OUT / "tables" / "relaxed_ppc_rpe_categories.csv", index=False)
    pd.DataFrame(l_rows).to_csv(OUT / "tables" / "relaxed_ppc_lactate_summaries.csv", index=False)
    pd.DataFrame(between_rows).to_csv(OUT / "tables" / "relaxed_ppc_between_participant.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for j, workout in enumerate(WORKOUTS):
        rr = pd.DataFrame([x for x in r_rows if x["workout"] == workout])
        ax = axes[0, j]
        ax.errorbar(rr.category, rr.replicated_median,
                     yerr=[rr.replicated_median - rr.replicated_q025, rr.replicated_q975 - rr.replicated_median],
                     fmt="o", color="#1C5D85", capsize=3, label="Replicated")
        ax.scatter(rr.category, rr.observed_count, marker="x", s=55, color="#B1202D", label="Observed")
        ax.set_title(f"RPE · {workout}"); ax.set_xlabel("Category"); ax.set_ylabel("Count")
        if j == 0: ax.legend(frameon=False, fontsize=8)
        ll = pd.DataFrame([x for x in l_rows if x["workout"] == workout])
        ax = axes[1, j]
        x = np.arange(len(ll))
        ax.errorbar(x, ll.replicated_median,
                    yerr=[ll.replicated_median - ll.replicated_q025, ll.replicated_q975 - ll.replicated_median],
                    fmt="o", color="#1C5D85", capsize=3)
        ax.scatter(x, ll.observed, marker="x", s=55, color="#B1202D")
        ax.set_xticks(x, ["Mean", "SD", "Min", "Max"]); ax.set_title(f"Lactate · {workout}"); ax.set_ylabel("mmol/L")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "relaxed_posterior_predictive_checks.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    for directory in [OUT / "tables", OUT / "summaries", OUT / "diagnostics", OUT / "figures"]:
        directory.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DATA)
    r_prior = load_power_fit("rpe_relaxed_prior_power", "ordinal_power_scaled")
    r_post = load_power_fit("rpe_relaxed_power_1.00", "ordinal_power_scaled")
    l_prior = load_power_fit("lactate_relaxed_prior_power", "log_lactate_power_scaled")
    l_post = load_power_fit("lactate_relaxed_power_1.00", "log_lactate_power_scaled")
    write_relaxed_summary(r_post, l_post)
    write_draws(r_prior, r_post, l_prior, l_post)

    # Use the original relaxed fits for PPC because they retain y_rep quantities.
    r_ppc = load_refined_fit("rpe_calibrated_relaxed", "ordinal_calibrated")
    l_ppc = load_refined_fit("lactate_calibrated_relaxed", "log_lactate_calibrated")
    individual_predictions(r_post, l_post, d)
    ppc(r_ppc, l_ppc, d)
    print(f"Wrote relaxed exports to {OUT}")


if __name__ == "__main__":
    main()
