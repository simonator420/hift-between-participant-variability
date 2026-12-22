#!/usr/bin/env python3
"""Comment 03: relaxed-prior covariate refits and very-wide lactate check.

This script deliberately writes to ``revision/comment03_relaxed_sensitivity``
and does not modify any manuscript or the earlier Comment 02 outputs.  The
Stan likelihoods are unchanged; only the design matrix and the prior scales
are supplied through data.  The executable models are the existing centred
hierarchical specifications with non-centred participant effects
``person_effect = sigma_person * z_person``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, set_cmdstan_path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision" / "comment03_relaxed_sensitivity"
FIT_ROOT = OUT / "fits"
MODEL_ROOT = ROOT / "analysis" / "models"
SEED = 20261128
LEVELS = np.arange(5, 11)
WORKOUTS = ["AMRAP", "FT", "EMOM"]


def quantiles(x: np.ndarray) -> dict[str, float]:
    q025, med, q975 = np.quantile(np.asarray(x, dtype=float), [0.025, 0.5, 0.975])
    return {"q025": float(q025), "median": float(med), "q975": float(q975)}


def diagnostics(fit) -> dict[str, float | int]:
    summary = fit.summary()
    method = fit.method_variables()
    return {
        "max_rhat": float(np.nanmax(np.asarray(summary.R_hat, dtype=float))),
        "min_ess_bulk": float(np.nanmin(np.asarray(summary.ESS_bulk, dtype=float))),
        "min_ess_tail": float(np.nanmin(np.asarray(summary.ESS_tail, dtype=float))),
        "divergences": int(np.asarray(method["divergent__"]).sum()),
        "max_treedepth_observed": int(np.asarray(method["treedepth__"]).max()),
    }


def fit_model(model, data: dict, name: str, seed: int):
    path = FIT_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return model.sample(
        data=data,
        chains=4,
        parallel_chains=4,
        iter_warmup=2000,
        iter_sampling=2000,
        seed=seed,
        adapt_delta=0.99,
        max_treedepth=15,
        inits=0,
        output_dir=str(path),
        show_progress=False,
        refresh=100,
    )


def common_design(d: pd.DataFrame, names: list[str]):
    ids = sorted(d.id.astype(int).unique().tolist())
    idx = {pid: i + 1 for i, pid in enumerate(ids)}
    participant = d.id.astype(int).map(idx).to_numpy(int)
    cols = {
        "FT": (d.workout == "FT").astype(float).to_numpy(),
        "EMOM": (d.workout == "EMOM").astype(float).to_numpy(),
        "work_z": d.work_repetitions_z.to_numpy(float),
        "baseline_z": d.baseline_z.to_numpy(float),
        "experience_z": d.experience_months_z.to_numpy(float),
        "sex_woman": d.sex_woman.to_numpy(float),
        "strength_z": d.relative_push_press_z.to_numpy(float),
    }
    return ids, participant, np.column_stack([cols[x] for x in names])


def rpe_data(d: pd.DataFrame, names: list[str]) -> dict:
    ids, participant, x = common_design(d, names)
    lookup = {int(v): i + 1 for i, v in enumerate(LEVELS)}
    prior_sd = {"FT": 0.75, "EMOM": 0.75, "work_z": 0.50,
                "experience_z": 0.75, "sex_woman": 0.75, "strength_z": 0.75}
    return {
        "N": len(d), "J": len(ids), "K": len(LEVELS), "P": x.shape[1],
        "y": d.rpe.astype(int).map(lookup).to_numpy(int),
        "participant": participant, "X": x,
        "beta_prior_sd": [prior_sd[n] for n in names],
        "person_prior_sd": 1.25, "prior_only": 0,
    }


def lactate_data(d: pd.DataFrame, names: list[str], alpha_sd=0.50,
                 beta_multiplier=1.0, person_sd=0.40,
                 residual_sd=0.50) -> dict:
    ids, participant, x = common_design(d, names)
    prior_sd = {"FT": 0.40, "EMOM": 0.40, "work_z": 0.30,
                "baseline_z": 0.30, "experience_z": 0.40,
                "sex_woman": 0.40, "strength_z": 0.40}
    return {
        "N": len(d), "J": len(ids), "P": x.shape[1],
        "y_log": np.log(d.lactate_post.to_numpy(float)),
        "participant": participant, "X": x,
        "alpha_prior_mean": float(np.log(10)),
        "alpha_prior_sd": float(alpha_sd),
        "beta_prior_sd": [beta_multiplier * prior_sd[n] for n in names],
        "person_prior_sd": float(person_sd),
        "residual_prior_sd": float(residual_sd), "prior_only": 0,
    }


def summarize_fit(fit, outcome: str, specification: str, names: list[str]) -> dict:
    row: dict[str, object] = {
        "outcome": outcome,
        "specification": specification,
        "n_predictors": len(names),
        "predictors": "+".join(names),
        "vpc_q025": quantiles(fit.stan_variable("vpc"))["q025"],
        "vpc_median": quantiles(fit.stan_variable("vpc"))["median"],
        "vpc_q975": quantiles(fit.stan_variable("vpc"))["q975"],
        **{f"sigma_person_{k}": v for k, v in quantiles(fit.stan_variable("sigma_person")).items()},
        **diagnostics(fit),
    }
    beta = fit.stan_variable("beta")
    for i, name in enumerate(names):
        q = quantiles(beta[:, i])
        row.update({f"beta_{name}_{k}": v for k, v in q.items()})
    if outcome == "Lactate":
        row.update({f"sigma_residual_{k}": v for k, v in quantiles(fit.stan_variable("sigma_residual")).items()})
        row.update({f"alpha_{k}": v for k, v in quantiles(fit.stan_variable("alpha")).items()})
    return row


def prior_predictive_lactate(d: pd.DataFrame, n_draws: int = 20000) -> dict:
    """Analytic Monte-Carlo prior predictive for the doubled relaxed priors."""
    rng = np.random.default_rng(SEED + 9000)
    ids = sorted(d.id.astype(int).unique())
    n = len(d)
    alpha = rng.normal(np.log(10), 1.0, n_draws)
    beta = rng.normal(0, np.array([0.80, 0.80, 0.60, 0.60]), (n_draws, 4))
    sigma_person = np.abs(rng.normal(0, 0.80, n_draws))
    sigma_resid = np.abs(rng.normal(0, 1.00, n_draws))
    z = rng.normal(0, 1, (n_draws, len(ids)))
    idx = d.id.astype(int).map({pid: j for j, pid in enumerate(ids)}).to_numpy(int)
    x = np.column_stack([
        (d.workout == "FT").astype(float),
        (d.workout == "EMOM").astype(float),
        d.work_repetitions_z.to_numpy(float),
        d.baseline_z.to_numpy(float),
    ])
    mu = alpha[:, None] + beta @ x.T + sigma_person[:, None] * z[:, idx]
    y = np.exp(mu + rng.normal(0, sigma_resid[:, None], (n_draws, n)))
    return {
        "n_draws": n_draws,
        "geometric_mean_mmol": quantiles(np.exp(np.log(y).mean(axis=1))),
        "maximum_mmol": quantiles(y.max(axis=1)),
        "minimum_mmol": quantiles(y.min(axis=1)),
        "share_0_5_to_30_mmol": quantiles(((y >= 0.5) & (y <= 30)).mean(axis=1)),
        "share_above_30_mmol": quantiles((y > 30).mean(axis=1)),
        "share_above_50_mmol": quantiles((y > 50).mean(axis=1)),
        "prior_specification": {
            "alpha": "Normal(log(10), 1.00)",
            "beta": "Normal(0, 0.80/0.80/0.60/0.60)",
            "sigma_person": "Half-Normal(0, 0.80)",
            "sigma_residual": "Half-Normal(0, 1.00)",
        },
    }


def main() -> None:
    for p in [OUT, FIT_ROOT, OUT / "tables", OUT / "summaries", OUT / "diagnostics", OUT / "audit"]:
        p.mkdir(parents=True, exist_ok=True)
    set_cmdstan_path(str(Path.home() / ".cmdstan" / "cmdstan-2.36.0"))
    d = pd.read_csv(ROOT / "data" / "derived" / "hift_long_complete_case.csv")
    log_pre = np.log(d.lactate_pre.to_numpy(float))
    d["baseline_z"] = (log_pre - log_pre.mean()) / log_pre.std(ddof=1)
    d["display_index"] = d.id.astype(int).map({pid: i + 1 for i, pid in enumerate(sorted(d.id.unique()))})
    d.to_csv(OUT / "tables" / "analysis_data_with_fixed_scaling.csv", index=False)
    pd.DataFrame({"display_index": range(1, len(sorted(d.id.unique())) + 1),
                  "workbook_id": sorted(d.id.astype(int).unique())}).drop_duplicates().to_csv(
        OUT / "tables" / "participant_id_mapping.csv", index=False)

    r_model = CmdStanModel(exe_file=str(MODEL_ROOT / "ordinal_calibrated"))
    l_model = CmdStanModel(exe_file=str(MODEL_ROOT / "log_lactate_calibrated"))
    specs = {
        "no_work": {"RPE": ["FT", "EMOM"], "Lactate": ["FT", "EMOM", "baseline_z"]},
        "experience": {"RPE": ["FT", "EMOM", "work_z", "experience_z"], "Lactate": ["FT", "EMOM", "work_z", "baseline_z", "experience_z"]},
        "sex": {"RPE": ["FT", "EMOM", "work_z", "sex_woman"], "Lactate": ["FT", "EMOM", "work_z", "baseline_z", "sex_woman"]},
        "strength": {"RPE": ["FT", "EMOM", "work_z", "strength_z"], "Lactate": ["FT", "EMOM", "work_z", "baseline_z", "strength_z"]},
    }
    rows = []
    for i, (specification, design) in enumerate(specs.items()):
        rfit = fit_model(r_model, rpe_data(d, design["RPE"]), f"rpe_{specification}_relaxed", SEED + i * 2)
        lfit = fit_model(l_model, lactate_data(d, design["Lactate"]), f"lactate_{specification}_relaxed", SEED + i * 2 + 1)
        rows.extend([
            summarize_fit(rfit, "RPE", specification, design["RPE"]),
            summarize_fit(lfit, "Lactate", specification, design["Lactate"]),
        ])
    cov = pd.DataFrame(rows)
    cov.to_csv(OUT / "tables" / "relaxed_covariate_refits.csv", index=False)

    wide_names = ["FT", "EMOM", "work_z", "baseline_z"]
    wide_fit = fit_model(l_model, lactate_data(d, wide_names, alpha_sd=1.0,
                                               beta_multiplier=2.0,
                                               person_sd=0.80,
                                               residual_sd=1.0),
                         "lactate_very_wide_relaxed", SEED + 100)
    wide_row = summarize_fit(wide_fit, "Lactate", "very_wide", wide_names)
    pd.DataFrame([wide_row]).to_csv(OUT / "tables" / "lactate_very_wide_posterior.csv", index=False)
    pp = prior_predictive_lactate(d)
    (OUT / "diagnostics" / "lactate_very_wide_prior_predictive.json").write_text(json.dumps(pp, indent=2) + "\n")

    # Existing full relaxed and calibrated summaries are retained as explicit
    # comparison rows; these are not refit or overwritten here.
    full = pd.DataFrame([
        {"outcome": "RPE", "specification": "relaxed_primary", "vpc_q025": 0.106549825, "vpc_median": 0.370808, "vpc_q975": 0.604943625},
        {"outcome": "Lactate", "specification": "relaxed_primary", "vpc_q025": 0.211354925, "vpc_median": 0.4948415, "vpc_q975": 0.712025575},
        {"outcome": "RPE", "specification": "calibrated_primary", "vpc_q025": 0.058, "vpc_median": 0.300, "vpc_q975": 0.520},
        {"outcome": "Lactate", "specification": "calibrated_primary", "vpc_q025": 0.218, "vpc_median": 0.489, "vpc_q975": 0.713},
    ])
    full.to_csv(OUT / "tables" / "full_sample_reference_vpcs.csv", index=False)

    audit = {
        "new_fits": 9,
        "existing_relaxed_lopo_fits_reused": 50,
        "total_comment03_fit_scope": 59,
        "mcmc_settings": {"chains": 4, "warmup": 2000, "sampling": 2000, "adapt_delta": 0.99, "max_treedepth": 15},
        "parameterisation": "Non-centred participant effects: person_effect = sigma_person * z_person; z_person ~ Normal(0,1).",
        "covariate_scaling": "Fixed complete-case scaling; work_z and participant covariates are not re-standardized after omission.",
        "prior_specification": "Relaxed priors are supplied through the original model data; no prior tuning was performed.",
        "very_wide_lactate": "alpha SD 1.00; beta SD 0.80, 0.80, 0.60, 0.60; participant SD 0.80; residual SD 1.00.",
        "existing_relaxed_lopo_table": str(ROOT / "outputs" / "relaxed_outputs" / "loo" / "relaxed_leave_one_participant_out_vpc.csv"),
    }
    (OUT / "audit" / "comment03_fit_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"covariate_refits": rows, "very_wide": wide_row, "prior_predictive": pp}, indent=2))


if __name__ == "__main__":
    main()
