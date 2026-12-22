#!/usr/bin/env python3
"""Verify the two log-RMSSD supportive models required for Comment 07.

The models use the same Gaussian random-intercept Stan model, priors, complete
case data and MCMC settings as the existing supportive analyses.  No unrelated
outcome is refit and no manuscript is modified.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, set_cmdstan_path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "derived" / "hift_long_complete_case.csv"
MODEL = ROOT / "analysis" / "models" / "gaussian_random_intercept.stan"
OUT = ROOT / "revision" / "comment07_log_rmssd"
SEED = 20260927  # identical to analysis/06_supportive_checks.py


def q(x: np.ndarray) -> dict[str, float]:
    z = np.quantile(np.asarray(x, dtype=float), [0.025, 0.5, 0.975])
    return {"q025": float(z[0]), "median": float(z[1]), "q975": float(z[2])}


def zscore(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    return (x - mean) / sd, mean, sd


def diagnostics(fit) -> dict[str, float | int]:
    s = fit.summary()
    mv = fit.method_variables()
    return {
        "max_rhat": float(np.nanmax(np.asarray(s["R_hat"], dtype=float))),
        "min_ess_bulk": float(np.nanmin(np.asarray(s["ESS_bulk"], dtype=float))),
        "min_ess_tail": float(np.nanmin(np.asarray(s["ESS_tail"], dtype=float))),
        "divergences": int(np.asarray(mv["divergent__"]).sum()),
        "max_treedepth_observed": int(np.asarray(mv["treedepth__"]).max()),
    }


def fit_one(model: CmdStanModel, d: pd.DataFrame, name: str, response: np.ndarray, baseline: np.ndarray | None, response_label: str) -> dict:
    ids = sorted(d.id.astype(int).unique().tolist())
    lookup = {pid: i + 1 for i, pid in enumerate(ids)}
    columns = [
        np.ones(len(d)),
        (d.workout == "FT").astype(float).to_numpy(),
        (d.workout == "EMOM").astype(float).to_numpy(),
        d.work_repetitions_z.to_numpy(float),
    ]
    predictors = ["intercept", "workout_FT", "workout_EMOM", "work_z"]
    baseline_meta = None
    if baseline is not None:
        b, b_mean, b_sd = zscore(baseline)
        columns.append(b)
        predictors.append("log_baseline_z")
        baseline_meta = {"mean_log_ms": b_mean, "sd_log_ms": b_sd}
    X = np.column_stack(columns)
    y, y_mean, y_sd = zscore(response)
    fit_dir = OUT / "fits" / name
    fit_dir.mkdir(parents=True, exist_ok=True)
    fit = model.sample(
        data={
            "N": len(d), "J": len(ids), "P": X.shape[1], "y": y,
            "participant": d.id.map(lookup).to_numpy(int), "X": X,
            "prior_scale": 1.0, "prior_only": 0,
        },
        chains=4, parallel_chains=4, iter_warmup=2000, iter_sampling=2000,
        seed=SEED, adapt_delta=0.99, max_treedepth=15, inits=0,
        output_dir=str(fit_dir), show_progress=False, refresh=200,
    )
    result = {
        "model": name,
        "response": response_label,
        "n_observations": len(d), "n_participants": len(ids),
        "participant_ids": ids,
        "response_transform": "natural_log",
        "response_mean_log_ms": y_mean, "response_sd_log_ms": y_sd,
        "baseline_transform": baseline_meta,
        "predictors": predictors,
        "prior": {
            "beta": "Normal(0, 1)",
            "sigma_person": "Student-t(3, 0, 1), lower-truncated at 0",
            "sigma_residual": "Student-t(3, 0, 1), lower-truncated at 0",
            "participant_effect": "non-centred: sigma_person * z_person, z_person ~ Normal(0,1)",
        },
        "mcmc": {"chains": 4, "iter_warmup": 2000, "iter_sampling": 2000, "adapt_delta": 0.99, "max_treedepth": 15, "seed": SEED},
        "sigma_person_standardized": q(fit.stan_variable("sigma_person")),
        "sigma_person_log_scale": q(fit.stan_variable("sigma_person") * y_sd),
        "sigma_residual_standardized": q(fit.stan_variable("sigma_residual")),
        "sigma_residual_log_scale": q(fit.stan_variable("sigma_residual") * y_sd),
        "vpc": q(fit.stan_variable("vpc")),
        "coefficients": {p: q(fit.stan_variable("beta")[:, i]) for i, p in enumerate(predictors)},
        "diagnostics": diagnostics(fit),
    }
    (OUT / "summaries" / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    fit.summary().to_csv(OUT / "summaries" / f"{name}_parameters.csv")
    return result


def update_complete_table3(results: dict[str, dict]) -> None:
    """Replace only the two previously unverified log-RMSSD rows."""
    old = ROOT / "revision/comment07_numerical_reporting/tables/table3_exact.csv"
    table = pd.read_csv(old)
    table = table[table.outcome != "Log RMSSD"].copy()
    additions = []
    for name, spec in [
        ("log_rmssd_baseline_adjusted", "baseline-adjusted post value"),
        ("log_rmssd_suppression", "suppression"),
    ]:
        v = results[name]["vpc"]
        additions.append({
            "outcome": "Log RMSSD", "specification": spec, "parameter": "VPC",
            "q025": v["q025"], "median": v["median"], "q975": v["q975"],
            "source": f"revision/comment07_log_rmssd/summaries/{name}.json",
            "archive_status": "verified by Comment 07 refit",
            "publication": f"{v['median']:.3f} ({v['q025']:.3f} to {v['q975']:.3f})",
        })
    table = pd.concat([table, pd.DataFrame(additions)], ignore_index=True)
    table.to_csv(OUT / "tables/table3_complete_verified.csv", index=False)


def main() -> None:
    for directory in [OUT / "fits", OUT / "summaries", OUT / "tables", OUT / "audit"]:
        directory.mkdir(parents=True, exist_ok=True)
    set_cmdstan_path(str(Path.home() / ".cmdstan" / "cmdstan-2.36.0"))
    d = pd.read_csv(DATA)
    model = CmdStanModel(stan_file=str(MODEL))
    log_pre = np.log(d.hrv_pre.to_numpy(float))
    log_post = np.log(d.hrv_post.to_numpy(float))
    suppression = log_pre - log_post
    results = {
        "log_rmssd_baseline_adjusted": fit_one(model, d, "log_rmssd_baseline_adjusted", log_post, log_pre, "ln(post-RMSSD), conditional on ln(pre-RMSSD)"),
        "log_rmssd_suppression": fit_one(model, d, "log_rmssd_suppression", suppression, None, "ln(pre-RMSSD/post-RMSSD)"),
    }
    (OUT / "summaries/comment07_log_rmssd_results.json").write_text(json.dumps(results, indent=2) + "\n")
    update_complete_table3(results)

    # Raw-data verification of the AMRAP RPE row.
    complete_ids = set(d.id.astype(int).unique())
    raw = pd.read_excel(ROOT / "data/raw/DB (1).xlsx", sheet_name="DB")
    amrap = raw[raw.ID.astype(int).isin(complete_ids)].RPE_AM2.astype(float)
    rpe_check = {"n": int(amrap.size), "median": float(amrap.median()), "q1": float(amrap.quantile(0.25, interpolation="linear")), "q3": float(amrap.quantile(0.75, interpolation="linear")), "publication": f"{amrap.median():g} [{amrap.quantile(0.25, interpolation='linear'):g} to {amrap.quantile(0.75, interpolation='linear'):g}]"}
    (OUT / "tables/amrap_rpe_verification.json").write_text(json.dumps(rpe_check, indent=2) + "\n")

    lines = [
        "# Comment 07 log-RMSSD verification",
        "",
        "Two and only two new models were fitted. All other models were left unchanged.",
        "",
        "## Model specifications",
        "",
        "Both models use the existing `gaussian_random_intercept.stan` specification with a non-centred participant random intercept, Normal(0,1) fixed-effect priors, and lower-truncated Student-t(3,0,1) priors for participant and residual SDs. The sample is 25 complete-case participants and 75 sessions. MCMC: four chains, 2,000 warm-up and 2,000 sampling iterations per chain, adapt_delta=0.99, max_treedepth=15, seed 20260927.",
        "",
        "- Baseline-adjusted model: standardized ln(post-RMSSD) predicted by FT, EMOM, prescribed work and standardized ln(pre-RMSSD).",
        "- Suppression model: standardized ln(pre-RMSSD/post-RMSSD) predicted by FT, EMOM and prescribed work.",
        "",
        "## Verified VPCs",
        "",
    ]
    for name, r in results.items():
        v = r["vpc"]; dg = r["diagnostics"]
        lines.append(f"- {name}: {v['median']:.6f} ({v['q025']:.6f} to {v['q975']:.6f}); max R-hat {dg['max_rhat']:.5f}, minimum bulk ESS {dg['min_ess_bulk']:.1f}, minimum tail ESS {dg['min_ess_tail']:.1f}, divergences {dg['divergences']}, maximum observed treedepth {dg['max_treedepth_observed']}.")
    lines.extend(["", f"AMRAP RPE raw-data check: {rpe_check['publication']} (n={rpe_check['n']}).", "", "The verified complete Table 3 is `tables/table3_complete_verified.csv`. No manuscript file was modified."])
    (OUT / "audit/comment07_log_rmssd_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
