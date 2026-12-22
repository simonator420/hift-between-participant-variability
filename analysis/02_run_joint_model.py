#!/usr/bin/env python3
"""Exploratory correlated participant-intercept model for RPE and lactate."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, set_cmdstan_path


ROOT = Path(__file__).resolve().parents[1]
SEED = 20260924


def zscore(x: pd.Series) -> tuple[np.ndarray, float, float]:
    return ((x - x.mean()) / x.std(ddof=1)).to_numpy(), float(x.mean()), float(x.std(ddof=1))


def quantiles(x: np.ndarray) -> dict[str, float]:
    a = np.quantile(x, [0.025, 0.5, 0.975])
    return {"q025": float(a[0]), "median": float(a[1]), "q975": float(a[2])}


def main() -> None:
    set_cmdstan_path(str(Path.home() / ".cmdstan" / "cmdstan-2.36.0"))
    d = pd.read_csv(ROOT / "data" / "derived" / "hift_long_complete_case.csv")
    d = d.dropna(subset=["rpe", "lactate_pre", "lactate_post"]).copy()
    levels = list(range(int(d.rpe.min()), int(d.rpe.max()) + 1))
    rpe_lookup = {x: i + 1 for i, x in enumerate(levels)}
    y_rpe = d.rpe.astype(int).map(rpe_lookup).to_numpy(int)
    log_post = np.log(d.lactate_post)
    y_lactate, y_mean, y_sd = zscore(log_post)
    baseline_z, baseline_mean, baseline_sd = zscore(np.log(d.lactate_pre))
    work = d.work_repetitions_z.to_numpy(float)
    ft = (d.workout == "FT").astype(float).to_numpy()
    emom = (d.workout == "EMOM").astype(float).to_numpy()
    X_rpe = np.column_stack([ft, emom, work])
    X_lactate = np.column_stack([np.ones(len(d)), ft, emom, work, baseline_z])
    ids = sorted(d.id.astype(int).unique().tolist())
    index = {pid: i + 1 for i, pid in enumerate(ids)}
    participant = d.id.map(index).to_numpy(int)
    data = {
        "N": len(d), "J": len(ids), "K": len(levels),
        "P_rpe": X_rpe.shape[1], "P_lactate": X_lactate.shape[1],
        "y_rpe": y_rpe, "y_lactate": y_lactate,
        "participant": participant, "X_rpe": X_rpe, "X_lactate": X_lactate,
    }
    model = CmdStanModel(stan_file=str(ROOT / "analysis" / "models" / "joint_rpe_lactate.stan"))
    out = ROOT / "outputs" / "fits" / "joint_rpe_lactate"
    out.mkdir(parents=True, exist_ok=True)
    fit = model.sample(
        data=data, chains=4, parallel_chains=4, iter_warmup=2000,
        iter_sampling=2000, seed=SEED, adapt_delta=0.99,
        max_treedepth=15, inits=0, output_dir=str(out), show_progress=True,
    )
    summary = fit.summary()
    summary.to_csv(ROOT / "outputs" / "summaries" / "joint_rpe_lactate_parameters.csv")
    method = fit.method_variables()
    result = {
        "model": "joint_rpe_lactate",
        "status": "report only if sufficiently precise",
        "n_observations": len(d), "n_participants": len(ids),
        "rho_rpe_lactate": quantiles(fit.stan_variable("rho_rpe_lactate")),
        "sigma_rpe_latent": quantiles(fit.stan_variable("sigma_person")[:, 0]),
        "sigma_lactate_standardized": quantiles(fit.stan_variable("sigma_person")[:, 1]),
        "sigma_lactate_log_scale": quantiles(fit.stan_variable("sigma_person")[:, 1] * y_sd),
        "vpc_rpe": quantiles(fit.stan_variable("vpc_rpe")),
        "vpc_lactate": quantiles(fit.stan_variable("vpc_lactate")),
        "lactate_transform": {
            "post_log_mean": y_mean, "post_log_sd": y_sd,
            "pre_log_mean": baseline_mean, "pre_log_sd": baseline_sd,
        },
        "diagnostics": {
            "max_rhat": float(summary.R_hat.max()),
            "min_ess_bulk": float(summary.ESS_bulk.min()),
            "min_ess_tail": float(summary.ESS_tail.min()),
            "divergences": int(np.asarray(method["divergent__"]).sum()),
            "max_treedepth_observed": int(np.asarray(method["treedepth__"]).max()),
        },
    }
    (ROOT / "outputs" / "summaries" / "joint_rpe_lactate.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
