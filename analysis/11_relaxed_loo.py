#!/usr/bin/env python3
"""Leave-one-participant-out VPC refits using the relaxed specifications."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, set_cmdstan_path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "relaxed_outputs" / "loo"
FIT_ROOT = OUT / "fits"
MODEL_DIR = ROOT / "analysis" / "models"
SEED = 20261114
LEVELS = np.arange(5, 11)


def q(x):
    z = np.quantile(np.asarray(x, dtype=float), [0.025, 0.5, 0.975])
    return {"q025": float(z[0]), "median": float(z[1]), "q975": float(z[2])}


def design(data):
    ids = sorted(data.id.astype(int).unique())
    index = {pid: i + 1 for i, pid in enumerate(ids)}
    participant = data.id.astype(int).map(index).to_numpy(int)
    x = np.column_stack([
        (data.workout == "FT").astype(float),
        (data.workout == "EMOM").astype(float),
        data.work_repetitions_z.to_numpy(float),
    ])
    return ids, participant, x


def rpe_data(data):
    ids, participant, x = design(data)
    lookup = {v: i + 1 for i, v in enumerate(LEVELS)}
    return {
        "N": len(data), "J": len(ids), "K": len(LEVELS), "P": 3,
        "y": data.rpe.astype(int).map(lookup).to_numpy(int),
        "participant": participant, "X": x,
        "beta_prior_sd": [0.75, 0.75, 0.50], "person_prior_sd": 1.25,
        "likelihood_power": 1.0, "prior_only": 0,
    }


def lactate_data(data, full_log_pre_mean, full_log_pre_sd):
    ids, participant, x = design(data)
    baseline = (np.log(data.lactate_pre.to_numpy(float)) - full_log_pre_mean) / full_log_pre_sd
    return {
        "N": len(data), "J": len(ids), "P": 4,
        "y_log": np.log(data.lactate_post.to_numpy(float)),
        "participant": participant, "X": np.column_stack([x, baseline]),
        "alpha_prior_mean": float(np.log(10)), "alpha_prior_sd": 0.50,
        "beta_prior_sd": [0.40, 0.40, 0.30, 0.30],
        "person_prior_sd": 0.40, "residual_prior_sd": 0.50,
        "likelihood_power": 1.0, "prior_only": 0,
    }


def fit(model, data, name, seed):
    path = FIT_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return model.sample(
        data=data, chains=4, parallel_chains=4,
        iter_warmup=2000, iter_sampling=2000,
        seed=seed, adapt_delta=0.99, max_treedepth=15,
        inits=0, output_dir=str(path), show_progress=False,
    )


def diagnostics(fit):
    s = fit.summary(); mv = fit.method_variables()
    return {
        "max_rhat": float(np.nanmax(np.asarray(s.R_hat, dtype=float))),
        "min_ess_bulk": float(np.nanmin(np.asarray(s.ESS_bulk, dtype=float))),
        "divergences": int(np.asarray(mv["divergent__"]).sum()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIT_ROOT.mkdir(parents=True, exist_ok=True)
    set_cmdstan_path(str(Path.home() / ".cmdstan" / "cmdstan-2.36.0"))
    d = pd.read_csv(ROOT / "data" / "derived" / "hift_long_complete_case.csv")
    ids = sorted(d.id.astype(int).unique())
    log_pre = np.log(d.lactate_pre.to_numpy(float))
    log_pre_mean, log_pre_sd = float(log_pre.mean()), float(log_pre.std(ddof=1))
    r_model = CmdStanModel(stan_file=str(MODEL_DIR / "ordinal_power_scaled.stan"))
    l_model = CmdStanModel(stan_file=str(MODEL_DIR / "log_lactate_power_scaled.stan"))
    rows = []
    for seq, omitted in enumerate(ids):
        subset = d[d.id.astype(int) != omitted].copy()
        r_fit = fit(r_model, rpe_data(subset), f"rpe_omit_{omitted}", SEED + seq * 2)
        l_fit = fit(l_model, lactate_data(subset, log_pre_mean, log_pre_sd), f"lactate_omit_{omitted}", SEED + seq * 2 + 1)
        for outcome, fitted in [("RPE", r_fit), ("Lactate", l_fit)]:
            row = {"outcome": outcome, "omitted_id": int(omitted), **{f"vpc_{k}": v for k, v in q(fitted.stan_variable("vpc")).items()}, **diagnostics(fitted)}
            rows.append(row)
        print(f"completed {omitted}", flush=True)

    table = pd.DataFrame(rows).sort_values(["outcome", "omitted_id"]).reset_index(drop=True)
    table.to_csv(OUT / "relaxed_leave_one_participant_out_vpc.csv", index=False)
    full = {
        "RPE": {"q025": 0.106549825, "median": 0.370808, "q975": 0.604943625},
        "Lactate": {"q025": 0.211354925, "median": 0.4948415, "q975": 0.712025575},
    }
    table["full_vpc_median"] = table.outcome.map({k: v["median"] for k, v in full.items()})
    table["delta_vpc_median"] = table.vpc_median - table.full_vpc_median
    table["absolute_delta_vpc_median"] = table.delta_vpc_median.abs()
    table.to_csv(OUT / "relaxed_leave_one_participant_out_vpc.csv", index=False)
    result = {"full_sample_vpc": full, "outcomes": {}}
    for outcome in ["RPE", "Lactate"]:
        sub = table[table.outcome == outcome]
        most = sub.loc[sub.absolute_delta_vpc_median.idxmax()]
        result["outcomes"][outcome] = {
            "vpc_median_range": [float(sub.vpc_median.min()), float(sub.vpc_median.max())],
            "largest_absolute_change": {"omitted_id": int(most.omitted_id), "change_from_full": float(most.delta_vpc_median)},
            "maximum_rhat": float(sub.max_rhat.max()),
            "minimum_bulk_ess": float(sub.min_ess_bulk.min()),
            "total_divergences": int(sub.divergences.sum()),
        }
    (OUT / "relaxed_leave_one_participant_out_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
