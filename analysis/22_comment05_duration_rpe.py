#!/usr/bin/env python3
"""Comment 05: duration-adjusted relaxed ordinal RPE sensitivity model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, set_cmdstan_path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision" / "comment05_duration_rpe"
FIT = OUT / "fit"
TABLES = OUT / "tables"
AUDIT = OUT / "audit"
SEED = 20261128
BASELINE_VPC = {"q025": 0.106549825, "median": 0.370808, "q975": 0.604943625}


def q(x):
    a, b, c = np.quantile(np.asarray(x, dtype=float), [0.025, 0.5, 0.975])
    return {"q025": float(a), "median": float(b), "q975": float(c)}


def duration_data(d: pd.DataFrame) -> pd.DataFrame:
    out = d.copy()
    out["duration_min"] = np.select(
        [out.workout.eq("AMRAP"), out.workout.eq("FT"), out.workout.eq("EMOM")],
        [12.0, out.ft_time_seconds / 60.0, out.emom_round_density * 3.0],
    )
    mean = float(out.duration_min.mean())
    sd = float(out.duration_min.std(ddof=1))
    out["duration_z"] = (out.duration_min - mean) / sd
    return out


def diagnostics(fit) -> dict[str, float | int]:
    s = fit.summary()
    mv = fit.method_variables()
    energy = np.asarray(mv["energy__"], dtype=float)
    # cmdstanpy stores method variables as draws x chains for this fit.
    if energy.ndim == 1:
        energy = energy[:, None]
    ebfmi = [float(np.mean(np.diff(energy[:, c]) ** 2) / np.var(energy[:, c], ddof=1)) for c in range(energy.shape[1])]
    td = np.asarray(mv["treedepth__"], dtype=int)
    div = np.asarray(mv["divergent__"], dtype=int)
    return {
        "max_rhat": float(np.nanmax(np.asarray(s.R_hat, dtype=float))),
        "min_ess_bulk": float(np.nanmin(np.asarray(s.ESS_bulk, dtype=float))),
        "min_ess_tail": float(np.nanmin(np.asarray(s.ESS_tail, dtype=float))),
        "divergences": int(div.sum()),
        "max_treedepth_observed": int(td.max()),
        "treedepth_hits": int((td >= 15).sum()),
        "minimum_ebfmi": float(min(ebfmi)),
    }


def collinearity(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    names = ["FT", "EMOM", "work_z", "duration_z"]
    x = np.column_stack([
        d.workout.eq("FT").astype(float),
        d.workout.eq("EMOM").astype(float),
        d.work_repetitions_z.to_numpy(float),
        d.duration_z.to_numpy(float),
    ])
    corr = pd.DataFrame(x, columns=names).corr()
    vif_rows = []
    design = np.column_stack([np.ones(len(x)), x])
    for i, name in enumerate(names):
        target = x[:, i]
        others = np.delete(design, i + 1, axis=1)
        fitted = others @ np.linalg.lstsq(others, target, rcond=None)[0]
        ss_res = float(np.sum((target - fitted) ** 2))
        ss_tot = float(np.sum((target - target.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot
        vif_rows.append({"predictor": name, "R2_from_other_predictors": r2, "VIF": 1.0 / (1.0 - r2)})
    return corr, pd.DataFrame(vif_rows), float(np.linalg.cond(x))


def main() -> None:
    for p in [OUT, FIT, TABLES, AUDIT]:
        p.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / "data" / "derived" / "hift_long_complete_case.csv")
    d = duration_data(d)

    format_summary = d.groupby("workout", observed=True).duration_min.agg(["mean", "std", "min", "max"]).reset_index()
    format_summary.columns = ["workout", "mean_min", "sd_min", "min_min", "max_min"]
    format_summary.to_csv(TABLES / "workout_duration_summary.csv", index=False, float_format="%.12g")

    wb = pd.read_excel(ROOT / "data" / "raw" / "DB (1).xlsx", sheet_name="DB")
    ids = sorted(d.id.astype(int).unique())
    wb = wb[wb.ID.astype(int).isin(ids)].copy()
    frac = wb.loc[(wb.RD_EM % 1) != 0, "RD_EM"].value_counts().sort_index()
    fractional = pd.DataFrame({"emom_rounds": frac.index.astype(float), "frequency": frac.values.astype(int)})
    fractional.to_csv(TABLES / "fractional_emom_rounds.csv", index=False)
    pd.DataFrame({"emom_rounds": wb.RD_EM.value_counts().sort_index().index.astype(float),
                  "frequency": wb.RD_EM.value_counts().sort_index().values.astype(int)}).to_csv(
        TABLES / "all_emom_round_frequencies.csv", index=False)

    corr, vif, condition_number = collinearity(d)
    corr.to_csv(TABLES / "duration_collinearity_correlation.csv")
    vif.to_csv(TABLES / "duration_collinearity_vif.csv", index=False)

    lookup = {v: i + 1 for i, v in enumerate(range(5, 11))}
    ids = sorted(d.id.astype(int).unique())
    idx = {pid: i + 1 for i, pid in enumerate(ids)}
    x = np.column_stack([
        d.workout.eq("FT").astype(float),
        d.workout.eq("EMOM").astype(float),
        d.work_repetitions_z.to_numpy(float),
        d.duration_z.to_numpy(float),
    ])
    stan_data = {
        "N": len(d), "J": len(ids), "K": 6, "P": 4,
        "y": d.rpe.astype(int).map(lookup).to_numpy(int),
        "participant": d.id.astype(int).map(idx).to_numpy(int), "X": x,
        "beta_prior_sd": [0.75, 0.75, 0.50, 0.50],
        "person_prior_sd": 1.25, "prior_only": 0,
    }
    set_cmdstan_path(str(Path.home() / ".cmdstan" / "cmdstan-2.36.0"))
    model = CmdStanModel(exe_file=str(ROOT / "analysis" / "models" / "ordinal_calibrated"))
    fit = model.sample(data=stan_data, chains=4, parallel_chains=4,
                       iter_warmup=2000, iter_sampling=2000, seed=SEED,
                       adapt_delta=0.99, max_treedepth=15, inits=0,
                       output_dir=str(FIT), show_progress=False, refresh=100)
    beta = fit.stan_variable("beta")
    result = {
        "outcome": "RPE", "model": "relaxed_primary_plus_duration",
        "prior_specification": {
            "workout_FT_EMOM": "Normal(0, 0.75)",
            "work_z": "Normal(0, 0.50)",
            "duration_z": "Normal(0, 0.50)",
            "cutpoints": "Normal(0, 2.50)",
            "participant_sd": "Half-Normal(0, 1.25)",
        },
        "duration_standardization": {"mean_min": float(d.duration_min.mean()), "sd_min": float(d.duration_min.std(ddof=1)), "n_session_rows": int(len(d))},
        "sigma_person": q(fit.stan_variable("sigma_person")),
        "vpc": q(fit.stan_variable("vpc")),
        "vpc_change_from_relaxed_primary_median": float(np.median(fit.stan_variable("vpc")) - BASELINE_VPC["median"]),
        "coefficients": {name: q(beta[:, i]) for i, name in enumerate(["FT", "EMOM", "work_z", "duration_z"])},
        "collinearity": {"condition_number": condition_number,
                          "duration_workout_correlations": corr.loc["duration_z", ["FT", "EMOM"]].to_dict(),
                          "duration_work_correlation": float(corr.loc["duration_z", "work_z"]),
                          "vif": vif.set_index("predictor").VIF.to_dict()},
        "diagnostics": diagnostics(fit),
        "full_sample_relaxed_primary_vpc": BASELINE_VPC,
    }
    (OUT / "summaries" ).mkdir(exist_ok=True)
    (OUT / "summaries" / "comment05_duration_rpe.json").write_text(json.dumps(result, indent=2) + "\n")

    report = f"""# Reviewer #1 Comment 05 — duration-adjusted session RPE

## Duration audit

| Format | Mean (min) | SD (min) | Minimum | Maximum |
|---|---:|---:|---:|---:|
"""
    for row in format_summary.itertuples():
        report += f"| {row.workout} | {row.mean_min:.2f} | {row.sd_min:.2f} | {row.min_min:.2f} | {row.max_min:.2f} |\n"
    report += f"""

AMRAP duration was fixed at 12.00 min. FT duration used recorded completion time divided by 60. EMOM nominal duration was calculated as recorded rounds × 3 min. Fractional EMOM round values were observed as: {', '.join(f'{float(r.emom_rounds):g} rounds ({int(r.frequency)})' for r in fractional.itertuples())}. These fractional values are recorded workload/density values; the workbook does not verify that they represent exact elapsed clock time.

The source article reports three workouts with three days of rest and its Discussion describes FT as the second workout relative to AMRAP, but it does not explicitly establish that the same fixed order was used for every participant. The duration-adjusted analysis therefore does not assume randomization or a universally identical sequence. Any remaining sequence effect may be confounded with workout contrasts. Source: Oliver-López et al. (2025), PeerJ 13:e19265, DOI 10.7717/peerj.19265.

## Duration-adjusted relaxed RPE model

The model retained FT and EMOM indicators, prescribed work, and participant random intercepts and added standardized session duration. The coefficient prior was Normal(0, 0.50); other relaxed primary priors were unchanged. Duration was standardized across all 75 session rows (mean {d.duration_min.mean():.6f} min; SD {d.duration_min.std(ddof=1):.6f} min).

- Participant SD: {result['sigma_person']['median']:.6f} ({result['sigma_person']['q025']:.6f}–{result['sigma_person']['q975']:.6f}).
- VPC: {result['vpc']['median']:.6f} ({result['vpc']['q025']:.6f}–{result['vpc']['q975']:.6f}).
- Change in VPC median from relaxed primary: {result['vpc_change_from_relaxed_primary_median']:+.6f}.
- FT coefficient: {result['coefficients']['FT']['median']:.6f} ({result['coefficients']['FT']['q025']:.6f}–{result['coefficients']['FT']['q975']:.6f}).
- EMOM coefficient: {result['coefficients']['EMOM']['median']:.6f} ({result['coefficients']['EMOM']['q025']:.6f}–{result['coefficients']['EMOM']['q975']:.6f}).
- Prescribed-work coefficient: {result['coefficients']['work_z']['median']:.6f} ({result['coefficients']['work_z']['q025']:.6f}–{result['coefficients']['work_z']['q975']:.6f}).
- Duration coefficient: {result['coefficients']['duration_z']['median']:.6f} ({result['coefficients']['duration_z']['q025']:.6f}–{result['coefficients']['duration_z']['q975']:.6f}).

Collinearity diagnostics are in `tables/duration_collinearity_correlation.csv` and `tables/duration_collinearity_vif.csv`. Duration correlated with FT = {corr.loc['duration_z','FT']:.6f}, EMOM = {corr.loc['duration_z','EMOM']:.6f}, work = {corr.loc['duration_z','work_z']:.6f}; the design-matrix condition number was {condition_number:.6f}. The duration coefficient is an exploratory conditional association, not a causal effect, and nominal EMOM duration is uncertain because its duration is derived from fractional round values.

Sampler diagnostics: max R-hat {result['diagnostics']['max_rhat']:.6f}, minimum bulk ESS {result['diagnostics']['min_ess_bulk']:.2f}, minimum tail ESS {result['diagnostics']['min_ess_tail']:.2f}, divergences {result['diagnostics']['divergences']}, max-treedepth hits {result['diagnostics']['treedepth_hits']}, minimum E-BFMI {result['diagnostics']['minimum_ebfmi']:.6f}.

The reproducible script is `analysis/22_comment05_duration_rpe.py`; numerical outputs are in `tables/workout_duration_summary.csv`, `tables/fractional_emom_rounds.csv`, `tables/duration_collinearity_correlation.csv`, `tables/duration_collinearity_vif.csv`, and `summaries/comment05_duration_rpe.json`. No unrelated model was refitted and no supplementary table was created.
"""
    AUDIT.mkdir(exist_ok=True)
    (AUDIT / "comment05_duration_rpe_report.md").write_text(report)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
