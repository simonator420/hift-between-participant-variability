#!/usr/bin/env python3
"""Correct prior/likelihood power-scaling for the primary HIFT models.

The original power-scaled fits are intentionally left untouched.  New fits and
derived outputs are written below revision/power_scaling_audit.  In accordance
with Kallioinen et al. (2024), only top-level priors are prior-powered; the
conditional standard-normal distribution of the non-centred participant effects
is never powered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel, from_csv, set_cmdstan_path


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "analysis" / "models"
OUT = ROOT / "revision" / "power_scaling_audit"
FIT_ROOT = OUT / "fits"
TABLE_ROOT = OUT / "tables"
SUMMARY_ROOT = OUT / "summaries"
POWERS = (0.50, 0.75, 1.00, 1.25, 1.50)
RPE_LEVELS = np.arange(5, 11)
SEED = 20261114
MAX_TREEDEPTH = 15


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def quantiles(x: np.ndarray) -> dict[str, float]:
    z = np.quantile(np.asarray(x, dtype=float), (0.025, 0.5, 0.975))
    return {"q025": float(z[0]), "median": float(z[1]), "q975": float(z[2])}


def common_data(d: pd.DataFrame):
    ids = sorted(d.id.astype(int).unique().tolist())
    lookup = {pid: i + 1 for i, pid in enumerate(ids)}
    participant = d.id.map(lookup).to_numpy(int)
    ft = (d.workout == "FT").astype(float).to_numpy()
    emom = (d.workout == "EMOM").astype(float).to_numpy()
    work = d.work_repetitions_z.to_numpy(float)
    return ids, participant, ft, emom, work


def rpe_data(
    d: pd.DataFrame,
    specification: str,
    prior_power: float,
    likelihood_power: float,
    prior_only: int,
) -> dict:
    ids, participant, ft, emom, work = common_data(d)
    level_lookup = {v: i + 1 for i, v in enumerate(RPE_LEVELS)}
    return {
        "N": len(d),
        "J": len(ids),
        "K": len(RPE_LEVELS),
        "P": 3,
        "y": d.rpe.astype(int).map(level_lookup).to_numpy(int),
        "participant": participant,
        "X": np.column_stack((ft, emom, work)),
        "beta_prior_sd": [0.75, 0.75, 0.50],
        "person_prior_sd": 1.25 if specification == "relaxed" else 0.75,
        "prior_power": prior_power,
        "likelihood_power": likelihood_power,
        "prior_only": prior_only,
    }


def lactate_data(
    d: pd.DataFrame,
    specification: str,
    prior_power: float,
    likelihood_power: float,
    prior_only: int,
) -> dict:
    ids, participant, ft, emom, work = common_data(d)
    log_pre = np.log(d.lactate_pre)
    baseline = ((log_pre - log_pre.mean()) / log_pre.std(ddof=1)).to_numpy()
    relaxed = specification == "relaxed"
    return {
        "N": len(d),
        "J": len(ids),
        "P": 4,
        "y_log": np.log(d.lactate_post).to_numpy(),
        "participant": participant,
        "X": np.column_stack((ft, emom, work, baseline)),
        "alpha_prior_mean": float(np.log(10)),
        "alpha_prior_sd": 0.50 if relaxed else 0.20,
        "beta_prior_sd": (
            [0.40, 0.40, 0.30, 0.30]
            if relaxed
            else [0.15, 0.15, 0.10, 0.10]
        ),
        "person_prior_sd": 0.40 if relaxed else 0.15,
        "residual_prior_sd": 0.50 if relaxed else 0.20,
        "prior_power": prior_power,
        "likelihood_power": likelihood_power,
        "prior_only": prior_only,
    }


def parameter_draws(fit, outcome: str) -> dict[str, np.ndarray]:
    beta = fit.stan_variable("beta")
    if outcome == "RPE":
        cuts = fit.stan_variable("cutpoints")
        out = {
            "VPC": fit.stan_variable("vpc"),
            "participant_SD": fit.stan_variable("sigma_person"),
            "FT_effect": beta[:, 0],
            "EMOM_effect": beta[:, 1],
            "work_effect": beta[:, 2],
        }
        out.update({f"cutpoint_{i + 1}": cuts[:, i] for i in range(cuts.shape[1])})
        return out
    return {
        "VPC": fit.stan_variable("vpc"),
        "participant_SD": fit.stan_variable("sigma_person"),
        "residual_SD": fit.stan_variable("sigma_residual"),
        "log_intercept": fit.stan_variable("alpha"),
        "FT_effect": beta[:, 0],
        "EMOM_effect": beta[:, 1],
        "work_effect": beta[:, 2],
        "baseline_effect": beta[:, 3],
    }


def aggregate_diagnostics(fit) -> dict[str, float | int]:
    summary = fit.summary()
    rhat = np.asarray(summary["R_hat"], dtype=float)
    ess_bulk = np.asarray(summary["ESS_bulk"], dtype=float)
    ess_tail = np.asarray(summary["ESS_tail"], dtype=float)
    method = fit.method_variables()
    divergent = np.asarray(method["divergent__"])
    treedepth = np.asarray(method["treedepth__"])
    energy = np.asarray(method["energy__"], dtype=float)
    if energy.ndim == 1:
        energy = energy[:, None]
    bfmi = []
    for chain in range(energy.shape[1]):
        e = energy[:, chain]
        bfmi.append(float(np.mean(np.diff(e) ** 2) / np.var(e, ddof=1)))
    return {
        "max_rhat": float(np.nanmax(rhat)),
        "min_ess_bulk": float(np.nanmin(ess_bulk)),
        "min_ess_tail": float(np.nanmin(ess_tail)),
        "divergences": int(divergent.sum()),
        "max_treedepth_observed": int(treedepth.max()),
        "treedepth_hits": int((treedepth >= MAX_TREEDEPTH).sum()),
        "min_ebfmi": float(np.min(bfmi)),
    }


def fit_or_resume(model, data: dict, fit_name: str, quick: bool):
    fit_dir = FIT_ROOT / fit_name
    fit_dir.mkdir(parents=True, exist_ok=True)
    manifest = fit_dir / "csv_manifest.json"
    if manifest.exists():
        csv_files = json.loads(manifest.read_text())["csv_files"]
        if len(csv_files) == 4 and all(Path(p).exists() for p in csv_files):
            print(f"RESUME {fit_name}", flush=True)
            return from_csv(csv_files)

    iterations = 500 if quick else 2000
    print(f"FIT    {fit_name}", flush=True)
    fit = model.sample(
        data=data,
        chains=4,
        parallel_chains=4,
        iter_warmup=iterations,
        iter_sampling=iterations,
        seed=SEED,
        adapt_delta=0.99,
        max_treedepth=MAX_TREEDEPTH,
        inits=0,
        output_dir=str(fit_dir),
        show_progress=False,
        refresh=100,
    )
    manifest.write_text(
        json.dumps({"fit_name": fit_name, "csv_files": fit.runset.csv_files}, indent=2)
        + "\n"
    )
    return fit


def add_result(
    rows: list[dict],
    diagnostic_rows: list[dict],
    fit,
    *,
    outcome: str,
    specification: str,
    analysis: str,
    alpha: float,
    fit_name: str,
) -> None:
    diagnostic = aggregate_diagnostics(fit)
    diagnostic_rows.append(
        {
            "fit_name": fit_name,
            "outcome": outcome,
            "specification": specification,
            "analysis": analysis,
            "alpha": alpha,
            **diagnostic,
        }
    )
    for parameter, values in parameter_draws(fit, outcome).items():
        rows.append(
            {
                "fit_name": fit_name,
                "outcome": outcome,
                "specification": specification,
                "analysis": analysis,
                "alpha": alpha,
                "parameter": parameter,
                **quantiles(values),
                **diagnostic,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use 500 warmup and 500 sampling iterations per chain (testing only).",
    )
    args = parser.parse_args()

    for path in (FIT_ROOT, TABLE_ROOT, SUMMARY_ROOT):
        path.mkdir(parents=True, exist_ok=True)
    set_cmdstan_path(str(Path.home() / ".cmdstan" / "cmdstan-2.36.0"))

    data_path = ROOT / "data" / "derived" / "hift_long_complete_case.csv"
    d = pd.read_csv(data_path)
    model_paths = {
        "RPE": MODEL_DIR / "ordinal_power_scaling_corrected.stan",
        "Lactate": MODEL_DIR / "log_lactate_power_scaling_corrected.stan",
    }
    models = {key: CmdStanModel(stan_file=str(path)) for key, path in model_paths.items()}
    data_functions = {"RPE": rpe_data, "Lactate": lactate_data}

    rows: list[dict] = []
    diagnostic_rows: list[dict] = []
    for specification in ("calibrated", "relaxed"):
        for outcome in ("RPE", "Lactate"):
            model = models[outcome]
            data_fn = data_functions[outcome]

            # Corrected prior-power posterior sequence and matching prior-only sequence.
            posterior_fits: dict[float, object] = {}
            for alpha in POWERS:
                fit_name = (
                    f"{outcome.lower()}_{specification}_prior_posterior_alpha_{alpha:.2f}"
                )
                fit = fit_or_resume(
                    model,
                    data_fn(d, specification, alpha, 1.0, 0),
                    fit_name,
                    args.quick,
                )
                posterior_fits[alpha] = fit
                add_result(
                    rows,
                    diagnostic_rows,
                    fit,
                    outcome=outcome,
                    specification=specification,
                    analysis="prior_power_posterior",
                    alpha=alpha,
                    fit_name=fit_name,
                )

                prior_name = (
                    f"{outcome.lower()}_{specification}_prior_only_alpha_{alpha:.2f}"
                )
                prior_fit = fit_or_resume(
                    model,
                    data_fn(d, specification, alpha, 1.0, 1),
                    prior_name,
                    args.quick,
                )
                add_result(
                    rows,
                    diagnostic_rows,
                    prior_fit,
                    outcome=outcome,
                    specification=specification,
                    analysis="prior_power_prior_only",
                    alpha=alpha,
                    fit_name=prior_name,
                )

            # The alpha=1 fit is shared because both perturbations reduce to the base model.
            base_fit = posterior_fits[1.0]
            add_result(
                rows,
                diagnostic_rows,
                base_fit,
                outcome=outcome,
                specification=specification,
                analysis="likelihood_power_posterior",
                alpha=1.0,
                fit_name=(
                    f"{outcome.lower()}_{specification}_prior_posterior_alpha_1.00"
                ),
            )
            for alpha in (0.50, 0.75, 1.25, 1.50):
                fit_name = (
                    f"{outcome.lower()}_{specification}_likelihood_posterior_alpha_{alpha:.2f}"
                )
                fit = fit_or_resume(
                    model,
                    data_fn(d, specification, 1.0, alpha, 0),
                    fit_name,
                    args.quick,
                )
                add_result(
                    rows,
                    diagnostic_rows,
                    fit,
                    outcome=outcome,
                    specification=specification,
                    analysis="likelihood_power_posterior",
                    alpha=alpha,
                    fit_name=fit_name,
                )

    results = pd.DataFrame(rows)
    diagnostics = pd.DataFrame(diagnostic_rows).drop_duplicates("fit_name")
    results.to_csv(TABLE_ROOT / "corrected_power_scaling_all_parameters.csv", index=False)
    diagnostics.to_csv(TABLE_ROOT / "mcmc_diagnostics.csv", index=False)

    s2_parameters = {
        "RPE": ["VPC", "participant_SD", "FT_effect", "EMOM_effect", "work_effect"],
        "Lactate": [
            "VPC",
            "participant_SD",
            "residual_SD",
            "log_intercept",
            "FT_effect",
            "EMOM_effect",
            "work_effect",
            "baseline_effect",
        ],
    }
    s2 = pd.concat(
        [
            results[
                (results.outcome == outcome)
                & results.parameter.isin(parameters)
            ]
            for outcome, parameters in s2_parameters.items()
        ],
        ignore_index=True,
    )
    s2.to_csv(TABLE_ROOT / "S2_Table_corrected_power_scaling.csv", index=False)

    metadata = {
        "quick": args.quick,
        "powers": list(POWERS),
        "mcmc": {
            "chains": 4,
            "parallel_chains": 4,
            "iter_warmup": 500 if args.quick else 2000,
            "iter_sampling": 500 if args.quick else 2000,
            "adapt_delta": 0.99,
            "max_treedepth": MAX_TREEDEPTH,
            "seed": SEED,
        },
        "data": {"path": str(data_path.relative_to(ROOT)), "sha256": sha256(data_path)},
        "models": {
            key: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
            for key, path in model_paths.items()
        },
        "prior_power_scope": "top-level priors only",
        "random_effect_distribution_powered": False,
        "likelihood_power_scope": "observation likelihood only",
    }
    (SUMMARY_ROOT / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote corrected outputs to {OUT}")


if __name__ == "__main__":
    main()
