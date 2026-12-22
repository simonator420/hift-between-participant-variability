#!/usr/bin/env python3
"""Local cumulative Jensen--Shannon power-scaling diagnostics.

This script uses the alpha=1 corrected posterior draws and the separately stored
top-level log-prior and observation log-likelihood contributions.  Perturbed
posteriors are estimated with Pareto-smoothed importance sampling (PSIS).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import from_csv


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision" / "power_scaling_audit"
FIT_ROOT = OUT / "fits"
TABLE_ROOT = OUT / "tables"
SUMMARY_ROOT = OUT / "summaries"
DELTA = 0.01
ALPHAS_LOCAL = (1.0 / (1.0 + DELTA), 1.0 + DELTA)


def load_fit(fit_name: str):
    manifest = FIT_ROOT / fit_name / "csv_manifest.json"
    files = json.loads(manifest.read_text())["csv_files"]
    return from_csv(files)


def load_fit_module():
    path = ROOT / "analysis" / "15_corrected_power_scaling.py"
    spec = importlib.util.spec_from_file_location("corrected_power_scaling", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.exp(x - m).sum()))


# Standalone NumPy implementation of the PSIS tail smoothing used by ArviZ
# (arviz.stats.stats.psislw, ArviZ 0.23.4), following Vehtari et al. (2024).
def gpdfit(ary: np.ndarray) -> tuple[float, float]:
    prior_bs = 3
    prior_k = 10
    n = len(ary)
    m_est = 30 + int(n**0.5)
    b_ary = 1 - np.sqrt(m_est / (np.arange(1, m_est + 1, dtype=float) - 0.5))
    b_ary /= prior_bs * ary[int(n / 4 + 0.5) - 1]
    b_ary += 1 / ary[-1]
    k_ary = np.log1p(-b_ary[:, None] * ary).mean(axis=1)
    len_scale = n * (np.log(-(b_ary / k_ary)) - k_ary - 1)
    weights = 1 / np.exp(len_scale - len_scale[:, None]).sum(axis=1)
    keep = weights >= 10 * np.finfo(float).eps
    weights = weights[keep]
    b_ary = b_ary[keep]
    weights /= weights.sum()
    b_post = np.sum(b_ary * weights)
    k_post = np.log1p(-b_post * ary).mean()
    sigma = -k_post / b_post
    k_post = (n * k_post + prior_k * 0.5) / (n + prior_k)
    return float(k_post), float(sigma)


def gpinv(probs: np.ndarray, kappa: float, sigma: float) -> np.ndarray:
    x = np.full_like(probs, np.nan, dtype=float)
    if sigma <= 0:
        return x
    ok = (probs > 0) & (probs < 1)
    if abs(kappa) < np.finfo(float).eps:
        x[ok] = -np.log1p(-probs[ok])
    else:
        x[ok] = np.expm1(-kappa * np.log1p(-probs[ok])) / kappa
    x *= sigma
    x[probs == 0] = 0
    x[probs == 1] = np.inf if kappa >= 0 else -sigma / kappa
    return x


def psis_smooth(log_weights: np.ndarray, reff: float = 1.0):
    x = np.asarray(log_weights, dtype=float).copy()
    n = len(x)
    cutoff_ind = -int(np.ceil(min(n / 5.0, 3 * (n / reff) ** 0.5))) - 1
    cutoffmin = np.log(np.finfo(float).tiny)
    x -= np.max(x)
    order = np.argsort(x)
    xcutoff = max(x[order[cutoff_ind]], cutoffmin)
    exp_cutoff = np.exp(xcutoff)
    tail_idx = np.where(x > xcutoff)[0]
    tail = x[tail_idx]
    if len(tail) <= 4:
        k = np.inf
    else:
        tail_order = np.argsort(tail)
        excess = np.exp(tail) - exp_cutoff
        k, sigma = gpdfit(excess[tail_order])
        if np.isfinite(k):
            probs = np.arange(0.5, len(tail)) / len(tail)
            smooth = np.log(gpinv(probs, k, sigma) + exp_cutoff)
            x[tail_idx[tail_order]] = smooth
            x[x > 0] = 0
    x -= logsumexp(x)
    return x, float(k)


def _cjs_one_direction(
    draws: np.ndarray, base_weights: np.ndarray, perturbed_weights: np.ndarray
) -> float:
    idx = np.argsort(draws)
    x = np.asarray(draws, dtype=float)[idx]
    wp = np.asarray(base_weights, dtype=float)[idx]
    wq = np.asarray(perturbed_weights, dtype=float)[idx]
    widths = np.diff(x)
    if len(widths) == 0 or np.all(widths == 0):
        return 0.0
    p = np.cumsum(wp / wp.sum())[:-1]
    q = np.cumsum(wq / wq.sum())[:-1]
    p_int = float(np.sum(p * widths))
    q_int = float(np.sum(q * widths))
    midpoint = 0.5 * (p + q)
    p_term = np.zeros_like(p)
    q_term = np.zeros_like(q)
    p_positive = p > 0
    q_positive = q > 0
    p_term[p_positive] = p[p_positive] * np.log2(
        p[p_positive] / midpoint[p_positive]
    )
    q_term[q_positive] = q[q_positive] * np.log2(
        q[q_positive] / midpoint[q_positive]
    )
    cjs_pq = float(np.sum(widths * p_term)) + 0.5 / np.log(2) * (q_int - p_int)
    cjs_qp = float(np.sum(widths * q_term)) + 0.5 / np.log(2) * (p_int - q_int)
    bound = p_int + q_int
    if bound <= 0:
        return 0.0
    return float(np.sqrt(max(0.0, (cjs_pq + cjs_qp) / bound)))


def cjs_distance(draws: np.ndarray, perturbed_weights: np.ndarray) -> float:
    """Normalised, symmetrised, metric and sign-invariant CJS distance."""
    base = np.full(len(draws), 1.0 / len(draws))
    forward = _cjs_one_direction(draws, base, perturbed_weights)
    reflected = _cjs_one_direction(-np.asarray(draws), base, perturbed_weights)
    return max(forward, reflected)


def weighted_quantile(x: np.ndarray, weights: np.ndarray, probs=(0.025, 0.5, 0.975)):
    idx = np.argsort(x)
    xs = np.asarray(x, dtype=float)[idx]
    ws = np.asarray(weights, dtype=float)[idx]
    cdf = np.cumsum(ws / ws.sum())
    return np.interp(probs, cdf, xs)


def relative_efficiency(fit) -> float:
    summary = fit.summary()
    ess = np.asarray(summary["ESS_bulk"], dtype=float)
    n = fit.num_draws_sampling * fit.chains
    return float(np.clip(np.nanmin(ess) / n, 0.01, 1.0))


def validate_cjs() -> dict:
    rng = np.random.default_rng(20261128)
    x = rng.normal(size=2000)
    w = np.exp(0.08 * x)
    w /= w.sum()
    d = cjs_distance(x, w)
    return {
        "identical_weights_distance": cjs_distance(x, np.full(len(x), 1 / len(x))),
        "test_distance": d,
        "reflected_distance": cjs_distance(-x, w),
        "positive_affine_distance": cjs_distance(3.0 * x + 7.0, w),
        "reflection_invariance_abs_error": abs(d - cjs_distance(-x, w)),
        "positive_affine_invariance_abs_error": abs(d - cjs_distance(3.0 * x + 7.0, w)),
        "implementation_basis": (
            "Direct NumPy port of the same-draw weighted-ECDF branch in "
            "priorsense R/cjs.R, with the normalisation in Kallioinen et al. Eq. 7."
        ),
        "r_runtime_available": False,
    }


def main() -> None:
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    fit_module = load_fit_module()
    rows = []
    validation_rows = []

    for specification in ("calibrated", "relaxed"):
        for outcome in ("RPE", "Lactate"):
            base_name = f"{outcome.lower()}_{specification}_prior_posterior_alpha_1.00"
            fit = load_fit(base_name)
            draws_by_parameter = fit_module.parameter_draws(fit, outcome)
            log_components = {
                "prior": fit.stan_variable("log_prior_top"),
                "likelihood": fit.stan_variable("log_likelihood"),
            }
            reff = relative_efficiency(fit)

            local_weights = {}
            for component, log_component in log_components.items():
                local_weights[component] = {}
                diagnostics = {}
                for alpha in ALPHAS_LOCAL:
                    logw, pareto_k = psis_smooth((alpha - 1.0) * log_component, reff)
                    weights = np.exp(logw)
                    local_weights[component][alpha] = weights
                    diagnostics[alpha] = {
                        "pareto_k": pareto_k,
                        "importance_ess": float(1.0 / np.sum(weights**2)),
                        "max_weight": float(np.max(weights)),
                    }
                lower, upper = ALPHAS_LOCAL
                for parameter, draws in draws_by_parameter.items():
                    d_lower = cjs_distance(draws, local_weights[component][lower])
                    d_upper = cjs_distance(draws, local_weights[component][upper])
                    d_cjs = (d_lower + d_upper) / (2 * np.log2(1 + DELTA))
                    rows.append(
                        {
                            "outcome": outcome,
                            "specification": specification,
                            "component_scaled": component,
                            "parameter": parameter,
                            "delta": DELTA,
                            "alpha_lower": lower,
                            "alpha_upper": upper,
                            "cjs_lower": d_lower,
                            "cjs_upper": d_upper,
                            "D_CJS": d_cjs,
                            "reference_threshold": 0.05,
                            "above_reference": d_cjs >= 0.05,
                            "relative_mcmc_efficiency": reff,
                            "pareto_k_lower": diagnostics[lower]["pareto_k"],
                            "pareto_k_upper": diagnostics[upper]["pareto_k"],
                            "importance_ess_lower": diagnostics[lower]["importance_ess"],
                            "importance_ess_upper": diagnostics[upper]["importance_ess"],
                            "max_weight_lower": diagnostics[lower]["max_weight"],
                            "max_weight_upper": diagnostics[upper]["max_weight"],
                        }
                    )

            # Validate importance reweighting against the explicitly refitted
            # alpha=0.75 and alpha=1.25 posterior sequences.
            for component, log_component in log_components.items():
                for alpha in (0.75, 1.25):
                    logw, pareto_k = psis_smooth((alpha - 1.0) * log_component, reff)
                    weights = np.exp(logw)
                    analysis = (
                        "prior_power_posterior"
                        if component == "prior"
                        else "likelihood_power_posterior"
                    )
                    refit_name = (
                        f"{outcome.lower()}_{specification}_{'prior' if component == 'prior' else 'likelihood'}_posterior_alpha_{alpha:.2f}"
                    )
                    refit = load_fit(refit_name)
                    refit_draws = fit_module.parameter_draws(refit, outcome)
                    for parameter, base_draws in draws_by_parameter.items():
                        iw_q = weighted_quantile(base_draws, weights)
                        refit_q = np.quantile(refit_draws[parameter], (0.025, 0.5, 0.975))
                        validation_rows.append(
                            {
                                "outcome": outcome,
                                "specification": specification,
                                "component_scaled": component,
                                "analysis": analysis,
                                "alpha": alpha,
                                "parameter": parameter,
                                "pareto_k": pareto_k,
                                "iw_q025": iw_q[0],
                                "iw_median": iw_q[1],
                                "iw_q975": iw_q[2],
                                "refit_q025": refit_q[0],
                                "refit_median": refit_q[1],
                                "refit_q975": refit_q[2],
                                "median_abs_difference": abs(iw_q[1] - refit_q[1]),
                            }
                        )

    pd.DataFrame(rows).to_csv(TABLE_ROOT / "D_CJS_prior_and_likelihood.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(
        TABLE_ROOT / "importance_reweighting_refit_validation.csv", index=False
    )
    validation = validate_cjs()
    (SUMMARY_ROOT / "cjs_implementation_validation.json").write_text(
        json.dumps(validation, indent=2) + "\n"
    )
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Wrote CJS diagnostics to {OUT}")


if __name__ == "__main__":
    main()
