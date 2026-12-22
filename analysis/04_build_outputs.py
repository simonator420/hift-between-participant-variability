#!/usr/bin/env python3
"""Build manuscript tables, figures, diagnostics, and a concise analysis report."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cmdstanpy import from_csv


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SUM = OUT / "summaries"
FIG = OUT / "figures"
DIAG = OUT / "diagnostics"
TABLE = OUT / "tables"
PRIMARY = [
    "rpe_ordinal_complete", "lactate_gaussian_complete", "cmj_gaussian_complete",
    "hr_mean_gaussian_complete", "hr_max_gaussian_complete", "hrv_gaussian_complete",
]
LABELS = {
    "rpe_ordinal_complete": "RPE",
    "lactate_gaussian_complete": "Blood lactate",
    "cmj_gaussian_complete": "CMJ",
    "hr_mean_gaussian_complete": "Mean HR",
    "hr_max_gaussian_complete": "Maximum HR",
    "hrv_gaussian_complete": "HRV",
}


def load(name: str) -> dict:
    return json.loads((SUM / f"{name}.json").read_text())


def latest_fit(name: str):
    files = list((OUT / "fits" / name).glob("*.csv"))
    groups: dict[str, list[Path]] = {}
    for f in files:
        m = re.search(r"-(\d{14})_[1-4]\.csv$", f.name)
        if m:
            groups.setdefault(m.group(1), []).append(f)
    complete = {stamp: fs for stamp, fs in groups.items() if len(fs) == 4}
    stamp = max(complete)
    return from_csv([str(x) for x in sorted(complete[stamp])])


def fmt(q: dict, digits: int = 2) -> str:
    return f"{q['median']:.{digits}f} ({q['q025']:.{digits}f} to {q['q975']:.{digits}f})"


def rebuild_master_summary() -> pd.DataFrame:
    rows = []
    for p in sorted(SUM.glob("*.json")):
        d = json.loads(p.read_text())
        if "sigma_person_model_scale" not in d:
            continue
        rows.append({
            "model": d["model"], "outcome": d["outcome"], "family": d["family"],
            "n": d["n_observations"], "participants": d["n_participants"],
            "sigma_median": d["sigma_person_model_scale"]["median"],
            "sigma_q025": d["sigma_person_model_scale"]["q025"],
            "sigma_q975": d["sigma_person_model_scale"]["q975"],
            "vpc_median": d["vpc"]["median"], "vpc_q025": d["vpc"]["q025"],
            "vpc_q975": d["vpc"]["q975"], **d["diagnostics"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(TABLE / "all_model_summary.csv", index=False)
    return df


def table1(d: pd.DataFrame) -> None:
    p = d.drop_duplicates("id")
    specs = [
        ("Age, years", "age_years"), ("Height, cm", "height_cm"),
        ("Body mass, kg", "body_mass_kg"), ("Push-press 1RM, kg", "push_press_1rm_kg"),
        ("Push-press 1RM/body mass", "relative_push_press"),
        ("Functional-fitness experience, months", "experience_months"),
        ("AMRAP repetitions", "work_repetitions"), ("FT completion time, s", "ft_time_seconds"),
    ]
    rows = [{"Characteristic": "Sex", "Mean (SD) or n": "15 men; 10 women", "Range": "–"}]
    for label, col in specs:
        x = p[col]
        rows.append({
            "Characteristic": label, "Mean (SD) or n": f"{x.mean():.1f} ({x.std(ddof=1):.1f})",
            "Range": f"{x.min():.1f}–{x.max():.1f}",
        })
    pd.DataFrame(rows).to_csv(TABLE / "table1_participant_characteristics.csv", index=False)


def table2() -> pd.DataFrame:
    rows = []
    for name in PRIMARY:
        d = load(name)
        sigma = d.get("sigma_person_outcome_scale", d["sigma_person_model_scale"])
        scale = "latent logistic" if name.startswith("rpe") else d["response_unit"]
        rows.append({
            "Outcome": LABELS[name], "Participant SD scale": scale,
            "Participant SD posterior median (95% CrI)": fmt(sigma),
            "VPC posterior median (95% CrI)": fmt(d["vpc"]),
        })
    out = pd.DataFrame(rows)
    out.to_csv(TABLE / "table2_principal_estimands.csv", index=False)
    return out


def sensitivity_table() -> pd.DataFrame:
    names = [
        "rpe_ordinal_complete", "rpe_ordinal_all_available", "rpe_gaussian_complete",
        "rpe_ordinal_no_work", "rpe_ordinal_experience", "rpe_ordinal_wide_prior",
        "rpe_ordinal_sex", "rpe_ordinal_strength", "lactate_gaussian_complete",
        "lactate_gaussian_all_available", "lactate_student_t_complete",
        "lactate_gaussian_no_work", "lactate_gaussian_experience",
        "lactate_gaussian_wide_prior", "lactate_gaussian_sex", "lactate_gaussian_strength",
    ]
    rows = []
    for name in names:
        d = load(name)
        rows.append({
            "Model": name, "Participant SD": fmt(d["sigma_person_model_scale"]),
            "VPC": fmt(d["vpc"]), "R-hat max": d["diagnostics"]["max_rhat"],
            "ESS bulk min": d["diagnostics"]["min_ess_bulk"],
            "Divergences": d["diagnostics"]["divergences"],
        })
    out = pd.DataFrame(rows)
    out.to_csv(TABLE / "sensitivity_primary_secondary.csv", index=False)
    return out


def figure1() -> None:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.axis("off")
    xs = [0.16, 0.5, 0.84]
    text = [
        "Public workbook\n28 participant records",
        "3 records with complete\nEMOM outcome block missing\nIDs 11, 3 and 19",
        "Primary complete cohort\n25 participants × 3 formats\n75 observations",
    ]
    colors = ["#DCEAF7", "#F3E5C8", "#DDEEDB"]
    for x, t, c in zip(xs, text, colors):
        ax.text(x, 0.5, t, ha="center", va="center", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.7", fc=c, ec="#555555", lw=1.1))
    for a, b in zip(xs[:-1], xs[1:]):
        ax.annotate("", xy=(b - 0.13, 0.5), xytext=(a + 0.13, 0.5),
                    arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    fig.tight_layout()
    fig.savefig(FIG / "figure1_sample_flow.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ordered_probs(eta: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    logistic = lambda z: 1 / (1 + np.exp(-z))
    cum = logistic(cuts - eta[:, None])
    return np.column_stack([cum[:, 0], np.diff(cum, axis=1), 1 - cum[:, -1]])


def figure2(d: pd.DataFrame) -> None:
    fit = latest_fit("rpe_ordinal_complete")
    beta = fit.stan_variable("beta")
    cuts = fit.stan_variable("cutpoints")
    levels = np.arange(5, 11)
    pop = []
    for j, workout in enumerate(["AMRAP", "FT", "EMOM"]):
        eta = np.zeros(len(beta)) if j == 0 else beta[:, j - 1]
        expected = ordered_probs(eta, cuts) @ levels
        pop.append(np.quantile(expected, [0.025, 0.5, 0.975]))
    pivot = d.pivot(index="id", columns="workout", values="rpe")[["AMRAP", "FT", "EMOM"]]
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    x = np.arange(3)
    for _, row in pivot.iterrows():
        ax.plot(x, row.to_numpy(), color="#9AA4AD", alpha=0.45, lw=0.9)
        ax.scatter(x, row.to_numpy(), color="#65727D", alpha=0.58, s=14)
    med = np.array([a[1] for a in pop]); lo = np.array([a[0] for a in pop]); hi = np.array([a[2] for a in pop])
    ax.errorbar(x, med, yerr=[med - lo, hi - med], fmt="o", ms=8, lw=2.2,
                color="#B1202D", capsize=4, label="Posterior population expectation\nat mean prescribed work")
    ax.set_xticks(x, ["AMRAP", "FT", "EMOM"])
    ax.set_ylabel("Session RPE (CR-10)")
    ax.set_ylim(4.6, 10.4)
    ax.grid(axis="y", color="#DDDDDD", lw=0.7)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "figure2_rpe_profiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure3() -> None:
    labels, med, lo, hi = [], [], [], []
    for name in PRIMARY:
        d = load(name)
        labels.append(LABELS[name]); med.append(d["vpc"]["median"])
        lo.append(d["vpc"]["q025"]); hi.append(d["vpc"]["q975"])
    order = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.errorbar(np.array(med)[order], np.arange(len(order)),
                xerr=[np.array(med)[order] - np.array(lo)[order], np.array(hi)[order] - np.array(med)[order]],
                fmt="o", color="#1C5D85", ecolor="#6F8FA3", capsize=3, lw=2)
    ax.set_yticks(np.arange(len(order)), np.array(labels)[order])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Variance-partition coefficient (posterior median and 95% CrI)")
    ax.grid(axis="x", color="#DDDDDD", lw=0.7)
    fig.tight_layout()
    fig.savefig(FIG / "figure3_participant_heterogeneity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def diagnostic_figure() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=False)
    for ax, name in zip(axes.flat, PRIMARY):
        fit = latest_fit(name)
        all_draws = fit.draws(inc_warmup=False, concat_chains=False)
        sigma_idx = fit.column_names.index("sigma_person")
        draws = all_draws[:, :, sigma_idx]
        for chain in range(draws.shape[1]):
            ax.plot(np.arange(draws.shape[0]), draws[:, chain], lw=0.5, alpha=0.7, label=f"Chain {chain + 1}")
        ax.set_title(LABELS[name])
        ax.set_ylabel("Participant SD")
    axes.flat[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(DIAG / "primary_sigma_traceplots.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def report(master: pd.DataFrame) -> None:
    rpe = load("rpe_ordinal_complete")
    lac = load("lactate_gaussian_complete")
    joint = json.loads((SUM / "joint_rpe_lactate.json").read_text())
    lac_sd = lac["response_scale"]
    def percent_effect(qd):
        return {k: 100 * (np.exp(v * lac_sd) - 1) for k, v in qd.items()}
    ft_pct = percent_effect(lac["coefficients"]["workout_FT"])
    emom_pct = percent_effect(lac["coefficients"]["workout_EMOM"])
    primary_diag = master[master.model.isin(PRIMARY)]
    text = f"""# HIFT Bayesian secondary analysis report

## Analysis status

The complete prespecified model set has been estimated with four chains, 2,000 warm-up iterations and 2,000 retained iterations per chain. The one sensitivity fit that initially exceeded the locked R-hat criterion was rerun with 4,000 warm-up and 4,000 retained iterations. Across the six principal models, maximum R-hat was {primary_diag.max_rhat.max():.4f}, minimum bulk ESS was {primary_diag.min_ess_bulk.min():.0f}, and there were {int(primary_diag.divergences.sum())} divergent transitions.

## Primary result

After workout format and AMRAP-derived prescribed work were included, the participant-level RPE SD was {fmt(rpe['sigma_person_model_scale'])} on the latent logistic scale. The corresponding VPC was {fmt(rpe['vpc'])}. This is compatible with a material general participant-level tendency across the three observed sessions, but the interval remains wide and does not identify stable participant-by-workout responder phenotypes.

Relative to AMRAP, the posterior cumulative-logit coefficient was {fmt(rpe['coefficients']['workout_FT'])} for FT and {fmt(rpe['coefficients']['workout_EMOM'])} for EMOM. The prescribed-work coefficient was {fmt(rpe['coefficients']['work_repetitions_z'])}, with substantial posterior uncertainty.

## Key secondary result

For log post-workout lactate conditional on log baseline, workout and prescribed work, the participant-level SD was {fmt(lac['sigma_person_outcome_scale'], 3)} log units and the VPC was {fmt(lac['vpc'])}. A one-SD participant contrast on the random-intercept scale corresponds approximately to a multiplicative factor of exp({lac['sigma_person_outcome_scale']['median']:.3f}) = {np.exp(lac['sigma_person_outcome_scale']['median']):.2f}.

Relative to AMRAP, the model-implied median lactate difference was {ft_pct['median']:.1f}% (95% CrI {ft_pct['q025']:.1f}% to {ft_pct['q975']:.1f}%) for FT and {emom_pct['median']:.1f}% (95% CrI {emom_pct['q025']:.1f}% to {emom_pct['q975']:.1f}%) for EMOM, conditional on the other model terms.

## Supportive outcomes

The posterior VPCs were {fmt(load('cmj_gaussian_complete')['vpc'])} for CMJ, {fmt(load('hr_mean_gaussian_complete')['vpc'])} for mean HR, {fmt(load('hr_max_gaussian_complete')['vpc'])} for maximum HR and {fmt(load('hrv_gaussian_complete')['vpc'])} for HRV. CMJ and HRV estimates were especially imprecise near the lower boundary; heart-rate outcomes showed large general participant-level components.

## Sensitivity and exploratory analyses

The RPE VPC was {fmt(load('rpe_ordinal_all_available')['vpc'])} using all available observations and {fmt(load('rpe_gaussian_complete')['vpc'])} under the Gaussian approximation. Removing work volume, adding experience, sex or relative strength did not materially alter the central estimate. The wider prior increased the RPE VPC to {fmt(load('rpe_ordinal_wide_prior')['vpc'])}, so the magnitude is meaningfully prior-sensitive at n=25 and this must be reported.

The lactate VPC was {fmt(load('lactate_gaussian_all_available')['vpc'])} with all available observations and {fmt(load('lactate_student_t_complete')['vpc'])} with Student-t residuals. Other covariate and prior checks were close to the primary complete-case estimate.

The exploratory participant-level RPE–lactate correlation was {fmt(joint['rho_rpe_lactate'])}. This interval is too wide to support a useful cross-domain correlation claim and should not be highlighted in the manuscript.

## Prior and posterior predictive checks

The prior predictive distribution covered the observed RPE category range and plausible average lactate values. Its upper tail for individual lactate datasets was very broad (97.5th percentile of the replicated maximum approximately 789 mmol/L), reflecting the heavy-tailed half-Student-t variance prior. This should be documented as a conservative but physiologically diffuse prior choice. Posterior-predictive checks reproduced the observed category frequencies and the location and dispersion of the continuous outcomes. The observed minimum mean-HR value was slightly beyond the central 95% replicated-minimum interval under the Gaussian model; the Student-t sensitivity produced a similar VPC ({fmt(load('hr_mean_student_t_complete')['vpc'])}), so the central heterogeneity interpretation was not driven by that tail observation.

## Interpretation boundary

These random intercepts estimate a general participant-level tendency across one AMRAP, one FT and one EMOM session. They do not separate stable person-by-format response from day-to-day variability or measurement error. Workout effects are also partly entangled with sequence because AMRAP was necessarily first.
"""
    (OUT / "analysis_report.md").write_text(text, encoding="utf-8")


def main() -> None:
    for p in [FIG, DIAG, TABLE]: p.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "derived" / "hift_long_complete_case.csv")
    master = rebuild_master_summary()
    table1(data); table2(); sensitivity_table()
    figure1(); figure2(data); figure3(); diagnostic_figure(); report(master)
    print(f"Built {len(master)} model-summary rows, 3 manuscript figures, and diagnostics.")


if __name__ == "__main__":
    main()
