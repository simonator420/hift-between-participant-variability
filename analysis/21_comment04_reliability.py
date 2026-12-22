#!/usr/bin/env python3
"""Exact reliability calculations for Reviewer #1 Comment 04.

The script reproduces ICC(3,1), F-based confidence limits, SEM and MDC95
from the 25 complete-case participants and the three pre-exercise sessions.
It does not refit or modify any Bayesian model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision" / "comment04_reliability"
TABLES = OUT / "tables"
SUMMARY = OUT / "summaries"
AUDIT = OUT / "audit"
SESSIONS = ["AMRAP", "FT", "EMOM"]


def icc31(values: np.ndarray) -> dict[str, float | int]:
    """Two-way mixed, single-measure consistency ICC(3,1)."""
    y = np.asarray(values, dtype=float)
    n, k = y.shape
    grand = float(y.mean())
    row_means = y.mean(axis=1)
    col_means = y.mean(axis=0)
    ss_subject = float(k * np.sum((row_means - grand) ** 2))
    ss_session = float(n * np.sum((col_means - grand) ** 2))
    ss_total = float(np.sum((y - grand) ** 2))
    ss_error = ss_total - ss_subject - ss_session
    df_subject = n - 1
    df_error = (n - 1) * (k - 1)
    ms_subject = ss_subject / df_subject
    ms_error = ss_error / df_error
    f_value = ms_subject / ms_error
    icc = (ms_subject - ms_error) / (ms_subject + (k - 1) * ms_error)
    # Exact F-based limits for ICC(3,1), retaining negative lower limits.
    f_lower = f.ppf(0.975, df_subject, df_error)
    f_upper = f.ppf(0.025, df_subject, df_error)
    f_ratio_lower = f_value / f_lower
    f_ratio_upper = f_value / f_upper
    lower = (f_ratio_lower - 1.0) / (f_ratio_lower + k - 1.0)
    upper = (f_ratio_upper - 1.0) / (f_ratio_upper + k - 1.0)
    sem = float(np.sqrt(ms_error))
    mdc95 = float(1.96 * np.sqrt(2.0) * sem)
    return {
        "n_participants": int(n), "n_sessions": int(k),
        "df_subject": int(df_subject), "df_error": int(df_error),
        "ss_subject": ss_subject, "ss_session": ss_session,
        "ss_error": ss_error, "ms_subject": float(ms_subject),
        "ms_error": float(ms_error), "f_value": float(f_value),
        "icc_3_1": float(icc), "ci95_lower": float(lower),
        "ci95_upper": float(upper), "sem": sem, "mdc95": mdc95,
    }


def main() -> None:
    for directory in [TABLES, SUMMARY, AUDIT]:
        directory.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / "data" / "derived" / "hift_long_complete_case.csv")
    ids = sorted(d.id.astype(int).unique())
    if len(ids) != 25 or d.groupby("id").size().nunique() != 1 or int(d.groupby("id").size().iloc[0]) != 3:
        raise ValueError("The complete-case dataset is not 25 participants x 3 sessions.")

    definitions = [
        ("CMJ", "cmj_pre", "cm", lambda a: a),
        ("Lactate", "lactate_pre", "mmol/L", lambda a: a),
        ("RMSSD", "hrv_pre", "ms", lambda a: a),
        ("ln(Lactate)", "lactate_pre", "log(mmol/L)", np.log),
        ("ln(RMSSD)", "hrv_pre", "log(ms)", np.log),
    ]
    rows = []
    anova_rows = []
    for outcome, column, unit, transform in definitions:
        wide = d.pivot(index="id", columns="workout", values=column).loc[:, SESSIONS]
        if wide.isna().any().any():
            raise ValueError(f"Missing values in {outcome} reliability matrix")
        result = icc31(transform(wide.to_numpy(float)))
        rows.append({"outcome": outcome, "source_variable": column,
                     "transformation": "natural log" if outcome.startswith("ln") else "none",
                     "unit": unit, **result})
        anova_rows.append({"outcome": outcome, "ms_subject": result["ms_subject"],
                           "ms_error": result["ms_error"], "f_value": result["f_value"],
                           "df_subject": result["df_subject"], "df_error": result["df_error"]})
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "comment04_reliability.csv", index=False)
    pd.DataFrame(anova_rows).to_csv(TABLES / "comment04_anova_components.csv", index=False)

    baseline = pd.read_csv(ROOT / "outputs" / "relaxed_outputs" / "tables" / "relaxed_parameter_summary.csv")
    baseline_row = baseline[(baseline.outcome == "Lactate") & (baseline.parameter == "baseline_effect")].iloc[0]
    baseline_summary = {
        "parameter": "baseline_effect",
        "scale": "standardized log pre-exercise lactate predicting log post-workout lactate",
        "median": float(baseline_row["median"]),
        "q025": float(baseline_row["q025"]),
        "q975": float(baseline_row["q975"]),
        "interpretation": "The baseline lactate measurement is the post-warm-up pre-exercise value.",
        "source": "outputs/relaxed_outputs/tables/relaxed_parameter_summary.csv",
    }
    (SUMMARY / "comment04_relaxed_lactate_baseline.json").write_text(json.dumps(baseline_summary, indent=2) + "\n")

    report = f"""# Reviewer #1 Comment 04 — reliability and baseline adjustment

The calculation uses the 25 complete-case participants and their three pre-exercise session measurements (AMRAP, FT, EMOM). For each outcome, ICC(3,1) is the two-way mixed-effects, single-measure, consistency ICC:

`ICC(3,1) = (MS_subject - MS_error) / (MS_subject + (k - 1) MS_error)`

with `n = 25`, `k = 3`, `df_subject = 24`, and `df_error = 48`. The 95% limits are the exact F-based limits using `F = MS_subject / MS_error` and the 0.025/0.975 quantiles of `F(24,48)`. SEM is `sqrt(MS_error)` and MDC95 is `1.96 * sqrt(2) * SEM`.

## Results

| Outcome | ICC(3,1) | 95% CI | SEM | MDC95 |
|---|---:|---:|---:|---:|
"""
    for row in rows:
        report += f"| {row['outcome']} | {row['icc_3_1']:.9f} | {row['ci95_lower']:.9f} to {row['ci95_upper']:.9f} | {row['sem']:.9f} | {row['mdc95']:.9f} |\n"
    report += f"""
The lactate ICC is low and its interval includes zero, indicating limited repeatability of the pre-exercise lactate measurement in this sample. This measurement error can attenuate associations involving baseline lactate (regression dilution), so the baseline-adjusted lactate coefficient should not be interpreted as free of measurement-error bias. The baseline value is explicitly the post-warm-up pre-exercise measurement.

The relaxed-primary lactate baseline coefficient is **{baseline_summary['median']:.9f}** (95% CrI {baseline_summary['q025']:.9f} to {baseline_summary['q975']:.9f}) on the standardized log scale.

## Methodological references

- Koo TK, Li MY. A Guideline of Selecting and Reporting Intraclass Correlation Coefficients for Reliability Research. *Journal of Chiropractic Medicine*. 2016;15(2):155–163. DOI: 10.1016/j.jcm.2016.02.012.
- Weir JP. Quantifying test-retest reliability using the intraclass correlation coefficient and the SEM. *Journal of Strength and Conditioning Research*. 2005;19(1):231–240. DOI: 10.1519/00124278-200502000-00038.

The machine-readable outputs are `tables/comment04_reliability.csv` and `tables/comment04_anova_components.csv`; the reproducible calculation is `analysis/21_comment04_reliability.py`. No Bayesian model was refitted and no manuscript or supplementary table was modified.
"""
    (AUDIT / "comment04_reliability_report.md").write_text(report)
    print(json.dumps({"results": rows, "baseline": baseline_summary}, indent=2))


if __name__ == "__main__":
    main()
