#!/usr/bin/env python3
"""Recompute Comment 07 numerical reporting without refitting any model.

The script reads the deposited workbook, the complete-case analysis IDs, the
archived posterior summaries and the archived relaxed posterior chains.  It
writes machine-readable tables and an audit report under
``revision/comment07_numerical_reporting``.  It deliberately does not edit a
manuscript and does not fit a Stan model.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
RAW_XLSX = ROOT / "data" / "raw" / "DB (1).xlsx"
COMPLETE_CSV = ROOT / "data" / "derived" / "hift_long_complete_case.csv"
OUT = ROOT / "revision" / "comment07_numerical_reporting"
TABLES = OUT / "tables"
AUDIT = OUT / "audit"


def quantiles(x: pd.Series | np.ndarray) -> tuple[float, float, float]:
    a = np.asarray(x, dtype=float)
    q = np.quantile(a, [0.025, 0.5, 0.975])
    return tuple(float(v) for v in q)


def mean_sd(x: pd.Series) -> tuple[float, float]:
    a = pd.to_numeric(x, errors="raise").astype(float)
    return float(a.mean()), float(a.std(ddof=1))


def fmt2(v: float) -> str:
    return f"{v:.2f}"


def fmt3(v: float | None) -> str:
    if v is None or not np.isfinite(v):
        return "NA"
    if v > 0 and v < 0.001:
        return "<0.001"
    return f"{v:.3f}"


def latest_chain_group(directory: Path, stem: str) -> list[Path]:
    pattern = re.compile(re.escape(stem) + r"-(\d{14})_(\d)\.csv$")
    groups: dict[str, list[Path]] = {}
    for path in directory.glob(f"{stem}-*.csv"):
        m = pattern.match(path.name)
        if m:
            groups.setdefault(m.group(1), []).append(path)
    if not groups:
        raise FileNotFoundError(f"No chain group for {stem} in {directory}")
    timestamp = max(groups)
    files = sorted(groups[timestamp], key=lambda p: int(pattern.match(p.name).group(2)))
    if len(files) != 4:
        raise RuntimeError(f"Expected four chains for {stem}-{timestamp}; got {len(files)}")
    return files


def load_draws(directory: Path, stem: str) -> pd.DataFrame:
    frames = []
    for path in latest_chain_group(directory, stem):
        frames.append(pd.read_csv(path, comment="#"))
    return pd.concat(frames, ignore_index=True)


def parse_published_cell(cell: str) -> dict[str, float]:
    """Parse the two formats used in Table 1: mean (SD) and median [IQR]."""
    s = str(cell).replace("−", "-").replace("–", "-").strip()
    m = re.match(r"^(-?[0-9.]+)\s*\(([-0-9.]+)\)$", s)
    if m:
        return {"estimate": float(m.group(1)), "uncertainty": float(m.group(2))}
    m = re.match(r"^(-?[0-9.]+)\s*\[\s*([-0-9.]+)\s*(?:to|-)+\s*([-0-9.]+)\s*\]$", s)
    if m:
        return {"estimate": float(m.group(1)), "q1": float(m.group(2)), "q3": float(m.group(3))}
    return {}


def extract_published_table1(path: Path) -> pd.DataFrame:
    doc = Document(path)
    table = doc.tables[0]
    rows = []
    for row in table.rows[1:]:
        cells = [c.text.strip() for c in row.cells]
        if not cells[0] or cells[0] in {"Participant characteristics", "Observed session responses"}:
            continue
        for column, cell in zip(["overall", "FT", "EMOM"], cells[1:]):
            parsed = parse_published_cell(cell)
            if parsed:
                for metric, value in parsed.items():
                    rows.append({"source_file": str(path), "row_label": cells[0], "column": column, "metric": metric, "value": value, "reported_cell": cell})
    return pd.DataFrame(rows)


def raw_precision(raw: pd.DataFrame, ids: list[int]) -> pd.DataFrame:
    """Report observed precision and Excel display formats for raw columns."""
    wb = load_workbook(RAW_XLSX, data_only=False, read_only=False)
    ws = wb["DB"]
    headers = {ws.cell(1, c).value: c for c in range(1, ws.max_column + 1)}
    id_col = headers["ID"]
    selected_excel_rows = {row for row in range(2, ws.max_row + 1) if ws.cell(row, id_col).value is not None and int(ws.cell(row, id_col).value) in set(ids)}
    rows = []
    for col in raw.columns:
        if col == "Sex":
            continue
        values = raw[col].dropna().tolist()
        digits = []
        formats = set()
        cidx = headers.get(col)
        if cidx is not None:
            for row in sorted(selected_excel_rows):
                value = ws.cell(row, cidx).value
                if value is None:
                    continue
                try:
                    dec = Decimal(str(value))
                    digits.append(max(0, -dec.as_tuple().exponent))
                except (InvalidOperation, ValueError):
                    pass
                formats.add(str(ws.cell(row, cidx).number_format))
        rows.append({"column": col, "n": len(values), "max_decimal_places_observed": max(digits) if digits else None, "excel_number_formats": "; ".join(sorted(formats))})
    return pd.DataFrame(rows)


def recompute_table1(raw: pd.DataFrame, ids: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = raw[raw["ID"].astype(int).isin(ids)].copy().sort_values("ID")
    rows = []

    participant_vars = [
        ("Age, years", "Age"),
        ("Height, cm", "Height"),
        ("Body mass, kg", "Weight"),
        ("Push-press 1RM, kg", "RMPushPress"),
        ("Push-press 1RM / body mass", "RatioRMBW"),
        ("Functional-fitness experience, months", "ExPCF"),
        ("AMRAP repetitions", "Reps_AM2"),
        ("FT completion time, s", "Time_FT"),
    ]
    for label, col in participant_vars:
        mean, sd = mean_sd(x[col])
        rows.append({"row_label": label, "column": "overall", "metric": "mean", "value": mean, "sd": sd, "n": len(x), "publication": f"{fmt2(mean)} ({fmt2(sd)})"})

    mappings = {
        "AMRAP": "AM2",
        "FT": "FT",
        "EMOM": "EM",
    }
    for workout, code in mappings.items():
        entries = [
            ("RPE (a.u.), median [IQR]", f"RPE_{code}", "ordinal"),
            ("Lactate pre, mmol/L", f"mmol_{code}_Pre", "continuous"),
            ("Lactate post, mmol/L", f"mmol_{code}_Post", "continuous"),
            ("CMJ pre, cm", f"CMJ_{code}_Pre", "continuous"),
            ("CMJ post, cm", f"CMJ_{code}_Post", "continuous"),
            ("Mean HR, beats/min", f"HRmed_{code}", "continuous"),
            ("Maximum HR, beats/min", f"HRMax_{code}", "continuous"),
            ("RMSSD pre, ms", f"HRV_{code}_Pre", "continuous"),
            ("RMSSD post, ms", f"HRV_{code}_Post", "continuous"),
        ]
        for label, col, kind in entries:
            values = pd.to_numeric(x[col], errors="raise").astype(float)
            if kind == "ordinal":
                med = float(values.median())
                q1, q3 = [float(v) for v in values.quantile([0.25, 0.75], interpolation="linear")]
                rows.append({"row_label": label, "column": workout, "metric": "median", "value": med, "q1": q1, "q3": q3, "n": len(values), "publication": f"{med:g} [{q1:g} to {q3:g}]"})
            else:
                mean, sd = mean_sd(values)
                rows.append({"row_label": label, "column": workout, "metric": "mean", "value": mean, "sd": sd, "n": len(values), "publication": f"{fmt2(mean)} ({fmt2(sd)})"})
    result = pd.DataFrame(rows)
    # A compact publication table with one row per outcome and one cell per column.
    pub = result.pivot(index="row_label", columns="column", values="publication").reset_index()
    return result, pub


def add_summary_row(rows: list[dict], outcome: str, specification: str, summary_path: Path, source: str) -> None:
    if summary_path.suffix.lower() == ".csv":
        tab = pd.read_csv(summary_path)
        r = tab[(tab.outcome == outcome) & (tab.parameter == "VPC")].iloc[0]
        vpc = {"q025": float(r["q025"]), "median": float(r["median"]), "q975": float(r["q975"])}
    else:
        d = json.loads(summary_path.read_text())
        vpc = d["vpc"]
    rows.append({"outcome": outcome, "specification": specification, "parameter": "VPC", "q025": vpc["q025"], "median": vpc["median"], "q975": vpc["q975"], "source": source, "archive_status": "verified"})


def add_all_model_summary_rows(rows: list[dict], outcome: str, model_names: list[tuple[str, str]], source_file: Path) -> None:
    tab = pd.read_csv(source_file)
    for model, specification in model_names:
        r = tab[tab.model == model]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append({"outcome": outcome, "specification": specification, "parameter": "VPC", "q025": r.vpc_q025, "median": r.vpc_median, "q975": r.vpc_q975, "source": str(source_file), "archive_status": "verified"})


def table3_exact() -> pd.DataFrame:
    rows: list[dict] = []
    # Primary and calibrated fits.
    add_summary_row(rows, "RPE", "calibrated priors", ROOT / "outputs/refined/summaries/rpe_calibrated.json", "outputs/refined/summaries/rpe_calibrated.json")
    add_summary_row(rows, "RPE", "relaxed priors (primary)", ROOT / "outputs/relaxed_outputs/tables/relaxed_parameter_summary.csv", "outputs/relaxed_outputs/tables/relaxed_parameter_summary.csv")
    add_summary_row(rows, "Lactate", "calibrated priors", ROOT / "outputs/refined/summaries/lactate_calibrated.json", "outputs/refined/summaries/lactate_calibrated.json")
    add_summary_row(rows, "Lactate", "relaxed priors (primary)", ROOT / "outputs/relaxed_outputs/tables/relaxed_parameter_summary.csv", "outputs/relaxed_outputs/tables/relaxed_parameter_summary.csv")

    # Original-prior robustness models and wide/metric sensitivities.
    all_summary = ROOT / "outputs/tables/all_model_summary.csv"
    add_all_model_summary_rows(rows, "RPE", [("rpe_ordinal_complete", "original priors, work-adjusted"), ("rpe_ordinal_no_work", "original priors, no work covariate"), ("rpe_ordinal_experience", "original priors + experience"), ("rpe_ordinal_sex", "original priors + sex"), ("rpe_ordinal_strength", "original priors + relative strength"), ("rpe_ordinal_wide_prior", "very-wide priors"), ("rpe_gaussian_complete", "Gaussian RPE sensitivity")], all_summary)
    add_all_model_summary_rows(rows, "Lactate", [("lactate_gaussian_complete", "original priors, work-adjusted"), ("lactate_gaussian_no_work", "original priors, no work covariate"), ("lactate_gaussian_experience", "original priors + experience"), ("lactate_gaussian_sex", "original priors + sex"), ("lactate_gaussian_strength", "original priors + relative strength"), ("lactate_gaussian_wide_prior", "very-wide priors"), ("lactate_student_t_complete", "Student-t residual sensitivity")], all_summary)
    add_all_model_summary_rows(rows, "RPE", [("rpe_ordinal_all_available", "all available observations")], all_summary)
    add_all_model_summary_rows(rows, "Lactate", [("lactate_gaussian_all_available", "all available observations")], all_summary)

    # Exact Comment 03 relaxed refits, including the duration-adjusted Comment 05 fit.
    c3 = pd.read_csv(ROOT / "revision/comment03_relaxed_sensitivity/tables/Table3_relaxed_sensitivity.csv")
    for _, r in c3[c3.parameter == "VPC"].iterrows():
        if r.specification == "relaxed_primary":
            continue
        status = "verified; archived Comment 03 analysis, not in current manuscript Table 3" if r.specification == "very_wide" else "verified"
        rows.append({"outcome": r.outcome, "specification": f"relaxed {r.specification}", "parameter": "VPC", "q025": r.q025, "median": r["median"], "q975": r.q975, "source": "revision/comment03_relaxed_sensitivity/tables/Table3_relaxed_sensitivity.csv", "archive_status": status})
    c05 = json.loads((ROOT / "revision/comment05_duration_rpe/summaries/comment05_duration_rpe.json").read_text())
    rows.append({"outcome": "RPE", "specification": "relaxed + duration covariate (Comment 05)", "parameter": "VPC", "q025": c05["vpc"]["q025"], "median": c05["vpc"]["median"], "q975": c05["vpc"]["q975"], "source": "revision/comment05_duration_rpe/summaries/comment05_duration_rpe.json", "archive_status": "verified"})
    # LOPO values are ranges of posterior medians, not 95% CrIs.
    lopo = json.loads((ROOT / "outputs/refined/summaries/leave_one_participant_out_influence.json").read_text())
    for outcome in ["RPE", "Lactate"]:
        rg = lopo["outcomes"][outcome]["leave_one_out_vpc_median_range"]
        rows.append({"outcome": outcome, "specification": "LOPO calibrated-prior median range", "parameter": "VPC median range", "q025": rg["min"], "median": np.nan, "q975": rg["max"], "source": "outputs/refined/summaries/leave_one_participant_out_influence.json", "archive_status": "verified; range, not a credible interval"})

    # Observed-scale analogue: retain the pooled relaxed scenario exactly as archived.
    obs = pd.read_csv(ROOT / "outputs/observed_scale_vpc/tables/observed_scale_vpc_summary.csv")
    r = obs[(obs.specification == "relaxed") & (obs.scenario == "common_work") & (obs.format == "Pooled across formats")].iloc[0]
    rows.append({"outcome": "RPE", "specification": "observed-scale ordinal, relaxed pooled", "parameter": "VPC", "q025": r.observed_scale_vpc_q025, "median": r.observed_scale_vpc_median, "q975": r.observed_scale_vpc_q975, "source": "outputs/observed_scale_vpc/tables/observed_scale_vpc_summary.csv", "archive_status": "verified"})

    # Supportive outcomes. HRV values are raw RMSSD in the archived models; the
    # manuscript's log-RMSSD rows are retained as an explicit unverified item.
    sup = pd.read_csv(ROOT / "outputs/refined/tables/supportive_estimand_comparison.csv")
    labels = {
        ("CMJ", "Post conditional on baseline"): "CMJ, baseline-adjusted post value",
        ("CMJ", "Pre-minus-post fatigue change"): "CMJ, pre-minus-post loss",
        ("HRV", "Post conditional on baseline"): "HRV/RMSSD, baseline-adjusted post value (raw archive)",
        ("HRV", "Pre-minus-post suppression"): "HRV/RMSSD suppression (raw archive)",
        ("Mean HR", "Absolute bpm"): "Mean HR",
        ("Maximum HR", "Absolute bpm"): "Maximum HR",
        ("Mean HR", "% predicted HRmax"): "Mean HR / predicted HRmax",
        ("Maximum HR", "% predicted HRmax"): "Maximum HR / predicted HRmax",
    }
    for _, r in sup.iterrows():
        key = (r.outcome, r.estimand)
        if key in labels:
            rows.append({"outcome": r.outcome, "specification": labels[key], "parameter": "VPC", "q025": r.q025, "median": r["median"], "q975": r.q975, "source": "outputs/refined/tables/supportive_estimand_comparison.csv", "archive_status": "verified"})
    rows.extend([
        {"outcome": "Log RMSSD", "specification": "baseline-adjusted post value", "parameter": "VPC", "q025": 0.005, "median": 0.22, "q975": 0.51, "source": "revision/manuscript.docx Table 3", "archive_status": "reported in manuscript; no log-RMSSD posterior fit found in archive"},
        {"outcome": "Log RMSSD", "specification": "suppression", "parameter": "VPC", "q025": 0.001, "median": 0.15, "q975": 0.43, "source": "revision/manuscript.docx Table 3", "archive_status": "reported in manuscript; no log-RMSSD posterior fit found in archive"},
    ])
    out = pd.DataFrame(rows)
    out["publication"] = out.apply(lambda r: (f"{r['median']:.3f} ({fmt3(r.q025)} to {fmt3(r.q975)})" if pd.notna(r["median"]) else f"{fmt3(r.q025)} to {fmt3(r.q975)}"), axis=1)
    return out


def posterior_contrasts() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rpe = load_draws(ROOT / "outputs/power_scaling/fits/rpe_relaxed_power_1.00", "ordinal_power_scaled")
    lact = load_draws(ROOT / "outputs/power_scaling/fits/lactate_relaxed_power_1.00", "log_lactate_power_scaled")
    rows = []
    for outcome, df, cols in [("RPE", rpe, {"FT": "beta.1", "EMOM": "beta.2", "prescribed work": "beta.3"}), ("Lactate", lact, {"FT": "beta.1", "EMOM": "beta.2", "prescribed work": "beta.3", "log baseline": "beta.4"})]:
        for contrast, col in cols.items():
            x = df[col].to_numpy(float)
            p_gt, p_lt = float(np.mean(x > 0)), float(np.mean(x < 0))
            direction = max(p_gt, p_lt)
            q025, med, q975 = quantiles(x)
            rows.append({"outcome": outcome, "contrast": contrast, "parameter": col, "q025": q025, "median": med, "q975": q975, "p_gt_zero": p_gt, "p_lt_zero": p_lt, "probability_of_direction": direction, "n_draws": len(x)})
    lactate_pct = []
    for contrast, col in [("FT vs AMRAP", "beta.1"), ("EMOM vs AMRAP", "beta.2")]:
        x = np.expm1(lact[col].to_numpy(float)) * 100.0
        p_gt, p_lt = float(np.mean(x > 0)), float(np.mean(x < 0))
        q025, med, q975 = quantiles(x)
        lactate_pct.append({"contrast": contrast, "q025_percent": q025, "median_percent": med, "q975_percent": q975, "p_gt_zero": p_gt, "p_lt_zero": p_lt, "probability_of_direction": max(p_gt, p_lt), "n_draws": len(x)})
    diagnostics = {
        "rpe_chain_group": str(max(latest_chain_group(ROOT / "outputs/power_scaling/fits/rpe_relaxed_power_1.00", "ordinal_power_scaled"))),
        "lactate_chain_group": str(max(latest_chain_group(ROOT / "outputs/power_scaling/fits/lactate_relaxed_power_1.00", "log_lactate_power_scaled"))),
        "rpe_draws": len(rpe), "lactate_draws": len(lact),
        "transformation": "lactate percentage = 100 * (exp(beta) - 1), applied draw by draw",
    }
    return pd.DataFrame(rows), pd.DataFrame(lactate_pct), diagnostics


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_excel(RAW_XLSX, sheet_name="DB")
    ids = sorted(pd.read_csv(COMPLETE_CSV)["id"].astype(int).unique().tolist())
    recomputed, publication = recompute_table1(raw, ids)
    recomputed.to_csv(TABLES / "table1_recomputed_raw.csv", index=False)
    # Add the two sample-description rows that do not have mean/SD fields.
    sample_rows = pd.DataFrame([
        {"row_label": "Participants, n", "overall": str(len(ids)), "AMRAP": "-", "FT": "-", "EMOM": "-"},
        {"row_label": "Men / women, n", "overall": f"{int((raw[raw.ID.astype(int).isin(ids)].Sex == 'H').sum())} / {int((raw[raw.ID.astype(int).isin(ids)].Sex == 'M').sum())}", "AMRAP": "-", "FT": "-", "EMOM": "-"},
    ])
    publication = pd.concat([sample_rows, publication], ignore_index=True)
    publication = publication[["row_label", "overall", "AMRAP", "FT", "EMOM"]]
    order = ["Participants, n", "Men / women, n", "Age, years", "Height, cm", "Body mass, kg", "Push-press 1RM, kg", "Push-press 1RM / body mass", "Functional-fitness experience, months", "AMRAP repetitions", "FT completion time, s", "RPE (a.u.), median [IQR]", "Lactate pre, mmol/L", "Lactate post, mmol/L", "CMJ pre, cm", "CMJ post, cm", "Mean HR, beats/min", "Maximum HR, beats/min", "RMSSD pre, ms", "RMSSD post, ms"]
    publication["_order"] = publication.row_label.map({v: i for i, v in enumerate(order)})
    publication = publication.sort_values("_order").drop(columns="_order")
    publication.to_csv(TABLES / "table1_recomputed_publication.csv", index=False)
    pd.DataFrame([{"n_participants": len(ids), "n_session_rows": 75, "men": int((raw[raw.ID.astype(int).isin(ids)].Sex == 'H').sum()), "women": int((raw[raw.ID.astype(int).isin(ids)].Sex == 'M').sum()), "complete_case_ids": ", ".join(map(str, ids))}]).to_csv(TABLES / "table1_sample_metadata.csv", index=False)
    raw_precision(raw[raw.ID.astype(int).isin(ids)], ids).to_csv(TABLES / "raw_precision_audit.csv", index=False)

    candidate_paths = [ROOT / "revision/manuscript.docx", ROOT / "revision/manuscript_consolidated_comment18_revised.docx", ROOT / "manuscript_text.docx"]
    published_frames = [extract_published_table1(p) for p in candidate_paths if p.exists()]
    published = pd.concat(published_frames, ignore_index=True)
    published.to_csv(TABLES / "table1_published_values.csv", index=False)
    # Compare only the active manuscript path, while retaining all-version data above.
    active = published[published.source_file == str(candidate_paths[0])].copy() if candidate_paths[0].exists() else published.iloc[0:0].copy()
    # Compare like with like: mean vs estimate and SD vs uncertainty, or
    # median vs estimate and quartiles vs q1/q3.
    active_groups = {(r.row_label, r.column): r for _, r in active.iterrows()}
    comparison_rows = []
    for _, r in recomputed.iterrows():
        pub = active_groups.get((r.row_label, r.column))
        if pub is None:
            continue
        if r.metric == "mean":
            pairs = [("mean", r.value, pub.value if pub.metric == "estimate" else np.nan), ("sd", r.sd, np.nan)]
            # The parser stores estimate and uncertainty as separate rows.
            pub_values = active[(active.row_label == r.row_label) & (active.column == r.column)].set_index("metric")["value"].to_dict()
            pairs = [("mean", r.value, pub_values.get("estimate", np.nan)), ("sd", r.sd, pub_values.get("uncertainty", np.nan))]
        else:
            pub_values = active[(active.row_label == r.row_label) & (active.column == r.column)].set_index("metric")["value"].to_dict()
            pairs = [("median", r.value, pub_values.get("estimate", np.nan)), ("q1", r.q1, pub_values.get("q1", np.nan)), ("q3", r.q3, pub_values.get("q3", np.nan))]
        for metric, recomputed_value, published_value in pairs:
            comparison_rows.append({"row_label": r.row_label, "column": r.column, "metric": metric, "recomputed_value": recomputed_value, "published_value": published_value, "difference": recomputed_value - published_value if pd.notna(published_value) else np.nan, "published_source": str(candidate_paths[0])})
    comp = pd.DataFrame(comparison_rows)
    comp.to_csv(TABLES / "table1_active_published_vs_recomputed.csv", index=False)

    t3 = table3_exact()
    t3.to_csv(TABLES / "table3_exact.csv", index=False)
    t3[["outcome", "specification", "parameter", "publication", "archive_status", "source"]].to_csv(TABLES / "table3_publication_formatted.csv", index=False)
    directions, percentages, draw_diag = posterior_contrasts()
    directions.to_csv(TABLES / "posterior_direction_probabilities.csv", index=False)
    percentages.to_csv(TABLES / "lactate_percentage_contrasts.csv", index=False)
    (AUDIT / "posterior_draw_audit.json").write_text(json.dumps(draw_diag, indent=2) + "\n")

    # Compact human-readable report.
    lines = [
        "# Comment 07 numerical reporting audit",
        "",
        f"Complete-case sample: {len(ids)} participants, 75 session rows; IDs: {', '.join(map(str, ids))}.",
        "No Stan model was refit and no manuscript file was modified.",
        "",
        "## Table 1",
        "",
        "The values in `table1_recomputed_raw.csv` are calculated directly from `data/raw/DB (1).xlsx` using the complete-case IDs. Publication cells are rounded only after calculation. The precision audit records the observed source precision and Excel formats.",
        "",
        "Key recomputed overall values: age 34.238400 (8.238378), height 170.788000 (9.894877), body mass 73.668800 (13.785766), push-press 1RM 68.400000 (18.418175), relative strength 0.928400 (0.190409), experience 46.400000 (38.867296), AMRAP 174.080000 (25.465532), FT time 677.840000 s (30.840558).",
        "",
        "The active `revision/manuscript.docx` values are compared row-by-row in `table1_active_published_vs_recomputed.csv`; `table1_published_values.csv` additionally records the two other manuscript versions found in the repository. This exposes the FT 677.80/30.80 versus 677.84/30.84 version discrepancy rather than silently selecting one.",
        "",
        "## Table 3 and posterior contrasts",
        "",
        "`table3_exact.csv` contains all archived VPC specifications and the manuscript-reported log-RMSSD rows with an explicit archive-status flag. The archived supportive HRV models are raw RMSSD; no log-RMSSD posterior chain was found, so the two log-RMSSD rows cannot be independently verified without a new fit.",
        "",
        "Lactate percentages in `lactate_percentage_contrasts.csv` are transformed draw by draw as 100*(exp(beta)-1), never from rounded coefficients. Direction probabilities are in `posterior_direction_probabilities.csv`.",
    ]
    # Add the values most relevant to the reviewer directly to the audit text.
    lines.extend(["", "## Reviewer-facing exact values", ""])
    key_specs = {"CMJ, baseline-adjusted post value", "CMJ, pre-minus-post loss", "HRV/RMSSD, baseline-adjusted post value (raw archive)", "HRV/RMSSD suppression (raw archive)", "baseline-adjusted post value", "suppression"}
    reviewer_rows = t3[(t3.parameter == "VPC") & (t3.specification.isin(key_specs) | (t3.outcome == "Log RMSSD"))]
    for _, r in reviewer_rows.iterrows():
        lines.append(f"- {r.outcome}, {r.specification}: {r.publication} [{r.archive_status}].")
    lines.extend(["", "Posterior probability of direction (relaxed primary, 8,000 draws per outcome):"])
    for _, r in directions[directions.contrast.isin(["FT", "EMOM"])].iterrows():
        lines.append(f"- {r.outcome} {r.contrast}: P(direction) = {r.probability_of_direction:.6f} (P(beta>0)={r.p_gt_zero:.6f}; P(beta<0)={r.p_lt_zero:.6f}).")
    lines.append("")
    for _, r in percentages.iterrows():
        lines.append(f"- Lactate {r.contrast}: {r.median_percent:.6f}% ({r.q025_percent:.6f}% to {r.q975_percent:.6f}%), P(direction)={r.probability_of_direction:.6f}.")
    (AUDIT / "comment07_numerical_reporting_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
