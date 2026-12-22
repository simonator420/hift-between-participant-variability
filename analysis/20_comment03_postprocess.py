#!/usr/bin/env python3
"""Complete Comment 03 numerical tables and convergence diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision" / "comment03_relaxed_sensitivity"


def chain_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.glob("*.csv") if not p.name.endswith("summary.csv"))


def read_draws(directory: Path) -> tuple[pd.DataFrame, dict[str, float | int]]:
    paths = chain_files(directory)
    if len(paths) != 4:
        raise ValueError(f"Expected four chain CSVs in {directory}, found {len(paths)}")
    frames = [pd.read_csv(p, comment="#") for p in paths]
    energies = [f.energy__.to_numpy(float) for f in frames]
    ebfmi = [float(np.mean(np.diff(e) ** 2) / np.var(e, ddof=1)) for e in energies]
    treedepth = np.concatenate([f.treedepth__.to_numpy(int) for f in frames])
    div = np.concatenate([f.divergent__.to_numpy(int) for f in frames])
    return pd.concat(frames, ignore_index=True), {
        "minimum_ebfmi": float(min(ebfmi)),
        "ebfmi_chain_1": float(ebfmi[0]), "ebfmi_chain_2": float(ebfmi[1]),
        "ebfmi_chain_3": float(ebfmi[2]), "ebfmi_chain_4": float(ebfmi[3]),
        "treedepth_hits": int(np.sum(treedepth >= 15)),
        "divergences_from_draws": int(np.sum(div)),
    }


def q(x):
    z = np.quantile(np.asarray(x, dtype=float), [0.025, 0.5, 0.975])
    return {"q025": float(z[0]), "median": float(z[1]), "q975": float(z[2])}


def main():
    tables = OUT / "tables"
    diagnostics_dir = OUT / "diagnostics"
    mapping = pd.read_csv(tables / "participant_id_mapping.csv")
    id_to_index = dict(zip(mapping.workbook_id.astype(int), mapping.display_index.astype(int)))

    # Add E-BFMI and treedepth-hit counts to each of the nine new full-data fits.
    cov = pd.read_csv(tables / "relaxed_covariate_refits.csv")
    wide = pd.read_csv(tables / "lactate_very_wide_posterior.csv")
    diag_rows = []
    for _, row in pd.concat([cov, wide], ignore_index=True).iterrows():
        outcome = str(row.outcome)
        spec = str(row.specification)
        fit_dir = OUT / "fits" / f"{outcome.lower()}_{spec}_relaxed"
        if spec == "very_wide":
            fit_dir = OUT / "fits" / "lactate_very_wide_relaxed"
        _, extra = read_draws(fit_dir)
        diag_rows.append({"fit": fit_dir.name, "outcome": outcome, "specification": spec,
                          "max_rhat": row.max_rhat, "min_ess_bulk": row.min_ess_bulk,
                          "min_ess_tail": row.min_ess_tail, "divergences": row.divergences,
                          **extra})

    # Enhance all 50 existing relaxed-prior LOPO refits with participant SD,
    # lactate residual SD, stable display index and sampler diagnostics.
    base = pd.read_csv(ROOT / "outputs" / "relaxed_outputs" / "loo" / "relaxed_leave_one_participant_out_vpc.csv")
    rows = []
    for _, row in base.iterrows():
        outcome = str(row.outcome); pid = int(row.omitted_id)
        fit_dir = ROOT / "outputs" / "relaxed_outputs" / "loo" / "fits" / f"{outcome.lower()}_omit_{pid}"
        draws, extra = read_draws(fit_dir)
        out = row.to_dict()
        out.update({"display_index": id_to_index[pid], "workbook_id": pid,
                    "sigma_person_q025": q(draws.sigma_person)["q025"],
                    "sigma_person_median": q(draws.sigma_person)["median"],
                    "sigma_person_q975": q(draws.sigma_person)["q975"],
                    **extra})
        if outcome == "Lactate":
            out.update({"sigma_residual_q025": q(draws.sigma_residual)["q025"],
                        "sigma_residual_median": q(draws.sigma_residual)["median"],
                        "sigma_residual_q975": q(draws.sigma_residual)["q975"]})
        rows.append(out)
        diag_rows.append({"fit": f"{outcome.lower()}_omit_plot_{id_to_index[pid]}", "outcome": outcome, "specification": "LOPO_relaxed",
                          "max_rhat": row.max_rhat, "min_ess_bulk": row.min_ess_bulk,
                          "min_ess_tail": np.nan, "divergences": row.divergences, **extra})
    enhanced = pd.DataFrame(rows).sort_values(["outcome", "display_index"]).reset_index(drop=True)
    enhanced.to_csv(tables / "relaxed_lopo_enhanced.csv", index=False)

    # Calibrated-prior comparison and the two largest decreases for each outcome.
    calibrated = pd.read_csv(ROOT / "outputs" / "refined" / "tables" / "leave_one_participant_out_vpc.csv")
    comparison = enhanced[["outcome", "workbook_id", "display_index", "vpc_median", "vpc_q025", "vpc_q975", "delta_vpc_median", "absolute_delta_vpc_median"]].rename(
        columns={"vpc_median": "relaxed_vpc_median", "vpc_q025": "relaxed_vpc_q025", "vpc_q975": "relaxed_vpc_q975", "delta_vpc_median": "relaxed_delta_vpc", "absolute_delta_vpc_median": "relaxed_absolute_delta"})
    calibrated["workbook_id"] = calibrated.omitted_id.astype(int)
    comparison = comparison.merge(calibrated[["outcome", "workbook_id", "vpc_median", "vpc_q025", "vpc_q975", "delta_vpc_median", "absolute_delta_vpc_median"]].rename(
        columns={"vpc_median": "calibrated_vpc_median", "vpc_q025": "calibrated_vpc_q025", "vpc_q975": "calibrated_vpc_q975", "delta_vpc_median": "calibrated_delta_vpc", "absolute_delta_vpc_median": "calibrated_absolute_delta"}),
        on=["outcome", "workbook_id"])
    comparison.to_csv(tables / "relaxed_vs_calibrated_lopo.csv", index=False)

    influence = {"full_sample_reference": {
        "RPE": {"q025": 0.106549825, "median": 0.370808, "q975": 0.604943625},
        "Lactate": {"q025": 0.211354925, "median": 0.4948415, "q975": 0.712025575}}, "outcomes": {}}
    for outcome in ["RPE", "Lactate"]:
        d = enhanced[enhanced.outcome.eq(outcome)].copy()
        decreases = d[d.delta_vpc_median < 0].sort_values("delta_vpc_median").head(2)
        cal = calibrated[calibrated.outcome.eq(outcome)].sort_values("delta_vpc_median").head(2)
        influence["outcomes"][outcome] = {
            "vpc_median_range": [float(d.vpc_median.min()), float(d.vpc_median.max())],
            "largest_absolute_change": {
                "workbook_id": int(d.loc[d.absolute_delta_vpc_median.idxmax(), "workbook_id"]),
                "display_index": int(d.loc[d.absolute_delta_vpc_median.idxmax(), "display_index"]),
                "delta": float(d.absolute_delta_vpc_median.max()),
            },
            "two_largest_decreases": [
                {"workbook_id": int(r.workbook_id), "display_index": int(r.display_index),
                 "vpc": {"q025": float(r.vpc_q025), "median": float(r.vpc_median), "q975": float(r.vpc_q975)},
                 "delta": float(r.delta_vpc_median)} for r in decreases.itertuples()
            ],
            "calibrated_top_two_decrease_ids": [int(x) for x in cal.omitted_id.tolist()],
            "same_two_ids_under_relaxed": set(int(x) for x in cal.omitted_id.tolist()) == set(int(x) for x in decreases.workbook_id.tolist()),
            "max_rhat": float(d.max_rhat.max()), "min_bulk_ess": float(d.min_ess_bulk.min()),
            "total_divergences": int(d.divergences.sum()),
            "minimum_ebfmi": float(min(float(x["minimum_ebfmi"]) for x in [
                read_draws(ROOT / "outputs" / "relaxed_outputs" / "loo" / "fits" / f"{outcome.lower()}_omit_{int(pid)}")[1]
                for pid in d.workbook_id]))
        }
    (OUT / "summaries" / "relaxed_lopo_influence_comment03.json").write_text(json.dumps(influence, indent=2) + "\n")

    # The old supportive fits are retained as a prior-audit table, not silently
    # relabelled as relaxed-primary analyses.
    legacy_files = [
        ("RPE", "all_available", "outputs/summaries/rpe_ordinal_all_available.json", "original generic prior: Normal(0,1), cut-points Normal(0,2.5), half-Student-t(3,0,1) SD", "different dataset (81 observations, 28 participants)"),
        ("RPE", "Gaussian", "outputs/summaries/rpe_gaussian_complete.json", "original generic prior: Normal(0,1), half-Student-t(3,0,1) SDs", "different likelihood/family"),
        ("Lactate", "all_available Gaussian", "outputs/summaries/lactate_gaussian_all_available.json", "original generic prior: standardized response, Normal(0,1), half-Student-t(3,0,1) SDs", "different dataset (81 observations, 28 participants)"),
        ("Lactate", "Student-t", "outputs/summaries/lactate_student_t_complete.json", "original generic prior: standardized response, Normal(0,1), half-Student-t(3,0,1) SDs", "different residual likelihood"),
        ("Lactate", "Gaussian wide", "outputs/summaries/lactate_gaussian_wide_prior.json", "original generic prior_scale=2.0 with half-Student-t(3,0,2) SDs", "different likelihood/prior sensitivity family"),
    ]
    legacy_rows = []
    for outcome, label, filename, prior, rationale in legacy_files:
        x = json.loads((ROOT / filename).read_text())
        legacy_rows.append({"outcome": outcome, "analysis": label, "prior_specification": prior,
                            "vpc_q025": x["vpc"]["q025"], "vpc_median": x["vpc"]["median"], "vpc_q975": x["vpc"]["q975"],
                            "n_observations": x["n_observations"], "n_participants": x["n_participants"],
                            "status": "retained as distinct supportive sensitivity; not a relaxed-primary refit",
                            "reason": rationale})
    pd.DataFrame(legacy_rows).to_csv(tables / "legacy_sensitivity_prior_audit.csv", index=False)

    # Tidy Table 3 replacement: full relaxed reference plus every new
    # covariate/very-wide specification and all principal parameters.
    primary_rows = [
        ("RPE", "relaxed_primary", "sigma_person", 0.6263679, 1.392425, 2.2444875),
        ("RPE", "relaxed_primary", "VPC", 0.106549825, 0.370808, 0.604943625),
        ("RPE", "relaxed_primary", "FT", 0.35174225, 1.19017, 2.04859025),
        ("RPE", "relaxed_primary", "EMOM", -2.02975675, -1.17977, -0.337932725),
        ("RPE", "relaxed_primary", "work_z", -0.8575958, -0.293312, 0.291735375),
        ("Lactate", "relaxed_primary", "sigma_person", 0.122796925, 0.203315, 0.3086843),
        ("Lactate", "relaxed_primary", "sigma_residual", 0.1705725, 0.206672, 0.259977825),
        ("Lactate", "relaxed_primary", "VPC", 0.211354925, 0.4948415, 0.712025575),
        ("Lactate", "relaxed_primary", "alpha", 2.2162755, 2.33408, 2.4504805),
        ("Lactate", "relaxed_primary", "FT", -0.0110155875, 0.1048755, 0.219738475),
        ("Lactate", "relaxed_primary", "EMOM", -0.33563735, -0.220376, -0.101682825),
        ("Lactate", "relaxed_primary", "work_z", -0.0473254875, 0.0459812, 0.141598075),
        ("Lactate", "relaxed_primary", "baseline_z", -0.02390673, 0.03911705, 0.10335335),
    ]
    tidy = pd.DataFrame(primary_rows, columns=["outcome", "specification", "parameter", "q025", "median", "q975"])
    for _, row in pd.concat([cov, wide], ignore_index=True).iterrows():
        outcome, specification = str(row.outcome), str(row.specification)
        tidy = pd.concat([tidy, pd.DataFrame([{
            "outcome": outcome, "specification": specification, "parameter": "VPC",
            "q025": row.vpc_q025, "median": row.vpc_median, "q975": row.vpc_q975,
        }])], ignore_index=True)
        for p in ["sigma_person", "sigma_residual", "alpha"]:
            if f"{p}_q025" in row and pd.notna(row.get(f"{p}_q025")):
                tidy = pd.concat([tidy, pd.DataFrame([{
                    "outcome": outcome, "specification": specification, "parameter": p,
                    "q025": row[f"{p}_q025"], "median": row[f"{p}_median"], "q975": row[f"{p}_q975"],
                }])], ignore_index=True)
        for col in row.index:
            if col.startswith("beta_") and col.endswith("_q025"):
                p = col[len("beta_"):-len("_q025")]
                tidy = pd.concat([tidy, pd.DataFrame([{
                    "outcome": outcome, "specification": specification, "parameter": p,
                    "q025": row[col], "median": row[f"beta_{p}_median"], "q975": row[f"beta_{p}_q975"],
                }])], ignore_index=True)
    tidy.to_csv(tables / "Table3_relaxed_sensitivity.csv", index=False)

    # Direct numerical comparison with the old original-prior sensitivity
    # fits.  The old rows remain unchanged; this table makes the prior-induced
    # change auditable without relabelling those fits as relaxed.
    old_names = {
        ("RPE", "no_work"): "rpe_ordinal_no_work",
        ("RPE", "experience"): "rpe_ordinal_experience",
        ("RPE", "sex"): "rpe_ordinal_sex",
        ("RPE", "strength"): "rpe_ordinal_strength",
        ("Lactate", "no_work"): "lactate_gaussian_no_work",
        ("Lactate", "experience"): "lactate_gaussian_experience",
        ("Lactate", "sex"): "lactate_gaussian_sex",
        ("Lactate", "strength"): "lactate_gaussian_strength",
    }
    cmp_rows = []
    for _, row in cov.iterrows():
        outcome, spec = str(row.outcome), str(row.specification)
        old = json.loads((ROOT / "outputs" / "summaries" / f"{old_names[(outcome, spec)]}.json").read_text())
        cmp_rows.append({"outcome": outcome, "specification": spec,
                         "old_prior": "original generic prior", "old_vpc_q025": old["vpc"]["q025"],
                         "old_vpc_median": old["vpc"]["median"], "old_vpc_q975": old["vpc"]["q975"],
                         "relaxed_vpc_q025": row.vpc_q025, "relaxed_vpc_median": row.vpc_median,
                         "relaxed_vpc_q975": row.vpc_q975,
                         "change_in_median": row.vpc_median - old["vpc"]["median"]})
    pd.DataFrame(cmp_rows).to_csv(tables / "relaxed_vs_original_covariate_vpc.csv", index=False)

    pd.DataFrame(diag_rows).to_csv(diagnostics_dir / "mcmc_diagnostics_comment03.csv", index=False)
    print(json.dumps(influence, indent=2))


if __name__ == "__main__":
    main()
