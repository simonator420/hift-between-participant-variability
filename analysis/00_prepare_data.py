#!/usr/bin/env python3
"""Create auditable long-format datasets from the public HIFT workbook."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "DB (1).xlsx"
DERIVED = ROOT / "data" / "derived"
EXPECTED_MD5 = "6cf222762295ce5339f041c4f0999999"


def zscore(series: pd.Series) -> pd.Series:
    return (series - series.mean()) / series.std(ddof=1)


def main() -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5(RAW.read_bytes()).hexdigest()
    if digest != EXPECTED_MD5:
        raise RuntimeError(f"Raw workbook MD5 mismatch: {digest}")

    wide = pd.read_excel(RAW, sheet_name="DB")
    if wide.shape != (28, 42):
        raise RuntimeError(f"Unexpected workbook dimensions: {wide.shape}")

    formats = {
        "AMRAP": "AM2",
        "FT": "FT",
        "EMOM": "EM",
    }
    rows: list[dict] = []
    for _, r in wide.iterrows():
        for workout, suffix in formats.items():
            rows.append(
                {
                    "id": int(r["ID"]),
                    "workout": workout,
                    "sex_source": r["Sex"],
                    "sex": {"H": "man", "M": "woman"}.get(r["Sex"], r["Sex"]),
                    "age_years": r["Age"],
                    "height_cm": r["Height"],
                    "body_mass_kg": r["Weight"],
                    "push_press_1rm_kg": r["RMPushPress"],
                    "relative_push_press": r["RatioRMBW"],
                    "experience_months": r["ExPCF"],
                    "predicted_hr_max": r["HRMax_TNK"],
                    "work_repetitions": r["Reps_AM2"],
                    "ft_time_seconds": r["Time_FT"],
                    "emom_round_density": r["RD_EM"],
                    "rpe": r[f"RPE_{suffix}"],
                    "lactate_pre": r[f"mmol_{suffix}_Pre"],
                    "lactate_post": r[f"mmol_{suffix}_Post"],
                    "cmj_pre": r[f"CMJ_{suffix}_Pre"],
                    "cmj_post": r[f"CMJ_{suffix}_Post"],
                    "cmj_change": r[f"CMJ_{suffix}"],
                    "hrv_pre": r[f"HRV_{suffix}_Pre"],
                    "hrv_post": r[f"HRV_{suffix}_Post"],
                    "hr_mean": r[f"HRmed_{suffix}"],
                    "hr_max": r[f"HRMax_{suffix}"],
                }
            )

    long = pd.DataFrame(rows)
    long["workout"] = pd.Categorical(
        long["workout"], categories=["AMRAP", "FT", "EMOM"], ordered=True
    )
    person_z = (
        long.drop_duplicates("id")
        .set_index("id")[["work_repetitions", "experience_months", "relative_push_press"]]
        .apply(zscore)
        .add_suffix("_z")
    )
    long = long.join(person_z, on="id")
    long["sex_woman"] = (long["sex"] == "woman").astype(int)

    emom_cols = [
        "rpe", "lactate_pre", "lactate_post", "cmj_pre", "cmj_post",
        "hrv_pre", "hrv_post", "hr_mean", "hr_max",
    ]
    emom = long.loc[long["workout"] == "EMOM", ["id", *emom_cols]]
    missing_emom_ids = emom.loc[emom[emom_cols].isna().all(axis=1), "id"].tolist()
    complete_ids = sorted(set(long["id"]) - set(missing_emom_ids))
    long["primary_complete_case"] = long["id"].isin(complete_ids)

    long.to_csv(DERIVED / "hift_long_all_available.csv", index=False)
    long.loc[long["primary_complete_case"]].to_csv(
        DERIVED / "hift_long_complete_case.csv", index=False
    )

    audit = {
        "source_file": str(RAW.relative_to(ROOT)),
        "source_md5": digest,
        "wide_dimensions": list(wide.shape),
        "unique_participants": int(wide["ID"].nunique()),
        "long_rows": int(len(long)),
        "primary_complete_participants": len(complete_ids),
        "primary_complete_rows": int(long["primary_complete_case"].sum()),
        "missing_emom_ids": missing_emom_ids,
        "sex_counts_primary": (
            long.loc[long["primary_complete_case"]]
            .drop_duplicates("id")["sex"]
            .value_counts().to_dict()
        ),
        "missing_by_variable": {
            k: int(v) for k, v in long.isna().sum().items() if v
        },
    }
    (DERIVED / "data_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
