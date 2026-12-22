# HIFT between-participant variability

Analysis code, aggregate results, final figures and supporting tables. Author: Šimon Salaj.

## Reproduce

1. Download `DB (1).xlsx` from [Figshare](https://doi.org/10.6084/m9.figshare.25858906.v1) to `data/raw/DB (1).xlsx`. Verify MD5 `6cf222762295ce5339f041c4f0999999` (Figshare file 49828860) or SHA-256 `5d9af897c88148077b82f724c78ce8b746759ffbd57aa1e316e32f6aba9f01e0`. These checksums were verified against the Figshare download.
2. Install Python dependencies from `requirements.txt` and CmdStan 2.36.0. CmdStanPy must be able to find a working C++ compiler and build the `.stan` models in `analysis/models/`. The scripts expect CmdStan at `~/.cmdstan/cmdstan-2.36.0`; keep the generated executables and MCMC chains locally.
3. Run these scripts from the repository root, in order (each command is `python analysis/<filename>`):

   `00_prepare_data.py` → `05_refined_primary.py` → `07_leave_one_participant_out.py` → `09_power_scaling.py` → `10_relaxed_outputs.py` → `11_relaxed_loo.py` → `12_make_relaxed_paper_figures.py` → `14_observed_scale_vpc.py` → `15_corrected_power_scaling.py` → `16_power_scaling_cjs.py` → `17_power_scaling_outputs.py` → `18_comment03_relaxed_sensitivity.py` → `20_comment03_postprocess.py` → `21_comment04_reliability.py` → `22_comment05_duration_rpe.py` → `23_comment07_numerical_reporting.py` → `24_comment07_log_rmssd.py` → `26_comment09_figures.py`.

`09_power_scaling.py` creates the archived relaxed baseline chains consumed by `10_relaxed_outputs.py`; its historical prior-power results are **not** the final prior-sensitivity analysis. The corrected hierarchical prior and likelihood power-scaling is `15_corrected_power_scaling.py`, with local CJS diagnostics in `16_power_scaling_cjs.py` and summary exports in `17_power_scaling_outputs.py`. The `01`–`06` and `13` scripts document earlier analysis stages. Scripts specify their random seeds. Participant-level data, mappings and chain files are generated locally and are not part of this public repository.

The code is MIT licensed; consult the Figshare record for source-data terms.
