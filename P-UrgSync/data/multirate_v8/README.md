# AquaSmart — Three-sensor multirate candidate dataset v2.0

20 December 2026. This supplement extends the **three-sensor view** in
AquaSmart Unified Real Dataset v1.1, not the full 587,051-row master.
The existing archive, two-sensor data, native-only audits, labels, and V7
code/results remain unchanged. No prediction target, training, threshold
selection, or new ESP32 inference is performed.

## Inputs and attribution

- Oman: Al-Khaldi et al., https://doi.org/10.3390/s26134242;
  https://github.com/AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset.
  The frozen v1.1 three-sensor file retains its 15,141 minute aggregates
  and original train/validation/test partition metadata.
- Colombia: Baena-Navarro et al., https://doi.org/10.17632/dgdr2kfbyt.1.
  4,345 hourly observations as in the previous unified file; source clock
  not independently verified, so UTC intentionally blank.
- GAIN Nowe Czarnowo, Poland: https://doi.org/10.5281/zenodo.5863000
  (CC BY 4.0). Source archive checked against published MD5 and pinned
  SHA256. Exact simultaneous timestamp inner join of pH, DO (mg/L) and
  temperature (°C) inflow sensors, no binning or filling. Raw individual
  sensors have median spacing 124 s; matched triplets 125 s.
  Outflow excluded because pH file is empty.
- Fish Welfare Initiative (FWI), India:
  https://github.com/fish-welfare-initiative/Data-Campaign-Data
  17 pond files pinned by Git blob SHA. Time is IST (UTC+05:30).
  FWI source QC flags retained; 254 conflicting timestamps removed
  in full (512 observations, not 258 extra records). No averaging
  conflicting sensor or QC values. No identical duplicates found.
  A common campaign grouping is conservative; 17 ponds are not claimed
  to be 17 independent farms. Review source reuse terms before redistribution.

The private generated archive is for research use. Do not publish its
row-level CSVs before verifying original source permissions. The public
repository contains the reproducible transformation and aggregate audit only.

## Counts

| Source | All retained | Strict candidate | Median elapsed (s) | Series |
|---|---:|---:|---:|---:|
| Oman | 15,141 | 15,141 | 60 | 2 (same node) |
| GAIN Poland | 81,234 | 81,234 | 125 | 1 |
| FWI India | 72,238 | 63,539 | 900 | 17 |
| Colombia | 4,345 | 4,345 | 3,600 | 1 |
| Total | 172,958 | 164,259 | multirate | 21 |

FWI: 628 retained rows fail the broad physical screen, 8,071 further
rows pass the screen but have a source QC flag. Both groups remain in
the all-retained table for auditing. The strict view excludes them
rather than silently deleting evidence of possible genuine anomalies.
QC-free DO still reaches 25.56 mg/L; calibration, source event notes
and extreme observations should be reviewed before biological labeling.
The earlier strictly-positive count (72,119) used a positive-temperature
screen; this script's broader temperature >=0°C check passes 72,120
before duplicate resolution. Strict candidate pre-resolution count
remains 63,936.

## Contents

- unified_3sensor_multirate_all.csv — unique timestamps per series,
  including retained flagged and numeric-screen-failing rows.
- unified_3sensor_multirate_strict.csv — provisional quality candidate
  subset. Strict means broad physical ranges (T 0–50°C, pH >0..14,
  DO >0 mg/L, finite measurements) plus no FWI source QC flags;
  legacy measurement checks remain frozen. It does NOT mean calibrated
  sensors, biological safety, validated event labels, or model eligibility.
- fwi_duplicate_exclusions.csv — source row references and exclusion reasons.
- audit.json — source checksums, counts, sensor ranges and output hashes.
- prepare_multirate.py, test_multirate.py — reproducible build and tests.

## Column definitions

source/site_group/series_id/species: provenance (unknown is not guessed).
timestamp_recorded: source clock, with GAIN normalized to explicit UTC.
timestamp_utc: UTC if reported time basis is known; else blank.
timestamp_kind: minute-end aggregate (Oman), source record (Colombia/FWI),
or exact simultaneous sensor timestamp (GAIN).
reference_cadence_s: nominal/observed reference interval, not a fabricated grid.
actual_elapsed_s: actual interval from previous retained observation within
source/series (may include noncandidate observations; not a feature across gaps).
source_partition: original Oman partition or external/unassigned.
evaluation_role: legacy replay or external candidate — not a final split.
temperature_c/ph/do_mg_l: source values in documented units.
quality_status/qc_*: numeric screen status and source flags.
strict_candidate: preliminary quality-screen membership.
candidate_segment: reset on any excluded retained row, partition change or
temporal discontinuity. Oman/Colombia require exact interval; Poland/FWI
split if elapsed exceeds 1.5× reference cadence or is nonpositive.
The 1.5× limit is a provisional engineering decision, to be sensitivity
tested, not a guarantee of evenly spaced samples. Segment identity
does not cross source, series or legacy partition.
source_file/source_rows: source filename and one-based data-record index.
For GAIN, semicolon order for both columns is pH, DO, temperature.
For legacy, index refers to the frozen v1.1 derived member.

## Experiment policy

Do not pool the native samples into a continuous trace. Time windows,
prediction horizons, budget and traffic metrics must use elapsed seconds,
not equal row counts. A 5-min horizon cannot be directly evaluated from
15-min or hourly source observations. Keep source-specific results and
compare methods under identical time horizons and availability assumptions.
For V8, register the horizon and evaluation protocol and reserve disjoint
sources before fitting or selecting thresholds. If FWI QC flags depend on
future data, their strict screening is retrospective only; assess selection
bias and use causal handling for deployment-style replay. GAIN/FWI are
external candidates, not a demonstrated independent validation result.
V7 one-minute three-sensor claim remains limited to Oman.

## Rebuild

From repository root with Python and pandas >=2,<3, numpy:

```powershell
python P-UrgSync/data/multirate_v8/prepare_multirate.py --base "AquaSmart_Unified_Real_Dataset_v1_1.zip" --gain "ZUT_data_archive.zip" --fwi-dir "Data-Campaign-Data/csv" --output-dir "multirate_output"
python -m unittest discover -s P-UrgSync/data/multirate_v8 -p "test_*.py" -v
```

The output directory must not already exist. Raw and generated data stay
outside Git. Reuse the pinned version of each original source; a source
hash mismatch fails closed. The quoted base and GAIN archives are inputs,
not nested copies bundled with the supplement.
