# Native-cadence extension — AquaSmart Unified Real Water Quality 1.1

Completed 18 December 2026. The scope is **audit and provenance-preserving
unification**, not new training, new physical-unit DO evidence, or an
ESP32 experiment. The two newly supplied datasets are included as native
irregular time series for quality analysis. The schema 1.0 master and
sensor-label V4 archive remain intact.

## Sources

- Islam et al. (2026), IoT-Enabled Multivariate Water Quality Dataset for
  Aquaculture Monitoring and Prediction, https://doi.org/10.17632/66gw2vjr7n.2,
  CC BY 4.0. Only 01_All_Ponds_Integrated_Raw_Data.csv is used. The
  imputed and WQI-calculated files are excluded (hashes in audit).
- Furqan (2022), Smart Aquaculture Dashboard Monitoring Data,
  https://doi.org/10.34820/FK2/CF0VNY, CC0 (Dataverse); same named CSV
  is also listed at https://doi.org/10.17632/rgs22r7s75.1.
  The supplied CSV MD5 b620111bacdb4c7ff06933afdfd7b3ce matches
  the Dataverse published original file MD5. Metadata/codebook identify
  sensor variables but do not establish the DO unit, calibration, or
  instrument/channel placings.
- Prior 5 sources and their source-level attribution remain in the base
  unified README and manifest.

The metadata are not sufficient to certify the DO and temperature units
or measurement quality. pH is explicitly named but new values are also
kept in reported fields for consistency of audit scope. No conversion or
unit inference from observed ranges or WQI values. Source-reported
oxygen zero is retained, not labelled a verified biological emergency.
The Bangladesh integrated raw table is already a source-level integration
and includes asynchronous/partially populated sensor rows; no fabricated
synchronization or forward-fill is applied here.

## Audit

| Series | Rows with parsed timestamp | Median row interval | DO zero | Same-row screened complete triplets | Complete minute anchors (11 contiguous minutes, upper bound) |
|---|---:|---:|---:|---:|---:|
| Bangladesh Pond 1 | 11,898 | 1,200 s | 5,760 | 3,671 | 0 |
| Bangladesh Pond 2 | 11,299 | 1,200 s | 853 | 7,645 | 0 |
| Bangladesh Pond 3 | 11,742 | 1,200 s | 2,098 | 4,817 | 1 |
| Telkom DF | 5,439 | 126 s | 42 | 4,627 | 0 |

One Bangladesh row has no timestamp (and all reported measurements
missing). No duplicate timestamp within the same series. Same timestamps
across separate ponds are not duplicates. 8,711 Bangladesh DO zeros of
26,974 nonmissing reported values. Telkom: 450 DF temperatures outside
0–50, 328 at zero, 34 pH below 1, 239 reported DO above 20; 211 of the
239 co-occur with temperature failing the diagnostic screen. These
patterns raise concerns, but do not identify the cause or prove sensor
failure.

**Diagnostic screen only:** reported temperature 1..50; pH 1..14;
reported DO >0 and <=20. Screening is neither inferred units nor
biological thresholds, and all source values (including failing values)
are preserved. Telkom DF/AT/DS are source column suffixes, not proven
independent sites. DF temperature/pH/DO are grouped for audit only;
AT/DS channels are separate reported columns. No mixing/averaging
across suffixes and no assumed colocation. The candidate 1-min windows
use an optimistic screen of any same-row plausible triplet in each
observed minute; one window in Pond 3 is insufficient and neither
dataset enters minute learning.

## Possibility of separate native-cadence experiments

Counting contiguous 11-observation screened **same-row** triplets with
successive actual timestamp intervals within ±5 s of target cadence:

| Source | Nominal interval | Candidate anchors | Future horizon for five native steps |
|---|---:|---:|---:|
| Bangladesh Pond 1 | 20 min | 1,454 | approximately 100 min |
| Bangladesh Pond 2 | 20 min | 3,149 | approximately 100 min |
| Bangladesh Pond 3 | 15 min | 921 | approximately 75 min |
| Bangladesh Pond 3 | 20 min | 1,161 | approximately 100 min |
| Telkom DF | 126 s | 1,762 | approximately 10.5 min |

These are overlapping windows, not independent events, and not
certified training samples. A multi-rate replication could use actual
elapsed times, separate per-cadence horizons/metrics, and disjoint
site validation after units/calibration are clarified. No conversion to
5-min forecasting claims. Neither candidate improves the current
high-frequency DO site count: Oman remains the only confirmed source
in the one-minute complete three-channel experiment.

## Unified files and reproducibility

Schema 1.1 total 587,051 rows = original 546,673 + 40,378 native audit rows.
All original master cells identical (new columns appended); previous four
derived CSV hashes identical. Additional native rows have
`timestamp_kind=recorded_native_irregular`, blank `cadence_s` (irregular),
`partition=quality_only`, `quality_scope=native_cadence_audit_only`,
`periodic_1min_candidate=False`, canonical sensor fields blank,
and reported fields and diagnostic flags retained. Existing master
`oxygen_reported` / `ammonia_reported` are reused; new
`temperature_reported`, `ph_reported`, `tds_reported`, and
`conductivity_reported` preserve values; Telkom AT temperature,
DS temperature and AT pH are individually retained. Conductivity is AT
only, not assigned to the DF sensor. `native_source_row` is the 1-based
record index excluding header. `native_*_screen_pass` are provisional
numeric checks only. Per-source site and clock basis retained.
The native-only CSV is a subset of the master, not extra independent rows.

All V4 inputs/eligibility and labels are unchanged; use existing
P-UrgSync_Sensor_Labels_V4.zip for training data. The frozen V4 manifest
refers to the original schema 1.0 master; rebuilding with schema 1.1
can produce a fresh label manifest with the new master hash, but no
new measurement or learning row is introduced. No algorithm fit.

From repository root (Windows CMD; replace paths):

```cmd
python -m pip install "pandas>=2,<3" numpy
python P-UrgSync/data/unified/additional/extend_native.py --base-dir "path/to/extracted/full/unified" --bangladesh "path/IoT-Enabled Multivariate Water Quality Dataset for.zip" --telkom "path/Smart Aqualcuture Dashboard - June Data.csv" --output-dir P-UrgSync/data/unified/additional/results/unified_v1_1
python -m unittest discover -s P-UrgSync/data/unified/additional -p "test_*.py" -v
```

The output directory must be new; original files are not overwritten.
Keep raw and generated data outside Git, commit code, tests, manifests
and audit. The complete versioned archive includes all sources in the
master and the previous eligible CSV views, native-only subset, audit
and unification manifest.
