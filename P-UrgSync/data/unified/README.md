# AquaSmart Unified Real Water Quality — schema 1.0

A common **real measurement table**, not a fusion of unrelated rows into a
synthetic pond or a labelled biological-event dataset. Canonical key:
`(series_id, timestamp)`. Each series keeps its own clock, cadence, source
and partition. The four external archives and all eleven verified raw
AquaSmart ponds are included in the complete build below. The initial
partial build remains reproducible for audit history. The earlier V2
prediction CSV is a derived, overlapping feature table and is not used
as a substitute for raw time-series data. The build refuses partial
AquaSmart by default.

## Sources and attribution

| Source | Citation | Transformation |
|---|---|---|
| AquaSmart / IoTPond | Udanor et al., Data in Brief 43 (2022) 108400, https://doi.org/10.1016/j.dib.2022.108400 | Explicit source time zones to UTC; raw minute medians; cross-pond exact duplicate fingerprint, conflicting same-timestamp sensor values invalidated |
| Oman | Al-Khaldi et al., Sensors 26 (2026) 4242, https://doi.org/10.3390/s26134242, https://github.com/AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset | Raw offline before 1 April; separate live; right-edge minute medians in the reported local clock; at least five distinct timestamps |
| KU-MWQ | Nahid et al., https://doi.org/10.17632/34rczh25kc.4 | Both 30cm and 60cm depths are separate series of the SAME fish pond; no imputation of missing pH at 60cm |
| Indonesia | Siswanto, https://doi.org/10.17632/yd36bx6f8f.2 | Raw file only, 48,081 recorded minutes; no reconstructed sub-minute order, quality-only due previous audit |
| Colombia | Baena-Navarro et al., https://doi.org/10.17632/dgdr2kfbyt.1 | Hourly sheet only; no conversion to one-minute samples or addition of daily aggregates |

The supplied sources report IoT measurements. This work performs a
transformation; it does not independently establish sensor calibration,
fish-health labels, or data collection authenticity. Cite original
datasets as well as the transformation in downstream use. DO is
standardized only for Oman/Colombia; the source reports Indonesia TDS
in mg/L (ppm). Other units are retained as reported rather than guessed.

## Files produced

- **unified_real_water_quality.csv**: the master multi-source,
  multi-resolution dataset, including quality-only observations, missing
  values and reported-but-unverified fields.
- **tinyml_1min_temperature_ph.csv**: temperature and pH present at
  one-minute candidate cadence, excluding Indonesia and hourly data.
  Includes split/source metadata; no joining histories across series.
- **tinyml_1min_temperature_ph_do.csv**: three-sensor fast-cadence subset.
  The available build is Oman only and matches the 15,141 original V3
  minute observations exactly. Do not pretend there is a second high-frequency
  complete source.
- **unified_3sensor_all_cadences.csv**: complete temperature/pH/DO rows
  in one common schema across Oman and Colombia, but two cadences.
  NOT a unified five-minute forecasting training table.
- **external_hourly_colombia.csv**: complete hourly observations for
  separate external evaluation.
- **unification_manifest.json**: per-source member hashes, counts and
  final CSV checksums; explicitly lists missing AquaSmart ponds.

## Data dictionary

| Column(s) | Definition |
|---|---|
| source, series_id, site_group, species | Provenance; depth-specific KU streams belong to the same pond, Oman campaigns share a node; unknown species not guessed |
| timestamp, clock_basis, timestamp_kind | For minute data, right-edge availability time; for Colombia, recorded hourly time; explicit UTC for IoTPond only; do not align different recorded local clocks |
| cadence_s | 60 (minute summary) or 3600 (hourly record); does not imply absence of gaps |
| partition | Existing V2/V3 calendar boundaries for AquaSmart/Oman; external_candidate for KU/Colombia; quality_only for Indonesia; boundary_excluded if minute crosses a frozen AquaSmart cutoff |
| quality_scope, periodic_1min_candidate | Intended usage, not certified measurement quality |
| temperature_c, ph, do_mg_l, turbidity_ntu, tds_mg_l | Physical-unit values; blank when unavailable, invalid, or unit not validated |
| *_status | valid (broad plausibility and count only), not_measured, invalid_or_incomplete, or reported_unit_or_quality_not_validated / reported_unit_not_validated |
| oxygen_reported, ammonia_reported, nitrate_reported, turbidity_reported, *_unit | Untrusted/diagnostic source-reported AquaSmart values and units. Never use these as canonical DO/nutrient concentrations without unit/calibration validation |
| raw_records, retained_records, distinct_recorded_timestamps | Per-bin count before same-timestamp collapse, after collapse and unique recorded times. For AquaSmart cross-pond copies are removed first and tracked in manifest |
| *_valid_count, *_mad, *_range | Number of valid retained measurements, within-bin median absolute deviation, max−min; broad plausibility is not biological normality. Dispersion not an error guarantee |
| ph_v2_reference_disagreement | Whether within-minute observed pH states disagree under the previous V2 operating reference 6.5–8.2; not a biological label or a general production filter |
| tp_available, tp_do_available | Fields present after conservative cleaning |
| tp_window_5min_ready, tp_do_window_5min_ready | Complete contiguous 11 observed one-minute rows (history 5 + anchor + future 5), same source/series and partition; **not** an inferred event/label |

Every retained row has a real source timestamp or a causal derived
minute-end timestamp. No interpolation, synthetic events, missing-sensor
imputation, guessed unit conversion, duplicate daily averages, or random
row split. At identical high-resolution timestamps, conflicting sensor
values are marked invalid rather than averaged. Broad admissibility
temperature 0–50°C, pH 0–14; negative canonical DO/turbidity/TDS invalid.
Oman zero DO excluded (reported anomaly). Other source minimum is one
retained observation per bin. For a sensor median all retained observations
in its bin must be broadly valid; otherwise the canonical value is missing.
All reported unverified fields are diagnostic, not model input.

## Initial partial build (archived): 18 December 2026

Input: 681,029 source rows in original files including the 6,359
late-offline Oman rows excluded, and 7,375 AquaSmart raw rows in
IoTPond10/11/12. The three AquaSmart copies match the original full-audit
SHA256 after CRLF line-ending normalization. Missing ponds: 1, 2, 3, 4,
6, 7, 8, 9. No fabricated replacements.

| Source | Master rows | Eligible 1-min temperature + pH | Eligible 1-min temperature + pH + DO |
|---|---:|---:|---:|
| Oman | 15,163 | 15,142 | 15,141 |
| Colombia | 4,345 | 0 | 0 |
| KU-MWQ (2 depths) | 18,424 | 9,212 | 0 |
| Indonesia (quality-only) | 48,081 | 0 | 0 |
| AquaSmart (3/11 ponds) | 466 | 456 | 0 |
| **Total** | **86,479** | **24,810** | **15,141** |

Complete three-sensor rows across both cadences: 19,486. Contiguous
five-minute-history/future anchors: 19,300 two-sensor and 14,984
three-sensor. These counts do not represent incidents or training labels.
Five new unit tests pass. Independent real-data equivalence checks of
the V3 three-sensor timestamps/values, unique canonical keys and
non-eligible hourly/Indonesia flags also pass.

## Full AquaSmart build from the researcher's local repository

From `smart-aquaculture` root (Windows CMD, edit the ZIP paths to match your PC):

```cmd
python -m pip install "pandas>=2,<3" numpy openpyxl
python P-UrgSync/data/unified/build_unified.py --oman "path/DO-Forecasting-Tilapia-Dataset.zip" --colombia "path/Colombia.zip" --ku "path/KU-MWQ.zip" --indonesia "path/Indonesia.zip" --aquasmart "../AquaSmart/AquaSmart-v2-FL-SMPC/dataset" --aquasmart-audit P-UrgSync/data/results/full_audit.json --output-dir P-UrgSync/data/unified/results/full_unified
python -m unittest discover -s P-UrgSync/data/unified -p "test_*.py" -v
```

The `--aquasmart` argument accepts that directory or a ZIP of its CSVs.
Use source metadata from the original full audit. The script validates
every expected file hash (exact bytes or CRLF-only normalization),
including expected rows, and refuses missing ponds unless
`--allow-partial-aquasmart` is explicitly passed. The completed full run
is documented below. Keep datasets outside Git as generated artifacts;
commit the script, tests, docs and manifest.


## Complete build — all 11 AquaSmart ponds (18 December 2026)

The researcher supplied the missing raw files. All eleven source file
SHA-256 digests match the original full audit exactly (no newline
normalization needed). The full unification run succeeded with **no missing
ponds**. Input: 1,788,624 original records across the five source datasets,
including all 1,114,970 AquaSmart source records. Counts are original
inputs, not independent prediction samples. 6,359 late offline Oman
records excluded, 81,215 cross-pond exact copies excluded, 6,494
unparseable/non-explicit time records discarded, and 585 additional
same-precise-timestamp records collapsed (conflicting sensor values
invalidated). Indonesia minute-level records are not treated as duplicate
precise timestamps. The result is 546,673 harmonized observations.

| Source | Master rows | Eligible one-minute temperature + pH | Eligible one-minute temperature + pH + DO |
|---|---:|---:|---:|
| AquaSmart (11/11 ponds) | 460,660 | 399,930 | 0 |
| Oman | 15,163 | 15,142 | 15,141 |
| KU-MWQ (two depths, same pond) | 18,424 | 9,212 | 0 |
| Indonesia (quality-only) | 48,081 | 0 | 0 |
| Colombia (hourly) | 4,345 | 0 | 0 |
| **Total** | **546,673** | **424,284** | **15,141** |

Available canonical values (not necessarily eligible learning samples):
temperature 546,624; pH 476,653; DO 19,486; turbidity 436,320; TDS 48,081.
The main master CSV contains *all* harmonized observations, including
flagged or incomplete rows. Rows across source series/cadences must
never be interpreted as one chronological pond sequence.

| Derived file | Rows |
|---|---:|
| unified_real_water_quality.csv | 546,673 |
| tinyml_1min_temperature_ph.csv | 424,284 |
| tinyml_1min_temperature_ph_do.csv | 15,141 |
| unified_3sensor_all_cadences.csv | 19,486 |
| external_hourly_colombia.csv | 4,345 |

Ready contiguous five-minute-history/future anchors: 235,638 two-sensor
(78,882 train; 54,639 validation; 97,884 test; 4,233 external candidate)
and 14,984 three-sensor (3,669 train; 3,679 validation; 7,636 test).
These are eligible anchor points without labels, not independent
incidents. The two-sensor eligible-minute file includes 161,624 train,
79,562 validation, 173,886 test and 9,212 external-candidate rows.
These counts are distinct from the overlapping V2/V3 learning contexts.

Verification: all five final CSV hashes match the full manifest, unique
canonical keys verified, broad unit ranges checked, all AquaSmart DO
remains in unverified reported fields, Colombia hourly and Indonesian
quality-only rows remain excluded from minute windows, and the
three-sensor minute file has **exactly the same SHA-256** as the initial
partial build (validated previously against V3). The 5 unification tests
pass. The full manifest is archived as `full_build_manifest.json` in Git
and `unification_manifest.json` in the dataset ZIP. Original sources are
unchanged; no model training or ESP32 test performed during this build.

**Remaining limitation:** substantially more real pH/temperature data are
available, but usable high-frequency DO remains concentrated in Oman.
Do not fill missing DO with predictions or convert questionable AquaSmart
reported units purely to enlarge the three-sensor training set. A true
multi-site three-sensor minute experiment still needs additional
calibrated traces, and labels must be derived within source/partition
using an explicit downstream target definition.
