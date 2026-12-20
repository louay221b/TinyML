# AquaSmart Oman–GAIN v3.0 — frozen measurement corpus

20 December 2026. The chosen three-sensor measurement dataset for the
next P-UrgSync experiment contains **only Oman and GAIN Poland**.
It supersedes the broader v2.0 multirate view for this specific experiment,
not the historical master or V7 results. No synthetic measurements,
upsampling, interpolation, pooling as a single chronological trace, new
model fit, biological ground truth, or policy replay.

## Inputs and attribution

- Oman: Al-Khaldi et al., Sensors 26 (2026) 4242,
  https://doi.org/10.3390/s26134242;
  https://github.com/AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset.
  From the already verified AquaSmart Unified Real Dataset v1.1
  three-sensor member; existing right-edge minute aggregates and legacy
  partitions preserved exactly. Raw source and derivation documented in
  the v1.1/base README. This archive is not a new raw Oman verification.
- GAIN Nowe Czarnowo, Poland: https://doi.org/10.5281/zenodo.5863000
  (CC BY 4.0). Pinned ZUT_data_archive.zip. Join exact UTC timestamps of
  inflow pH, DO and temperature; no approximate matching or resampling.
  Outflow pH file contains no observations. All 81,234 exact triplets
  pass the provisional numeric screen. Individual channels have median
  spacing 124 s; triplet series median is 125 s, p95 134 s.

Cite the original sources and disclose derivations. The generated corpus
is a private research artifact; Git contains code, docs and aggregate
audit only. Verify source permissions before redistribution.

## Frozen data allocation

| Source | Role | Rows |
|---|---|---:|
| Oman offline | Legacy training | 3,756 |
| Oman live | Legacy validation | 3,719 |
| Oman live | Previously examined chronological test | 7,666 |
| GAIN inflow | Reserved external native-cadence evaluation | 81,234 |
| Total | | 96,375 |

Two geographical monitoring sites, three source series (Oman offline and
live share a node). No random row split. GAIN stays outside fitting,
preprocessing calibration and threshold selection. Its aggregate quality
and variation coverage have been inspected, so it is not a blindly
unseen corpus. It does not meet the original V7 continuous one-minute
eligibility criterion. A prospective multirate evaluation protocol is
needed before policy/model selection. Oman old test is exploratory;
do not choose versions from it.

## Fields

- source/site_group/series_id/species: provenance.
- timestamp_recorded/timestamp_utc: original available clock and canonical
  UTC. Oman local reported UTC+04; GAIN explicit UTC.
- timestamp_kind/clock_basis: right-edge minute aggregate or exact
  simultaneous sensor observation, not equivalent measurement mechanisms.
- source_partition/evaluation_role: frozen roles above.
- reference_cadence_s: Oman 60; GAIN 124 (individual native median);
  actual aligned median 125.
- actual_elapsed_s: elapsed seconds from previous retained row in that
  source/series (including gaps or partition crossings, for audit).
- reset_required/segment_id: causal continuity rule, strictly 60 s for
  Oman and no more than 186 s (1.5×124) for GAIN, reset on source/series,
  partition change or nonpositive interval. The 186 s engineering limit
  is inherited from v2.0, not fitted to any model result.
- segment_elapsed_s: blank on a reset; otherwise actual elapsed seconds.
- temperature_c/ph/do_mg_l: physical-unit measurements/legacy aggregates.
  Broad numeric checks (T 0–50°C, pH >0 and <=14, DO >0, finite)
  are not a calibration guarantee or biological normality test.
- quality_status: legacy_screened (Oman), broad_screen_pass (GAIN).
- source_file/source_rows: one-based input table data-record reference.
  GAIN field order pH, DO, temperature; Oman row reference points to
  the frozen v1.1 derived member.

## Descriptive audit (not model labels)

Existing application error budgets are 0.5°C, 0.2 pH, 0.75 mg/L DO
(V4–V7). They are not biological hazard boundaries or species-specific
safe ranges. Change > budget with 1e-9 numerical tolerance for equality.
Two diagnostics are included:
1. Adjacent absolute sensor changes within a segment (no gaps or resets).
2. At a bracketed anchor, actual observed maximum absolute change from
   anchor value in (t,t+300s]. Segment must extend at least 300 s backward
   and forward; future values after 300 s are not included.
   This is a descriptive observed-departure count, NOT the V4
   counterfactual refresh-versus-hold benefit label. No feature or target
   table generated. Multiple overlapping anchors and consecutive runs
   are correlated and must not be counted as independent incidents.

| Source | Segments | Bracketed ±300 s anchors | Exact ±300 s endpoints | T positive | pH positive | DO positive |
|---|---:|---:|---:|---:|---:|---:|
| Oman | 24 | 14,984 | 14,984 | 21 | 46 | 12,161 |
| GAIN | 3,566 | 62,207 | 0 | 15 | 14 | 79 |

GAIN has much longer coverage but sparse rapid variation, especially pH.
This does not establish that synchronization hold errors are rare;
small successive changes can accumulate. No assumption of uniform
sampling, independent events, or identical observation opportunities.
The gap sensitivity diagnostic is not a model-selection sweep. The
default stays 186 s; interpret policy results separately by site,
including elapsed-time-aware metrics. Do not report continuous-time
violations between measurements as directly observed.
No claim of model superiority, pH prediction improvement, or hardware
validation follows from this preparation.

## Files and reproduction

- oman_gain_measurements.csv: single canonical 96,375-row corpus.
- audit.json: source checksums, coverage, source and partition diagnostics,
  sensitivity counts, output checksum.
- prepare_oman_gain.py, test_oman_gain.py: standalone preparation/test code.

From repository root, Python with pandas >=2,<3 and NumPy:

```powershell
python -m pip install "pandas>=2,<3" numpy
python P-UrgSync/data/oman_gain_v3/prepare_oman_gain.py --base "AquaSmart_Unified_Real_Dataset_v1_1.zip" --gain "ZUT_data_archive.zip" --output-dir "oman_gain_output"
python -m unittest discover -s P-UrgSync/data/oman_gain_v3 -p "test_*.py" -v
```

Output directory must not already exist. Hash mismatch fails closed.
Exclude raw and derived observations from public Git. Preserve V7 and
all prior archives unchanged.
