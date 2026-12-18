# P-UrgSync V3 data-quality investigation

## External source audit (18 Dec 2026)

Source files supplied by the researcher; raw data are not committed.

- KU-MWQ, Khulna University, https://doi.org/10.17632/34rczh25kc.4
  (`Sensor data for 30 cm.xlsx`, 9,623 rows).
- Siswanto, Aquaponic Fish Pond Water Quality Measurement,
  https://doi.org/10.17632/yd36bx6f8f.2
  (`pond_iot_2023_raw.csv`, 505,730 rows). The filtered file is not used.

Both sources are audited with the V2 reference ranges pH 6.5–8.2 and
temperature 25.5–30.5 °C, 300 s history/horizon and 60 s maximum gap.
These ranges are operating-excursion proxies, not universal fish-health
thresholds. The recorded local times are not interpreted as globally
aligned timestamps. For minute bins, the aggregate is available only at the
right boundary; no artificial sub-minute timestamps or interpolation.
Two future observations in the same out-of-range direction are required,
with the onset witnessed after a normal observation. This differs from
V2's first-event-only combined label.

| Source/representation | Sensor-specific pH eligible windows | Positive windows | Distinct predictable pH onsets |
|---|---:|---:|---:|
| KU native seconds | 1,747 | 12 | 3 |
| KU minute median | 2,822 | 12 | 3 |
| KU minute consensus | 2,817 | 8 | 2 |
| Indonesia minute median | 14,634 | 3,813 | 1,779 |
| Indonesia minute consensus | 51 | 0 | 0 |

KU temperature is 15.6–23.81 °C, below the V2 temperature range; **no**
jointly normal anchors. The Indonesian file has 48,081 recorded minute
timestamps; additional rows at equal timestamps are not necessarily exact
duplicates. Its pH within-minute max–min median is 1.43; 219 raw observations
are outside pH 0–14. The minute median signal has numerous apparent
excursions but these are not robust to rejecting minutes with disagreeing
reference-range states. The consensus check is deliberately conservative,
not a proof of faulty calibration or an appropriate production filter.
Retain Indonesia as an exploratory quality/sensitivity source only.
KU is a small independent pH check, not enough for a conclusive claim.
Do not append these rows to the V2 dataset.

Reproduce (install openpyxl for XLSX reading):

```bash
python -m pip install "pandas>=2,<3" numpy openpyxl
python P-UrgSync/data/external/audit_external_sources.py --ku "path/Sensor data for 30 cm.xlsx" --indonesia "path/pond_iot_2023_raw.csv" --output P-UrgSync/data/results/external_audit.json
```

The committed `external_audit_summary.json` includes source SHA-256 hashes,
timestamp diagnostics, median/consensus sensitivity and joint vs separate
sensor eligibility.

## Sensor-specific AquaSmart V3 candidate

The V2 combined detector requires both current sensors to be in range and
labels the first future event, potentially masking a pH event. Revisit the
original audited measurements to generate independent four-feature pH and
temperature tables. For each target, only that sensor must be valid, in
range at the anchor, and continuous through the lookback and follow-up.
A separate current-value guard is required for each sensor in real replay.
Exact cross-pond four-sensor fingerprints are invalidated in copies even if
the values of another sensor are implausible; conflicting same-timestamp
records are invalidated for the affected sensor. No imputation, rebalancing
or new threshold choice is made. Cutoffs are fixed at V2's chronological
boundaries before constructing the new windows. Nominal history and actual
coverage must stay wholly in the assigned partition.

From smart-aquaculture (after retrieving the existing full audit):

```bash
python P-UrgSync/data/external/prepare_sensor_targets.py --input-dir "../AquaSmart/AquaSmart-v2-FL-SMPC/dataset" --audit-report P-UrgSync/data/results/full_audit.json --v2-manifest P-UrgSync/data/full_chronological_split_summary_v2.json --output-dir P-UrgSync/data/results/sensor_v3
python -m unittest discover -s P-UrgSync/data/external -p "test_*.py" -v
```

Outputs: separate candidate CSVs and `sensor_target_audit_v3.json` for
review. The full raw files were not available to the execution environment,
so only the source audit (complete external files), four synthetic
unit-test fixtures and a small real IoTPond pilot were run here. The full
V3 counts are **not** known and no V3 model has been fit. The existing
V2 split and comparison remain unchanged. This new formulation is informed
by the V2 test results and thus must not be represented as an independent
confirmatory improvement on the same test. Require a new independent
trace with adequate, sensor-calibrated events before a generalization claim.

## Tilapia extension: Oman and Colombia (18 Dec 2026)

A second source audit was executed on the supplied ZIP archives, using the
original raw sensor CSVs and the hourly sheet of the original workbook:

- Oman: Al-Khaldi et al., *Sensors* 26 (2026), 4242,
  https://doi.org/10.3390/s26134242;
  https://github.com/AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset
  (CC BY 4.0 per repository documentation).
- Colombia: Baena-Navarro et al., https://doi.org/10.17632/dgdr2kfbyt.1.

Oman contains 41,663 offline and 102,670 live rows. The offline CSV has
541 additional rows at repeated timestamps and extends to 27 April, beyond
the documented initial campaign. Matching the nearest live timestamp within
3 s after subtracting four hours from the offline clock yields **2,427
offline rows with exact matches in all three sensor values** (163 on
1 April and 2,264 on 9 April), versus zero with no shift. This is evidence
of possible shared records and inconsistent time conventions, not a proved
timezone correction. To prevent contamination, retain the live file
separately and restrict offline to before 1 April (35,304 rows; 6,359
excluded). Some discarded 1 April rows may be legitimate. Duplicate
timestamps collapse only after conflicting sensor values are marked invalid.
The paper identifies zero DO and sunlight-related pH readings as sensor
artefacts; zero DO is invalidated, and pH remains exploratory.

The 5 min history/horizon audit uses independent targets and requires a
normal anchor, coverage through the horizon, and two consecutive future
out-of-reference readings. Native high-frequency readings and minute-end
medians are different persistence views. Minute medians require at least
five distinct timestamps and all observations valid for the sensor; the
strict consensus sensitivity further rejects within-minute disagreement.
The minimum count and consensus are audit design choices, not calibrated
production filters. No raw value or timestamp is fabricated.

| Campaign / target | Native distinct predictable onsets | Minute median distinct predictable onsets | Strict minute consensus distinct predictable onsets |
|---|---:|---:|---:|
| Offline before Apr 1 / temperature V2 | 23 | 2 | 0 |
| Live / temperature V2 | 34 | 3 | 0 |
| Offline before Apr 1 / pH V2 | 211 | 14 | 2 |
| Live / pH V2 | 634 | 29 | 0 |
| Offline before Apr 1 / DO <5 mg/L | 10 | 3 | 0 |
| Live / DO <5 mg/L | 4 | 1 | 0 |
| Offline before Apr 1 / DO <3 mg/L | 0 | 0 | 0 |
| Live / DO <3 mg/L | 0 | 0 | 0 |

pH 6.5–8.2 and temperature 25.5–30.5 °C remain **V2 reference
excursions**, not universal tilapia limits. DO <5 mg/L is a provisional
warning proxy; DO <3 mg/L is the hypoxia reference used by the Oman paper.
The counts are distinguishable *observed threshold onsets*, not validated
biological incidents; a single fluctuating episode may contain multiple
onsets. The pH 6.5–9 sensitivity is also included in the JSON report.
No hypoxia onset is predictable under the selected audit rules. For
minute-median pH, 45 offline and 63 live positive windows correspond to
only 14 and 29 distinct onsets, respectively; strict consensus reduces
these to 2 and 0. It does not prove that all rejected events are artefacts.

Colombia has 4,345 complete hourly measurements (1 Jan to 30 Jun 2024)
and 182 daily summaries of the same data, not extra independent samples.
It contains temperature, pH, DO and turbidity. Seven hourly DO samples
are below 5 mg/L; none below 3 mg/L. No confirmed two-hourly-reading DO
onset occurs. It cannot be used for five-minute targets, and must not be
upsampled to that cadence. It may support a separate hourly synchronization
experiment with an explicitly separate target definition.

**Decision:** Oman is a useful candidate three-sensor trace for temporal
replay and exploratory sensor-based prediction, but its audited low-DO
and stable pH episodes are too scarce for a strong independent rare-event
validation. Do not concatenate it with the catfish AquaSmart trace or
the hourly Colombia data as interchangeable observations. Retain V2,
complete the independent sensor target extraction from the full AquaSmart
source, and develop a multi-sensor synchronization replay with separate
per-sensor error budgets and a direct current-state guard. Acquire further
calibrated excursions before asserting physiological event prediction.
The Oman paper also describes an extended May–June deployment; the supplied
archive does not contain those high-frequency records. Request them if
available and verify their provenance before using them as independent data.

Reproduce from the repository root (CMD/Git Bash, one line):

```bash
python -m pip install "pandas>=2,<3" numpy openpyxl
python P-UrgSync/data/external/audit_tilapia_sources.py --oman "path/DO-Forecasting-Tilapia-Dataset.zip" --colombia "path/Water Quality Monitoring Dataset for Tilapia (Oreochromis niloticus) Aquaculture in Montería, Colombia (2024).zip" --output P-UrgSync/data/results/tilapia_audit_summary.json
python -m unittest discover -s P-UrgSync/data/external -p "test_*.py" -v
```

The committed `tilapia_audit_summary.json` contains source-member hashes,
observed ranges, time-offset matching diagnostics, per-campaign and
per-target counts and limitations. Eight external-audit unit tests passed
(including four new regression tests). No new model has been trained, no
ESP32 measurements have been made, and no new data have been appended to V2.
