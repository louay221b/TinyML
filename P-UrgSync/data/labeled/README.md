# P-UrgSync V4 — independent-sensor synchronization dataset

## Objective

Use each observed, validated channel independently; unavailable sensors
remain absent. The frozen unified master (schema 1.0, SHA-256
`eb6580ef8f1103dc5173e3343a38bd25808afc659e987880d99af9fb04206ee8`)
is unchanged. This version prepares learning labels, **not** a new trained
model and **not** biological hazard ground truth. It preserves the
communication-oriented V3 objective rather than the V2 operating-range
crossing objective. Changes in eligibility mean V3 and V4 context counts
are not directly comparable.

For a sensor channel, let x(t) be its causal minute median and x(t-a) the
hypothetical last successfully synchronized value (age a in 1..14 min).
For five future minutes, compare how often absolute DT error exceeds the
channel budget if the last value is retained vs refreshed at t.
The signed benefit is hold violations minus refresh violations, in [-5,5].
The binary label is 1 iff benefit > 0. No weighted composite score.
These are counterfactual zero-order-hold outcomes, assuming no additional
update within the future horizon and immediate successful delivery if
refreshed. They are not measured network performance or actual incidents.

| Sensor | Frozen V3 provisional application error budget |
|---|---:|
| temperature_c | 0.5 degrees C |
| ph | 0.2 pH units |
| do_mg_l | 0.75 mg/L |

These budgets are configurable engineering assumptions, not fish safety
limits, and have not been tuned on the V4 test data. Include sensitivity
analysis and application justification later, not now.

## Leakage prevention and guard eligibility

- Existing chronological train / validation / test boundaries are retained.
- KU-MWQ is external_candidate, never fitted or used for model selection.
  Both depths are from the same pond, not independent sites.
- Colombia hourly data and Indonesia quality-only data excluded.
- Every sensor run is contiguous at 60 s, same source, series, partition.
  No missing-value imputation, upsampling, synthetic events or unit inference.
- Five prior minutes plus anchor (6 observations) used for causal features.
  Five observed future minutes are used **only** to generate labels.
- Age state is eligible only if its actual previous value exists in that
  same contiguous run and every intervening/current channel error is
  within budget. This stricter condition excludes states that would
  already have triggered a channel guard. Another sensor's decision
  may still make a state unreachable in a joint replay.
- A 15-minute heartbeat is the intended runtime fallback; age 15+ is
  therefore excluded. At deployment the guard, heartbeat, missing sensor
  handling and reset/warmup logic must operate on actual last-send state.
- Do not randomly split expanded rows; ages overlap heavily. Evaluate
  by full sequential replay, per series and source, not just by context
  classification metrics. A shared validation set across sources permits
  temporal testing, not a held-out-site proof for DO.

## Compact CSVs and expansion

One CSV per sensor and partition; one row per **sensor-specific observed
anchor**. Counts of anchors across sensors can overlap at the same time.
Each row provides causal base features `current, mean, std, change_per_min`.
For ages 01..14, `error_age_XX` is current minus hypothetical last-sent
value, `benefit_age_XX` is the future-derived signed outcome. Both blank
if ineligible, never interpret blank as negative or zero. A row may have
no eligible age. `refresh_violations`, `positive_context_count`, and
`eligible_context_count` are target/audit metadata, not model inputs.
`valid_count, mad, range` describe the current observed minute only.
Optional quality features are source-dependent; counts may reflect
native sample cadence rather than sensor noise.

The `expand_contexts(frame)` generator in build_labels.py converts compact
anchors into regular per-age labelled rows. Use only the six `FEATURES`
(or the nine `EXTRA_FEATURES` if justified) as model inputs. IDs, timestamp,
partition, label, benefit, audit counts and any future-related values are
excluded from X. The compact representation avoids repeated rows and
large files on disk.

Example from repo root, after generating the files:

```python
import sys
import pandas as pd
sys.path.insert(0, "P-UrgSync/data/labeled")
from build_labels import expand_contexts, FEATURES
anchors = pd.read_csv("P-UrgSync/data/labeled/results/v4/ph_train.csv")
rows = pd.concat(expand_contexts(anchors), ignore_index=True)
X = rows[FEATURES]
y = rows["label"]
```

## Reproduction (Windows CMD)

Extract the complete unification archive to a directory. From repository
root, replace the path with the directory containing the master and manifest.

```cmd
python -m pip install "pandas>=2,<3" numpy
python P-UrgSync/data/labeled/build_labels.py --master "path/unified_real_water_quality.csv" --unification-manifest "path/unification_manifest.json" --output-dir P-UrgSync/data/labeled/results/v4
python -m unittest discover -s P-UrgSync/data/labeled -p "test_*.py" -v
python P-UrgSync/data/labeled/verify_labels.py --master "path/unified_real_water_quality.csv" --directory P-UrgSync/data/labeled/results/v4
```

## Completed build — 18 December 2026

| Sensor | Partition | Anchors | Eligible contexts | Positive contexts | Anchors with >=1 positive context |
|---|---|---:|---:|---:|---:|
| Temperature | Train | 78,893 | 1,012,548 | 81 | 44 |
| Temperature | Validation | 54,639 | 710,990 | 406 | 103 |
| Temperature | Test | 139,586 | 1,839,844 | 769 | 216 |
| Temperature | External candidate | 8,466 | 108,956 | 215 | 92 |
| pH | Train | 78,882 | 1,002,880 | 1,707 | 504 |
| pH | Validation | 54,639 | 709,955 | 724 | 182 |
| pH | Test | 97,932 | 1,229,181 | 16,694 | 5,374 |
| pH | External candidate | 4,233 | 54,478 | 0 | 0 |
| DO | Train | 3,669 | 10,858 | 2,674 | 1,325 |
| DO | Validation | 3,679 | 9,589 | 2,359 | 1,236 |
| DO | Test | 7,636 | 18,008 | 4,284 | 2,367 |

Totals: 532,254 sensor-specific anchors and 6,707,287 eligible age
contexts, including 29,913 positive contexts. Overlap does not represent
independent samples or incidents. Severe class imbalance for temperature
and pH, especially training temperature; KU pH has no positive examples
under this target. DO has one high-frequency site (Oman), and its many
positive contexts are not independently verified low-oxygen events.
No new model experiments or ESP32 measurements performed. The numerical
build is stored in label_manifest.json; generated CSVs remain outside Git.

## Additional source candidates (not integrated or verified)

- Islam et al. (2026), https://doi.org/10.17632/66gw2vjr7n.2:
  34,940 raw observations from three ponds, temperature/pH/DO/NH3/TDS.
  Obtain `01_All_Ponds_Integrated_Raw_Data.csv`, not imputed data. Inspect
  true within-pond timestamp cadence, units, calibration, missingness,
  duplicates, contiguous windows and target support before inclusion.
- Furqan (2022), https://doi.org/10.34820/FK2/CF0VNY:
  5,439 observations from smart aquaculture sensors, including oxygen,
  temperature, pH and conductivity. Cadence and oxygen units unverified.
- Al-Khaldi et al. (2026), https://doi.org/10.3390/s26134242:
  Extended Oman campaign of 624,706 readings is available upon reasonable
  request to corresponding author. More temporal/event diversity, not a
  new independent site; measurements are reported by sensor, not
  independent reference instrument.
- Ask original AquaSmart authors about oxygen units, calibration, and
  anomalous ranges before considering recovery. No inferred conversion.

A new source must be audited at its native frequency; do not interpolate
hourly or ten-minute records to one-minute training observations. Preserve
source/site IDs and set aside a disjoint site for external evaluation if
a suitable new site is available. Rerun labelling after a versioned master
update, not by mixing synthetic records into V4.
