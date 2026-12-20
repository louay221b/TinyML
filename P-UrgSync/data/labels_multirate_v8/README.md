# P-UrgSync V8 — native-time predictive synchronization labels

20 December 2026. Frozen corpus: AquaSmart Oman–GAIN Final v3.0,
96,375 measurements. The protocol was committed before generation
(commit 62903f361c7034d378e6554d98e9b9a23aca6430).
This stage builds counterfactual supervised labels, not trained models,
measured network results, biological outcomes or new ESP32 results.

## Method

Retain V4 application error budgets (T 0.5°C, pH 0.2, DO 0.75 mg/L;
epsilon 1e-10) and the 300 s lookback/future horizon, 900 s heartbeat.
For each actual timestamp t and sensor, consider every actual previous
timestamp s with 0 < t-s < 900 s in the same frozen segment. A context
is permitted only if every observed single-channel error between s
(excluded) and t (included) is within budget. This is a hypothetical last
successful send state, not necessarily reachable in a joint policy.
Features: current, sample mean, population std, endpoint change divided
by actual elapsed minutes, signed DT error, actual last-send age in minutes.
History uses only observed samples in [t-300,t], with at least two
samples and a segment start covering the past 300 s. Future labels use
only observations in (t,t+300], with endpoint coverage (segment extends
through t+300) and at least one future observation. No synthetic samples
or exact endpoint interpolation. Future anchors/labels must never be
used to decide whether an online row is inference eligible.

For each eligible state:
hold = number of future observations whose absolute error against x(s)
exceeds the budget; refresh = number against x(t). Benefit = hold -
refresh; label = 1 iff benefit > 0. Count is on observed opportunities,
not durations or continuous-time variability; benefit/future_count
is available for audit and has the same sign. No further delivery
in the counterfactual horizon, immediate successful refresh assumed.
Oman has 6 history samples and 5 future samples; GAIN has 2–6 history
samples and 2–5 future samples under this coverage rule. Sample counts
differ with cadence. Sample mean/std plus time-correct slope and age
preserve V4 features on Oman. Do not add a cadence feature learned only
at a constant rate or assume rate robustness without testing.

## Results

| Partition | Sensor | Anchors | Contexts | Positive contexts | Positive anchors | Positive-anchor runs |
|---|---|---:|---:|---:|---:|---:|
| Train Oman | T | 3,669 | 51,147 | 14 | 10 | 5 |
| Train Oman | pH | 3,669 | 50,456 | 638 | 158 | 9 |
| Train Oman | DO | 3,669 | 10,858 | 2,674 | 1,325 | 683 |
| Validation Oman | T | 3,679 | 51,120 | 17 | 13 | 6 |
| Validation Oman | pH | 3,679 | 50,626 | 674 | 160 | 7 |
| Validation Oman | DO | 3,679 | 9,589 | 2,359 | 1,236 | 680 |
| Historical test Oman | T | 7,636 | 106,581 | 190 | 80 | 16 |
| Historical test Oman | pH | 7,636 | 106,036 | 861 | 199 | 10 |
| Historical test Oman | DO | 7,636 | 18,008 | 4,284 | 2,367 | 1,348 |
| External GAIN | T | 62,207 | 414,948 | 172 | 97 | 11 |
| External GAIN | pH | 62,207 | 415,072 | 47 | 22 | 10 |
| External GAIN | DO | 62,207 | 414,190 | 372 | 198 | 90 |

231,573 sensor-anchor rows (77,191 temporal anchors across three channels),
1,698,631 eligible contexts, 12,302 positive contexts. Hypothetical ages
and windows overlap; even consecutive-positive-anchor runs are descriptive
rather than independent physical events. GAIN has markedly lower positive
prevalence (DO 0.090%) than Oman development (DO ~24.6%). No learned
temperature model recommended for primary V8 given only 10 training
positive anchors; V7 DO-only model scope is a natural prospective baseline.
pH has multiple positive anchors but only 9 positive runs in two training
segments. Any pH predictor should be separately justified, exploratory,
and selected using Oman training/validation only. Do not claim improved
pH generalization, tune on GAIN, or balance external/test data.

## Files and safe training interface

One compact CSV for each sensor and split (12 total); one row per
covered anchor even if zero eligible contexts. Metadata identifies source,
site, series, split, segment, timestamp. BASE fields are causal.
age_lag_XX_s is the actual age for that many prior records (not XX minutes);
error_lag_XX is the signed error, benefit_lag_XX is future-derived.
Ineligible states have all three blank. The number of lag slots is
computed from maximum possible actual previous timestamps with age <900;
14 for this corpus. history_count/history_span_s, future_count,
refresh_violations and positive/eligible counts are audit metadata.
Only the six FEATURES can be passed to a model.

```python
from build_labels_multirate import expand_contexts, FEATURES
import pandas as pd
frame = pd.read_csv("results/do_mg_l_train.csv")
rows = pd.concat(expand_contexts(frame), ignore_index=True)
X = rows[FEATURES]
y = rows["label"]
```

No metadata or label/future fields in X. Fit/scaling/quantization only
on Oman train; selection only on Oman validation; chronological old test
reported as exploratory; GAIN reserved for external native-cadence
evaluation. External labels generated and their aggregate feasibility
audited; they are not used for fitting or tuning. Do not fit one model
to the pooled partition files. V7 minute-only eligibility is not met
by GAIN. For sequential replay use all valid measured rows including
tail rows whose future labels cannot be computed; actual last-send
state, mandatory guard/heartbeat/reset, and measured elapsed time.
Rate metrics should be reported by source on common trace and include
traffic per observed decision and per covered time, not an assumed
uniform sample grid. No continuous-time violations claimed.

## Verification and reproduction

8 unit tests pass including 50 seeded irregular traces against a direct
specification, causal feature invariance, actual age, strict heartbeat,
intervening guard, endpoint, duplicate rejection, and whitelist.
12 output files verified, full V4 parity on the same complete Oman
trace (44,952 sensor anchors; 454,421 eligible contexts), independent
direct computation on every positive GAIN anchor plus seeded 1,000
anchors per sensor (3,310 sensor anchors; 21,457 contexts).
V4 source blob 2bc0efee40fbe0a8888609bbbe10e2acb3f6458e as fetched
from P-UrgSync/data/labeled/build_labels.py.

From repo root (PowerShell; extract the measurement archive first):
```powershell
python -m pip install "pandas>=2,<3" numpy
python P-UrgSync/data/labels_multirate_v8/build_labels_multirate.py --measurements "oman_gain_measurements.csv" --output-dir "labels_v8_output"
python -m unittest discover -s P-UrgSync/data/labels_multirate_v8 -p "test_*.py" -v
python P-UrgSync/data/labels_multirate_v8/verify_labels.py --measurements "oman_gain_measurements.csv" --directory "labels_v8_output" --v4-module-dir "P-UrgSync/data/labeled"
```
Input hash locked; no overwrite. Output hashes in label_manifest.json.
Use private archive for observations and labels, public Git for code
and aggregate summaries only.
