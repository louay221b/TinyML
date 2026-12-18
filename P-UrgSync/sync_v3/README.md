# P-UrgSync V3 — predictive synchronization replay, exploratory protocol

## Hypothesis and frozen experimental design

The V2 biological-reference excursion task stays unchanged. Because reliable
low-pH/low-DO excursions remain scarce, V3 investigates a different,
communication-oriented target: whether refreshing the digital twin now would
reduce future stale-value threshold violations. This is an auxiliary
synchronization target, **not** a biological risk label. No V2 F1 or event recall
is directly comparable to V3 replay metrics.

Use Oman's supplied raw data only, verifying the two member hashes from
the external audit. Offline rows before 1 April 2026 are development/training;
the separate live campaign through 5 April 00:00 local (minute end) is validation
and the remainder is temporal test. The calendar boundary is a provisional
choice made before this replay, not an independent new site. The full trace
was previously audited, so this is exploratory. No train/validation/test
history, future label horizon or replay state crosses boundaries or missing
minutes. Retain only synchronized three-sensor minute medians, with at least
five distinct timestamps and all readings valid for all three sensors, as in
the previously audited median view. No interpolation. Right-edge timestamp.
Raw values and zero-DO anomalies are handled as documented in the audit;
remaining medians are not separately reference-meter validated.

Replay at one-minute decision intervals; packet contains all three readings
and the receiver holds last transmitted values. Instant, lossless deliveries,
no retransmission, no link contention. Reset at gap/partition; first sample
is a packet. Missing minutes are unobserved, not successful synchronization.
The error budgets are **experimental application tolerances**: temperature
0.5 °C, pH 0.2, DO 0.75 mg/L, not biological limits or calibration guarantees.
Heartbeat 15 minutes; causal lookback 5 minutes (six minute values incl. t);
prediction horizon 5 minutes. A reactive guard sends if **any** present
deviation exceeds its budget or heartbeat is due. An optional predictor
can transmit earlier. No weighted score or hand-selected alpha/beta.

For each feasible historical last-send age 1..14, construct a hypothetical
hold state with all current deviations within budget. Each independent
sensor model has six features: current, trailing mean, std, five-minute
change per minute, signed deviation to last sent, age. The target compares
future violation counts if holding the old value for five minutes versus
refreshing once now and holding the new value. Label 1 if refreshing reduces
that sensor's count; 0 otherwise. It is an oracle training label using only
future observations; actual online decision uses causal features. The context
rows overlap and are counterfactual sampled states, not independent incidents
or actual packets. Initial/gap warmup uses only guard.

Compare full-rate, periodic (2,5,10,15 min), guarded periodic, guard-only,
linear extrapolation with the same counterfactual benefit, logistic regression,
depth-limited tree, small float neural network and its INT8 Python reference.
All learned models trained on offline only; scaler train-only. Predictor sends
when ANY sensor score meets candidate threshold. Select each policy on the live
validation prefix by minimizing pre-update any-sensor violation rate subject
to at most 10% relative packet-rate overhead vs guard-only validation, then
minimum packet rate, then threshold preference. Guard-only is a fallback
candidate. Fixed periods and all chosen policies evaluated on the same test
minutes with frozen settings. A test constraint violation is reported, not
retuned. All test scores saved after selection manifest. No claims of hardware
energy or network latency. One-minute pre-update error measures the receiver
state before the current sensing decision, not continuous-time error; post-
update guard satisfaction holds by construction under instantaneous delivery.
The useful tradeoff is pre-update error versus transmitted packets.

## Reproduction

From repository root (Python 3.12 used here):

```bash
python -m pip install -r P-UrgSync/models/requirements.txt
python P-UrgSync/sync_v3/replay.py --oman "path/DO-Forecasting-Tilapia-Dataset.zip" --output-dir P-UrgSync/sync_v3/results/experiment_v3
python -m unittest discover -s P-UrgSync/sync_v3 -p "test_*.py" -v
```

The script exports three labelled context CSVs, per-policy test replay CSVs,
the complete validation selection manifest, replay report, fitted local joblib,
and INT8 reference parameters. Do not load untrusted joblib files. Generated
large CSVs and models are ignored; committed summaries and reference parameters
provide auditability without redistributing source records. Context checksums
are in the report; numeric CSV representations and model fits may vary by
library/platform version. The exact source member hashes are enforced.

## Actual first replay (18 December 2026)

| Split | Valid minute observations | Segments | Labelled contexts | Positive temperature / pH / DO contexts |
|---|---:|---:|---:|---:|
| Train | 3,756 | 17 | 29,868 | 6 / 343 / 8,839 |
| Validation | 3,719 | 4 | 29,676 | 5 / 380 / 8,275 |
| Test | 7,666 | 3 | 59,550 | 80 / 408 / 16,406 |

The decision rate denominators are all 7,666 test observations for traffic,
and 7,663 non-reset decisions for pre/post-update error rates. Training
temperature positives are particularly scarce. DO dominates the replay error.

| Policy | Test packets | Packet reduction vs full | Pre-update any-sensor violations | Post-update any-sensor violations |
|---|---:|---:|---:|---:|
| Full rate | 7,666 | 0.00% | 2,502 (32.65%) | 0 |
| Periodic 2 min | 3,834 | 49.99% | 2,858 (37.30%) | 1,246 |
| Periodic 5 min | 1,534 | 79.99% | 3,174 (41.42%) | 2,481 |
| Periodic 10 min | 768 | 89.98% | 3,368 (43.95%) | 3,020 |
| Periodic 15 min | 512 | 93.32% | 3,497 (45.63%) | 3,238 |
| Reactive guard | 2,681 | 65.03% | 2,655 (34.65%) | 0 |
| Guarded periodic (15 min selected) | 2,681 | 65.03% | 2,655 (34.65%) | 0 |
| Linear predictive | 2,795 | 63.54% | 2,638 (34.43%) | 0 |
| LR predictive | 2,713 | 64.61% | 2,659 (34.70%) | 0 |
| DT predictive | 2,695 | 64.84% | 2,654 (34.63%) | 0 |
| Float NN predictive | 2,859 | 62.71% | 2,578 (33.64%) | 0 |
| INT8 NN reference predictive | 2,839 | 62.97% | 2,582 (33.69%) | 0 |

The float NN reaches the fewest pre-update violations among the adaptive
policies; INT8 nearly matches it. The reference INT8 policy has 73 fewer
violation observations than reactive guard (2.75% relative reduction,
0.95 percentage-point reduction) with 158 additional messages (5.89%
relative increase). Relative to the linear baseline, it has 56 fewer
violations but 44 more messages. It does **not** dominate guard on both
metrics, and most packet savings vs full transmission are due to the guard,
not the learned predictor. LR has more violations than guard despite more
messages. Current guard makes post-update errors satisfy the budgets by
construction. Full-rate pre-update errors remain large because DO changes
between minute observations even when every observation is transmitted.
These are observed sample-point errors, not outage durations or fish risk.

Validation guard packet rate 31.33%, cap 34.46%; INT8 selection threshold
0.6 with 1,261 packets (33.91%) and 1,097 pre-update violation observations
on validation. Test packet rate 37.03% exceeds the **absolute validation
cap** due to temporal shift, although overhead relative to test guard is
5.89%, within 10%. No threshold or budget retuning on test. The reference
NN has three separate 6→8→1 networks: 168 int8 weights + 27 int32 biases
(276 bytes of parameter arrays, not including scales, preprocessing, buffers,
code, or actual MCU memory). Float normalization/requantization and sigmoid
are used; not a hardware implementation.

Six additional replay tests pass. This is an initial same-site exploratory
experiment, not a demonstrated independent generalization or superiority.
Next experiments should predefine tolerance/cadence sensitivity and assess
matched-traffic Pareto points plus paired temporal-block uncertainty, with
further calibrated data. ESP32 actual memory/latency/energy remains pending.
