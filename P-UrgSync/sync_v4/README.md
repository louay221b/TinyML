# P-UrgSync V4 — per-sensor models and joint sequential synchronization replay

Experiment completed 18 December 2026. This is a **software replay** from
real observations, not an ESP32 deployment, and not a biological anomaly
classifier. The unit-uncertain/irregular sources added to unified master
1.1 are preserved for audit but not used here. Use the original frozen
schema 1.0 master and V4 labels, whose SHA-256 values are checked.
Training and threshold selection do not receive test or external labels.

## Fixed protocol

See protocol.json, written before executing the training/replay. Six causal
inputs per sensor: current, mean, std, change/min, signed error relative
to last acknowledged value, and age in min. One fitted estimator per
sensor and family. The V4 positive label means refreshing now would
reduce five-minute future error-budget violations vs holding the old
value, not a fish-health emergency. All positive train contexts retained;
negative contexts randomly sampled without replacement using seed 42,
at most 100,000 and nominally 40x positives with 20,000 minimum if
available. Balanced sample weights, not probability calibration; no
synthetic measurements. Standardization and INT8 calibration use only
sampled training inputs. The decision tree and RF use raw features.
No model architecture search. Scikit-learn 1.8, NumPy 2.3.5, pandas 2.2.3.

| Sensor | Available training contexts | Sampled contexts | Sampled positives |
|---|---:|---:|---:|
| Temperature | 1,012,548 | 20,081 | 81 |
| pH | 1,002,880 | 69,987 | 1,707 |
| DO | 10,858 | 10,858 | 2,674 |

These positive contexts overlap, representing only 44, 504, and 1,325
distinct training time anchors respectively. No assumption of independence.
LR C=1; DT depth <=5; RF 8 trees depth <=5; NN 6-8-1; INT8 reference of
NN with int8 weights/activations and int32 bias/MAC, float requantization
and sigmoid. The temperature and DO MLPs reached max_iter=100 with
convergence warnings; preserve them, do not imply optimization complete.

## Deployment-oriented replay

Fixed configuration per source/series: AquaSmart temperature+pH, Oman
temperature+pH+DO, KU 30cm temperature+pH and KU 60cm temperature only.
Rows missing any configured sensor are excluded from joint replay; gaps
and split starts force restart and initial full-vector packet. KU depths
are the same pond, evaluated separately from validation/test. There is
no external DO validation. No artificial values or cross-gap history.
At each minute, check guard (absolute difference > budget) OR 15-minute
heartbeat OR max independent predictor score >= selected threshold.
A packet refreshes the whole configured vector. Warmup uses guard only.
Predictive features at inference require **past only**, including final
rows of runs without known future labels.

The budgets 0.5 C, 0.2 pH, 0.75 mg/L are provisional application-error
requirements, not biological thresholds. Compare with periodic
transmission every 1/2/5/10/15 minutes (unguarded), reactive guard+heartbeat,
validation-selected guarded periodic, and linear five-minute projection.
Linear score is predicted number of violations avoided divided by 5.
Selection of thresholds uses validation only, requiring at most 10%
additional packets relative to the reactive baseline **in each source**,
not just pooled. Minimize total pre-update any-channel violation count,
then packets, then higher threshold. A no-predictive fallback is
available. Frozen validation selection before test replay and external
evaluation. No absolute cap enforcement during test; distribution shift
can cause more than 10% overhead.

Pre-update violation is one nonreset minute at which at least one
configured channel exceeds its absolute error budget relative to the
last received measurement **before** making the current decision.
Even full-rate transmission can have pre-update violations (between
successive observations). Post-update violations are zero for guarded
policies under instantaneous, successful full-vector reception; not a
proof of network reliability or physical safety. Reset packets included
in traffic totals but excluded from pre/post error denominators.
Traffic is packet count, not bytes or energy.

## Results (chronological test; 173,885 complete rows, 30,939 reset packets,
142,946 nonreset decisions)

| Policy | Validation packets / pre violations | Test packets | Test pre violations | Test packet overhead vs reactive | Test pre violations reduced vs reactive |
|---|---:|---:|---:|---:|---:|
| Reactive | 10807 / 1201 | 41558 | 4913 | 0% | 0% |
| Guarded periodic (fallback) | 10807 / 1201 | 41558 | 4913 | 0% | 0% |
| Linear | 10877 / 1185 | 41854 | 4721 | 0.71% | 3.91% |
| LR | 11797 / 1184 | 50605 | 4321 | 21.77% | 12.05% |
| DT | 11390 / 1194 | 43713 | 4665 | 5.19% | 5.05% |
| RF | 11056 / 1190 | 41989 | 4869 | 1.04% | 0.90% |
| NN (float) | 11028 / 1185 | 43837 | 4457 | 5.48% | 9.28% |
| NN INT8 | 11018 / 1187 | 42529 | 4742 | 2.34% | 3.48% |
| Full | 79562 / 1110 | 173885 | 4067 | 318.42% | 17.22% |

LR wins the specified validation objective by **one violation** over
linear/NN yet uses 920 more packets than linear on validation. Its
test overhead exceeds the validation cap, so it is not an unconditional
deployment winner. The float NN is a promising *test observation*, not a
validation-selected replacement: reduction in pre-update violations
9.28% vs reactive with 5.48% overhead and 74.79% fewer packets vs full.
INT8 is slightly worse than the linear baseline on both packets and
violations in the held-out test. No claim of TinyML superiority across
all objectives, and no relabelling or test tuning to hide this outcome.

| Source (test) | Reactive packets / violations | Linear | LR | NN float | NN INT8 |
|---|---:|---:|---:|---:|---:|
| AquaSmart | 38877 / 2258 | 39059 / 2083 | 47810 / 1686 | 41051 / 1816 | 39744 / 2099 |
| Oman | 2681 / 2655 | 2795 / 2638 | 2795 / 2635 | 2786 / 2641 | 2785 / 2643 |

Improvement mostly from AquaSmart pH in test, not DO. Oman still
single-site DO evidence. KU complete test-external 18,424 observations,
1,448 resets, reactive 2,026 packets and zero pre-update violations;
LR 2,027 packets, NN and INT8 2,026, zero violations. No room to
demonstrate an error-reduction gain on this external trace; no pH
positive contexts under V4 labels. pH test prevalence is 1.36% vs
0.10% validation. Context AP is reported, but is secondary to sequential
replay and not independent-event performance.

The small NN has 65 trainable parameters per sensor, 56 INT8 weight
bytes + 36 int32 bias bytes = 92 raw weight/bias bytes per sensor,
276 bytes for three networks, **excluding** scaler, quantization
metadata, activation buffers, firmware, runtime and protocol overhead.
This is not RAM/Flash occupancy or power consumption on ESP32.
No actual energy, latency, device RAM, network loss, jitter or secure
transport measurement.

## Reproduction (Windows CMD)

Extract full schema 1.0 dataset and V4 labels archive separately.
The labels ZIP contains its CSVs in dataset/. From repository root:

```cmd
python -m pip install "numpy==2.3.5" "pandas==2.2.3" "scikit-learn==1.8.0" joblib scipy
python P-UrgSync/sync_v4/train_replay.py --master "path/unified_real_water_quality.csv" --labels "path/to/extracted/labels/dataset" --output-dir P-UrgSync/sync_v4/results/experiment_v4
python -m unittest discover -s P-UrgSync/sync_v4 -p "test_*.py" -v
python P-UrgSync/sync_v4/verify_report.py --directory P-UrgSync/sync_v4/results/experiment_v4
```

Output directory must not exist. A trusted, local models.joblib is
included for reproduction; do not deserialize unknown pickle files.
Exported INT8 reference is not a TFLite model. Six unit tests and 39
method/partition arithmetic verification checks pass, including selected
thresholds, cap adherence on validation, source/series totals, guard
postupdate metrics, no future dependency in model features, and
whitelisted input columns. Full results/archive remain outside Git.
