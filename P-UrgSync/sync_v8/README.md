# P-UrgSync V8 — native-time selective TinyML

20 December 2026. Offline replay on frozen Oman–GAIN measurement corpus
(v3.0), DO labels V8. No hardware measurement or new source/label creation.
Protocol committed before fitting or replay (commit
12ff25dff42da46743d7a13b4dc8c44986933d32). Oman train only for training,
scalers, and quantization. Oman validation only for selection; locked
historical Oman test (exploratory) and new external GAIN native-cadence
trace evaluated after selection. Do not choose a "best V8" from test.
GAIN is not eligible under V7's original exact-minute protocol.

## Mechanism

Mandatory full-vector reset, any-channel error guard, 900-s heartbeat.
For optional decisions, require a causal 300-s observed history;
shadow reactive prefix credit bounds optional transmissions. First
check maximum normalized current hold error across three channels
(proximity); if not close enough, count one DO inference opportunity.
Cheap DO risk is max(current hold error magnitude, absolute difference
from first actual observed sample in history)/0.75. Actual path calls a
DO-only 6-8-1 INT8 classifier only if risk passes and cumulative calls
I <= floor(q*C/100) remains possible. Send if model score meets threshold.
Time is real elapsed seconds for history, slope and heartbeat, including
irregular GAIN. Guard, reset and mandatory heartbeat take precedence.
No interpolation, no past history across a gap or split. No label lookahead.
The six model inputs are the original causal model fields with actual
age and slope; Oman constant rate does not train a cadence coefficient.
Counters persist across gaps within a series/partition.

Optional credit <= floor(gate% * shadow reactive packets); before an
optional decision, actual total+1 must be within shadow+credit. Mandatory
transmissions override that total cap. Guarantee is only the optional
credit and inference prefix bounds, not a hard total or energy cap.
Opportunities are policy-specific, counted after history, credit and
proximity gates, and depend on the state trajectory.

## Training and frozen selection

10,858 contextual training states (2,674 positive; correlated, not
independent examples). Fixed balanced 6-8-1 MLP. Convergence warning:
max_iter=100 reached, no post-test retraining. INT8 reference has
56 weight bytes + 36 bias bytes = 92 raw bytes. 65 trainable parameters.
Scaling, float requantization/sigmoid, runtime buffers and firmware
excluded from this estimate; not an all-integer runtime or ESP32 memory.

11,412 candidate configurations compared on Oman validation only.
Primary selective-25 1% under-cap setting (chosen in protocol):
proximity=.9, risk=1, score=.4, gate=2%, quota=25%. Validation R=1165,
1173 packets (0.69% overhead), 1131 versus 1146 observed pre-update
joint exceedances, 32/128 actual inferences. Compare additional
validation-calibrated methods and 5% operating points in complete report.
Retain frozen_selection.json exactly. No tuning on old test or GAIN.

## Results — primary under-cap family comparisons

Counts are (packets / observed pre-update any-channel exceedances / NN calls).
Each row uses its own validation-calibrated 1%-target under-cap choice.

| Method | Oman validation | Oman historical test | GAIN external |
|---|---:|---:|---:|
| Reactive | 1165/1146/0 | 2681/2655/0 | 11848/107/0 |
| Guarded periodic | 1174/1144/0 | 2701/2648/0 | 11951/106/0 |
| Proximity only | 1165/1146/0 | 2681/2655/0 | 11848/107/0 |
| Linear DO | 1169/1138/0 | 2702/2651/0 | 11857/96/0 |
| Always DO | 1176/1141/2514 | 2701/2644/4926 | 11848/107/62499 |
| Risk only | 1175/1133/31 | 2732/2655/68 | 11866/92/28 |
| Selective 10% | 1172/1130/90 | 2730/2654/206 | 11851/109/29 |
| **Selective 25%** | **1173/1131/32** | **2723/2645/57** | **11866/92/28** |
| Selective 50% | 1172/1130/32 | 2732/2655/69 | 11866/92/28 |

Primary vs reactive: Oman historical test -10 exceedances (-0.38%)
with +42 packets (+1.57%, above 1% validation target). GAIN -15
(-14.02%) with +18 packets (+0.15%). All guarded methods have zero
post-decision violations under immediate successful lossless update.
Primary reduces traffic vs full by 64.48% Oman test / 85.39% GAIN
(reactive already realizes much of this reduction).
GAIN events are sparse, and two sites cannot establish broad
generalization. No packet loss, actual end-to-end delay, physical
energy, or continuous-time intermediate violations measured.

Primary invocation fractions 25% (57/228) Oman test, 0.045% (28/62106)
GAIN. Independently validation-calibrated always-DO call counts
4926 (Oman) and 62499 (GAIN). GAIN primary uses 99.955% fewer calls
than that separate operating point, +18 packets within 29-packet
matching tolerance. Oman independently calibrated comparison differs
by 22 packets, above 6-packet tolerance. Invocation reduction is
not directly an energy or compute-time reduction. The risk gate
alone can account for the rare GAIN inferences.

## Same-parameter ablation

| Method | Oman historical test | GAIN external |
|---|---:|---:|
| Proximity, NN disabled | 2727/2651/0 | 11864/91/0 |
| Selected risk, quota 100% | 2732/2655/68 | 11866/92/28 |
| Always NN, risk=0, quota 100% | 2734/2658/73 | 11963/98/47940 |
| Primary selective | 2723/2645/57 | 11866/92/28 |

Oman no-NN match: 4 fewer packets, 6 fewer observed exceedances for
primary at matched traffic (tolerance 6 packets). GAIN no-NN match:
primary uses 2 extra packets, one more exceedance, 28 extra calls.
No independent benefit of TinyML over the simple same-threshold
proximity reference established on GAIN; risk-only produces identical
external results. Always inferences comparison at same parameters is
not matched (97 extra GAIN packets, tolerance 29; 11 extra Oman,
tolerance 6). Do not claim superiority or noninferiority from these
differences or post-select the most flattering policy.

Primary prefix optional and inference violations zero. Total mandatory
overrun still occurs on validation (405 rows, max 1 packet) and
historical test (413, max 2) but not GAIN. Final cap by chosen 2% gate
satisfied in each split. Target 1% is only validation selection, not a
guarantee for test. Reports include realized rate and observed
covered-time packets/hour (21.32 Oman test, 4.44 GAIN; resets included,
exclude time across gaps). All pure periodic references and full-rate
are separate unguarded comparisons, no claim of equivalence at different
traffic or lossless post error.

At the selected .4 score threshold, off-policy DO-context INT8 AP
0.406/0.438/0.095 on validation/test/external; prevalence
0.246/0.238/0.000898; GAIN precision 0.0345, recall 0.656.
These correlated hypothetical contexts are not biological incidents,
and metrics do not measure real deployed classification coverage.

## Verification

9 unit tests, including 180 randomized native/Python parity runs.
All selected methods checked C versus direct Python action sequence;
direct inference actually evaluated only in admitted branch and compared
to the search lookup score. Independent verifier reconstructs 32 frozen
validation choices and 92,619 measured replay rows (3,719+7,666+81,234),
including the actual opportunity, inference and optional transmission
prefix accounting. It exports private board seed CSVs with measured
values, time, reset, expected actions, calls and scores. They are desktop
reference vectors, not measured board results. Action enum: 0 hold,
1 reset, 2 guard, 3 heartbeat, 4 proximity, 5 linear, 6 NN,
7 periodic. Score -1 denotes no inference. elapsed_s=0 at segment reset.

## Reproduce (Linux/WSL, GCC)

Extract Oman–GAIN measurement archive and V8 label archive. From repo root:

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0 scipy==1.17.0
python P-UrgSync/sync_v8/run_v8.py --measurements path/oman_gain_measurements.csv --labels path/extracted_labels/dataset --output-dir v8_results
python -m unittest discover -s P-UrgSync/sync_v8 -p 'test_*.py' -v
python P-UrgSync/sync_v8/verify_v8.py --measurements path/oman_gain_measurements.csv --directory v8_results
```

Requires GCC; native Windows compilation not tested. Model uses JSON
rather than pickle. Frozen hashes checked; output directory cannot
already exist. Private archive includes full 11,412 candidate report,
frozen selection, trained model JSON, detailed replay report, summary,
private primary traces/reference seeds and reproduction code. Public
Git contains code, model and aggregate reports only (no row data).
