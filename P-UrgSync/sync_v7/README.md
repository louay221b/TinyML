# P-UrgSync V7 — adaptive selective TinyML

Completed 18 December 2026. Exploratory continuation on previously viewed
V4/V5/V6 chronological test and external KU traces. No retraining, synthetic
measurement augmentation, new independent data, or hardware measurements.
Protocol frozen before V7 enumeration, operating points frozen on validation
before replay on old test. Do not select a final paper model using those
known test results.

## Mechanism
Use the same V5 shadow reactive transmission gate and mandatory reset, guard,
heartbeat. If optional budget permits and history is available, use the
same proximity ratio as V6. First send when maximum normalized hold error
across configured sensors reaches the proximity threshold, without a model
call. When no proximity send is requested, and DO is available, count one
causal inference opportunity C. Cheap risk = max(abs(current DO - held DO),
abs(current DO - DO five minutes ago)) / 0.75 mg/L. Call the frozen V4 6-8-1
INT8 reference classifier only if risk reaches the selected threshold and
I+1 <= floor(q*C/100). NN result must reach its own threshold to send.
The gate is checked before an inference. No NN on other channels.
Counters persist across gaps inside a series/partition. At q=25 the
inference fraction is at most 25% on every prefix by construction:
C is nondecreasing, and each invocation is admitted only within the cap.
C is policy-specific (depends on packets, credit and proximity), not a
universal count of all measurements. The bound does not imply lower
absolute energy or compute time. Transmission-credit rule unchanged;
mandatory packets can temporarily exceed total cap.

## Calibration and replay
Enumerate 11,132 validation configurations (six policy families, four
transmission gate settings; independent grids for proximity, risk, NN
threshold, fixed inference quotas). Select under pooled realized
validation traffic caps 0.5%, 1%, 2%, 5%, and separately matched bands
within 0.25 percentage points of cap. Per-series final chosen gate cap
required. Minimize joint pre-update exceedance minutes, then packets,
then invocations, then smaller gate, then deterministic enumeration.
The primary exploratory configuration is designated in protocol: 25%
quota, 1% target, under-cap. Primary validation selects proximity .95,
risk .8, score threshold .8 and 10% optional transmission gate.

C accelerates offline enumeration using precomputed candidate score/risk
tables. Python detailed replay counts only inferences on the actual
admitted branch; primary direct replay actually calls q_predict only at
that branch, checks float32 score identity against precomputed array and
full trace result identity. Neither native C nor Python is ESP32 firmware.
The INT8 reference still includes floating scaling and sigmoid.

## Primary same-parameter ablation
| Method | Validation packets / joint exceedances / calls | Old test packets / joint exceedances / calls |
|---|---:|---:|
| Proximity, NN disabled | 10902 / 1199 / 0 | 41865 / 4730 / 0 |
| Always-DO after proximity, risk=0, quota=100 | 10897 / 1167 / 1342 | 41907 / 4705 / 2564 |
| Risk only, quota=100 | 10890 / 1160 / 787 | 41910 / 4708 / 1696 |
| Primary selective 25% | 10901 / 1171 / 483 | 41931 / 4726 / 1025 |

Old test 1,025/4,104 actual opportunities (24.98%, validation 483/1932);
60.02% fewer calls than same-threshold always-DO branch. Actual test
differences: +24 packets, +21 exceedance minutes relative to always-DO,
and +66 packets, -4 minutes relative to same-threshold no-NN. All primary
ablation traffic differences relative to primary within 103-packet
tolerance. Opportunity denominators differ across trajectories.
No significance/noninferiority claim.

## Separately calibrated methods: under-cap
| Family | 0.5% validation packets / violations / calls | Old test packets / violations / calls | 1% validation packets / violations / calls | Old test packets / violations / calls |
|---|---:|---:|---:|---:|
| Reactive | 10807/1201/0 | 41558/4913/0 | 10807/1201/0 | 41558/4913/0 |
| Proximity only | 10829/1190/0 | 41776/4767/0 | 10903/1171/0 | 41993/4607/0 |
| Always DO | 10847/1185/926 | 41668/4891/1697 | 10885/1166/1797 | 41755/4844/3851 |
| Risk only | 10838/1176/992 | 41629/4856/2003 | 10875/1155/1129 | 41742/4832/2643 |
| Selective 10% | 10854/1179/51 | 41888/4682/112 | 10888/1162/152 | 41917/4711/351 |
| Selective 25% | 10848/1173/101 | 41874/4667/208 | 10901/1171/483 | 41931/4726/1025 |
| Selective 50% | 10840/1177/609 | 41668/4893/1171 | 10875/1156/1113 | 41716/4822/2461 |

The secondary 0.5% selective-25 operating point on the old test improves
over proximity-only by 100 exceedance minutes with 98 more packets,
within 103-packet tolerance. But the realized test overhead is 0.76%,
not 0.5%. Separately calibrated proximity-only at 1% outperforms primary
selective (119 fewer exceedances at 62 extra packets, within tolerance).
Do not claim general superiority of TinyML, do not retrospectively pick
0.5% as primary. Some families cannot realize a matched band; explicit
nulls. Quota sweep separately recalibrates thresholds so not a pure quota
ablation; refer to same-parameter ablation. Pooled traffic matching does
not establish per-site equivalence (AquaSmart dominates packet counts).

At primary test point only Oman uses NN: 2,914 packets, 2,625 exceedance
minutes, 1,025 model calls. Same-threshold always-DO on Oman 2,890/2,604,
2,564 calls. AquaSmart 39,017/2,101 for both. KU reactive zero
exceedances, no DO, no inference. One high-frequency DO site remains
insufficient for independent validation.

## Verification and reproducibility
4 unit tests, 480 randomized native/Python parity checks, 141 replay
accounting checks, 1,508 actual direct INT8 score identity checks across
primary validation+old test, zero violations of optional/inference prefix
credit, no final per-series cap failure. Synthetic tests check code only.
Same fixed chronological complete trace and no interpolation as V4/V5;
pre-update hold error, not biological risk or packet-loss experiment.

From repository root (Linux or WSL with GCC, Python dependencies from V4;
native Windows compiler not tested), using trusted verified inputs:
```bash
python P-UrgSync/sync_v7/selective_tinyml.py --master path/unified_real_water_quality.csv --labels path/v4_labels --v4-models path/experiment_v4/models.joblib --v6-directory path/experiment_v6 --output-dir P-UrgSync/sync_v7/results/experiment_v7
python -m unittest discover -s P-UrgSync/sync_v7 -p 'test_*.py' -v
python P-UrgSync/sync_v7/verify_report.py --directory P-UrgSync/sync_v7/results/experiment_v7 --summary P-UrgSync/sync_v7/results/experiment_v7/comparison_report.json
```
Git compact summary; full candidate CSV, frozen configurations and results
in V7 ZIP. No board energy, latency, RAM/flash claims. Confirmatory data
plan in independent_validation.md.
