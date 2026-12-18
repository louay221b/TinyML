# Budget-Aware P-UrgSync — V5.0 / V5.1 exploratory development

Completed 18 December 2026. This is an exploratory extension of V4 on
the same **already examined** chronological test and KU external traces.
No new independent test or ESP32 measurement. All training uses only
V4 train; all thresholds/experts selected on validation. V5.1 was
proposed after observing V5.0, so results must not be used as
confirmatory evidence or claimed as a final locked model. New independent
measurements/site(s) needed for confirmation, especially for DO.

## Causal budget gate

Maintain a shadow reactive synchronizer with last transmitted vector,
guard and 15-minute heartbeat, and a cumulative count R(t) of its packets.
Maintain actual cumulative P(t) and optional predictive count O(t).
At each sample update shadow first, using only current/past observations.
For fraction rho=0.10 define B(t)=floor(rho R(t)). An optional send is
admitted only if O(t)+1<=B(t) and P(t)+1<=R(t)+B(t).
Reset, guard or heartbeat sends are mandatory and bypass the gate.
Counters persist across gaps in the same series/partition; both shadow
and actual state reset on a gap. Each packet updates the complete
configured available vector in the ideal lossless simulation.

**Guarantee:** O(t)<=B(t) at all prefixes, by construction, because
R(t) is nondecreasing and optional sends require admission. This is an
optional-traffic bound, not an unconditional total-traffic guarantee.
Mandatory packets can cause P(t)>R(t)+B(t); report final cap adherence
and number/max of prefix overruns. We explicitly test this counterexample.
No assumption that refreshing earlier cannot increase subsequent guard
transmissions. Zero budget exactly reduces to reactive guard.

## Signed utility residual predictor (V5.0)

For each sensor, derive b(t,a) as true hold-minus-refresh violation count
over the next five minutes divided by 5, in [-1,1]. Linear forecast
from five-minute causal slope gives l(t,a) on the same scale.
Learn r=b-l using a 7-8-1 regression NN: six V4 causal inputs plus l.
The signed hybrid score is clip(l+rhat,-1,1), not a calibrated
probability. Using signed benefit captures both beneficial and harmful
refreshes, unlike positive-only classification. Learn residual on all
nonzero train residual examples and sampled zero residuals, weight both
groups equally to address imbalance. This weighted objective does not
guarantee an unbiased expected utility; pH/temperature drift is a
limitation shown by the results. No synthetic measurement augmentation.
Temperature and DO did not converge by 100 iterations (warning saved).

Train-only PTQ (int8 weights and activations, int32 bias/MAC, floating
requantization/output) and 10-epoch fake quantization STE Adam fine-tuning
with fixed training scales (QAT). Integer reference used for scoring;
not a hardware/TFLite implementation. 73 parameters per residual NN:
64 weight bytes + 36 bias bytes = 100 bytes per channel, excluding
normalization, scales, firmware, memory buffers, and runtime.

Compare all V4 learned models and linear with the **same** budget gate
and two deterministic validation coordinate sweeps for independent
sensor thresholds (see protocol.json). Optimize pooled validation
pre-update violations then packets, requiring each series final cap.
Thresholds are frozen before replaying explored test traces. Models and
threshold ranges fixed in protocol.json before V5.0 execution.

## V5.0 results (10% optional gate)

| Policy | Validation packets / pre violations | Old test packets | Old test pre violations | Test overhead vs reactive | Test reduction in pre violations |
|---|---:|---:|---:|---:|---:|
| Reactive | 10807 / 1201 | 41558 | 4913 | 0% | 0% |
| Linear | 10929 / 1175 | 42714 | 4616 | 2.78% | 6.05% |
| LR | 11250 / 1173 | 43938 | 4675 | 5.73% | 4.84% |
| DT | 11237 / 1179 | 43480 | 4697 | 4.62% | 4.40% |
| RF | 11253 / 1170 | 43549 | 4675 | 4.79% | 4.84% |
| NN float | 10927 / 1165 | 41895 | 4832 | 0.81% | 1.65% |
| NN INT8 | 10922 / 1161 | 41879 | 4832 | 0.77% | 1.65% |
| Residual hybrid float | 10930 / 1169 | 41849 | 4833 | 0.70% | 1.63% |
| Residual hybrid PTQ | 11146 / 1181 | 42522 | 4866 | 2.32% | 0.96% |
| Residual hybrid QAT | 10945 / 1182 | 41866 | 4860 | 0.74% | 1.08% |
| Residual QAT (same thresholds, gate off) | 11976 / 1101 | 43601 | 4655 | 4.92% | 5.25% |

NN INT8 is the validation winner (unlike V4 LR under its different
selection policy). V5.0 gate and per-channel calibration reduce LR
old-test overhead from 21.77% to 5.73%; not a pure gate-only ablation
because thresholds changed. No claim of overall neural superiority:
linear achieves the fewest test violations among gated families,
with more packets than INT8, i.e. a tradeoff. With identical QAT
thresholds, gate off exceeds the per-series final budget in validation
and test despite low pooled test overhead; gate on respects it. In
test the optional QAT gate suppresses 1,999 requests vs no suppression
without gate. All gated cases have zero optional-credit violations,
though transient mandatory cap overruns occur. All guard post-update
violations zero by ideal delivery construction; no reliability claim.

### Residual utility prediction / quantization

Old test normalized signed utility mean absolute error (lower better):

| Sensor | Linear | Float hybrid | PTQ hybrid | QAT hybrid |
|---|---:|---:|---:|---:|
| Temperature | .000438 | .036078 | .038524 | .037103 |
| pH | .012170 | .423432 | .423970 | .409460 |
| DO | .301311 | .162982 | .163107 | .162976 |

For DO, QAT hybrid improves signed MAE by about 45.91% over linear,
and AP for positive benefit rises from .2481 to .3600. This does NOT
translate into superior end-to-end replay against all comparators.
QAT improves signed MAE vs PTQ in all three old-test channels, but
mean absolute distance from original float predictions actually grows
(after QAT changes the learned function). Do not claim float equivalence
or universally closed quantization gap. pH/temperature residuals
generalize poorly, especially pH shifted test distribution.

## V5.1 — mixed expert assignment

Given V5.0 results, add an explicitly exploratory selection of a small
expert per sensor from linear, existing NN INT8 and residual QAT.
Start with best eligible V5.0 validation expert family, then two
validation-only coordinate sweeps over expert and threshold for each
channel. Same gate, no test-dependent adjustment, selected settings:

| Sensor | Expert | Threshold |
|---|---|---:|
| Temperature | Linear | 0.6 |
| pH | Linear (predictive path disabled) | 1.01 |
| DO | NN INT8 | 0.8 |

All guards remain active including pH; threshold >1 disables optional
pH prediction only. V5.1 validation 10,893 packets and 1,161 violations
(matches V5.0 INT8 in violations with 29 fewer packets). Old test:
41,772 packets / 4,834 violations, +0.515% packets / -1.608% violations
relative to reactive; 75.98% fewer packets than full synchronization.
Oman: 2,876 packets / 2,584 violations vs 2,681 / 2,655 reactive
(71 fewer violations, +7.27% packets); AquaSmart: 38,896 / 2,250.
Oman still single DO site; KU zero violations under reactive (no room
to show reduction). The mixed choice does NOT dominate budgeted linear
(test 42,714 packets / 4,616 violations); a lower traffic operating
point with more violations. Do not choose experts using seen test data.

Hold V5.1 experts/thresholds fixed and vary budget:

| Optional credit (% reactive) | Validation packets / violations | Old test packets / violations |
|---:|---:|---:|
| 0 | 10807 / 1201 | 41558 / 4913 |
| 5 | 10855 / 1180 | 41687 / 4883 |
| 10 | 10893 / 1161 | 41772 / 4834 |
| 20 | 10929 / 1143 | 41824 / 4801 |
| No gate | 10932 / 1144 | 41827 / 4797 |

Gate off violates per-series final cap even when pooled number looks
small (Oman); 10% gate had 4 transient mandatory prefix-overrun minutes,
max excess 2 packets in old test, zero optional-credit breach minutes.
No actual packet delivery, CPU, RAM, flash, power, secure transport,
or biological safety experiments conducted. Budget is in packets,
not bits or joules. Evaluation repeats V4 known traces: configurations,
complete-case exclusions, and fixed budgets unchanged.

## Reproduce from repo root (Windows CMD)

Use trusted V4 output (models.joblib and verification.json together),
frozen full schema 1.0 master and V4 label CSVs. No untrusted pickle.

```cmd
python P-UrgSync/sync_v5/budget_hybrid.py --master "path/unified_real_water_quality.csv" --labels "path/labels/dataset" --v4-models "path/experiment_v4/models.joblib" --output-dir P-UrgSync/sync_v5/results/experiment_v5
python P-UrgSync/sync_v5/mixed_experts.py --master "path/unified_real_water_quality.csv" --labels "path/labels/dataset" --v4-models "path/experiment_v4/models.joblib" --v5-directory P-UrgSync/sync_v5/results/experiment_v5 --output-dir P-UrgSync/sync_v5/results/experiment_v5_1
python -m unittest discover -s P-UrgSync/sync_v5 -p "test_*.py" -v
python P-UrgSync/sync_v5/verify_reports.py --directory P-UrgSync/sync_v5/results/experiment_v5 --mixed-directory P-UrgSync/sync_v5/results/experiment_v5_1
```

Eight unit tests pass; 48 method/partition replay accounting checks
pass, including 42 gated cases, selection/replay agreement and zero
budget equality. Protocols and code in Git; full replay manifests and
models in the experiment archive. Use independent new measurement
traces for confirmation before scientific claims; no unseen test has
been acquired. Next: compare at matched traffic/error operating points,
robust validation across AquaSmart ponds, and real ESP32 deployment.
