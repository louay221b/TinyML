# V3.1 exploratory stress and quality study

This protocol is a follow-up to the already observed Oman V3 replay.
It is **exploratory**, on the same temporal train/validation/test partition
and reviewed site. The original experiment and its files are unchanged.
No conclusion here is an independent test or biological risk validation.

## Prespecified follow-up

1. Add a real-data quality sidecar, aligned exactly to the original minute
   observations, without changing the medians, eligible minutes or splits.
   Three added inputs for each sensor: number of distinct raw timestamps
   in the minute, raw within-minute median absolute deviation (MAD), and
   raw within-minute max–min range. Compute after duplicate/conflict
   processing, before selecting the same joint-valid minutes. These describe
   dispersion/coverage, not calibrated uncertainty or a proven noise label.
   They are available at the right edge of the minute, not earlier.
   Compare the original 6-input sensor MLP INT8 reference with 9-input
   quality-aware MLP INT8, both 8 hidden units, same fit parameters and
   train-only scaling. No extra raw measurements or forecast targets created.
2. Common validation traffic ceilings: 0%, 5%, 10%, 20% overhead relative
   to reactive guard; all candidate policies in a comparison face the same
   ceiling. Choose minimum validation pre-update violation count, then
   packets, then highest threshold. A no-discretionary-update fallback is
   always available. Test achieved traffic need not be exactly identical;
   report realized traffic and error rates without test threshold tuning.
   Add a stronger non-ML soft-deadband baseline: send if any sensor's
   absolute current error reaches a fraction of its hard tolerance (ratios
   0.50,0.60,0.70,0.80,0.85,0.90,0.95,1.00; 1.01 means hard guard only).
   Include linear extrapolation, guarded periodic, LR, DT, NN, NN-INT8 and
   quality-INT8. Predictive NN/LR/DT thresholds 0.05..0.95 by 0.05 + 1.01;
   linear threshold 1..5 future avoided violations + fallback. Select at
   all ceilings on validation only.
3. Ablate the predictor channels (remove each of temperature, pH, DO; DO
   only), keeping all three transmitted fields and hard guards. Each
   variant selects its own threshold using the same 10% validation ceiling.
   This tests predictive information/decision channels, not removal of
   sensing or physiological importance.
4. Sensitivity: half, original and twice the application error budgets
   (base 0.5°C, 0.2 pH units, 0.75 mg/L). Rebuild counterfactual labels and
   refit NN-INT8 at each alternative budget; compare guard, linear,
   soft deadband and NN-INT8 at common 10% validation overhead. If a target
   is single-class, use a constant score (do not synthesize positives).
   The tolerance changes both labels and the meaning of violation counts;
   do not compare different tolerances as if the metric were identical.
5. Separately stress the frozen base-budget policies selected at +10%
   (guard, soft deadband, linear, NN-INT8 and quality-INT8). Perturb test
   **observed** minute medians only: independent Gaussian noise standard
   deviation 0.1 or 0.25 times each budget; and step bias +/-0.25 budget
   per sensor for a fixed 60-minute block in each 240-minute segment-local
   cycle (alternating signs), each with seeds 11, 22, 33. For step bias,
   independently choose starting sign per sensor from each seed. Do not
   clip or retrain. The reference is the original unperturbed measured
   median (not physical truth). Actual received values are noisy. Evaluate
   error before/after receipt against the clean reference, and distinguish
   this from alarms against noisy observations. Quality covariates remain
   fixed, since perturbations are injected after minute aggregation:
   this is not a raw sensor noise model. Exclude resets in error rates as
   in V3. Never concatenate stressed data with real training/test data.

All selections written to disk before any new test replay. No choice of
traffic ceiling, noise magnitude, tolerance, or winner based on new test
outcomes. These choices are provisional research scenarios, not operational
specifications. Models are retrained from supplied archive; no untrusted
model deserialization. All packets contain the same three measurements,
are instantaneous/lossless, and missing segments are reset. No bandwidth,
energy, hardware inference or biological safety guarantee.

## Actual results (18 December 2026)

Quality export verified exact equality of all medians and timestamps against
V3. 15,141 valid three-sensor minutes and 119,094 labelled counterfactual
contexts are unchanged (29,868 / 29,676 / 59,550 split). Median 9 distinct
raw timestamps per minute in every split. Median test within-minute
max–min spreads: 0.068°C, 0.045 pH, 0.963 mg/L DO. Dispersion is not
synonymous with measurement error; the DO range exceeds the 0.75 mg/L
experimental tolerance, which motivates the quality covariates.

### Common validation traffic ceilings, realized test outcomes

Each cell is test packets / test pre-update any-sensor violation observations
(7,666 observed minutes, 7,663 non-reset decisions). The methods share the
same ceiling on validation, not necessarily identical traffic on test.
No test-based threshold selection.

| Method | +0% | +5% | +10% | +20% |
|---|---:|---:|---:|---:|
| Reactive guard | 2681 / 2655 | 2681 / 2655 | 2681 / 2655 | 2681 / 2655 |
| Soft deadband | 2681 / 2655 | 2681 / 2655 | 2681 / 2655 | 3008 / 2595 |
| Linear | 2681 / 2655 | 2681 / 2655 | 2795 / 2638 | 3025 / 2649 |
| LR | 2681 / 2655 | 2713 / 2659 | 2713 / 2659 | 2713 / 2659 |
| DT | 2681 / 2655 | 2695 / 2654 | 2695 / 2654 | 2695 / 2654 |
| Float NN | 2681 / 2655 | 2729 / 2628 | 2859 / 2578 | 2976 / 2527 |
| INT8 NN | 2681 / 2655 | 2771 / 2622 | 2839 / 2582 | 2963 / 2534 |
| Quality INT8 NN | 2681 / 2655 | 2791 / 2612 | 2836 / 2582 | 3121 / 2498 |

No tested predictor beats the hard guard at +0%: selection falls back to
guard. At the +10% ceiling, quality INT8 has the **same 2,582 violations**
and only three fewer test packets than original INT8. At +5% and +20%
it has fewer violations but more messages. At +20% its test overhead relative to the test guard is 16.41%,
within +20% relative, while it exceeds the absolute validation
packet-rate ceiling (40.71% vs 37.59%). The quality
model is not demonstrated superior. pH and DO quality MLP fits reached
100 iterations with convergence warnings; no post-test retraining.
Original INT8 arrays total 276 bytes; quality variant 348 bytes (240
int8 weights + 27 int32 biases), excluding scales, runtime, buffers/code.

### Predictor-channel ablation, +10% validation ceiling

| Prediction channel(s) | Test packets | Pre-update violations |
|---|---:|---:|
| All three | 2839 | 2582 |
| Without temperature | 2839 | 2582 |
| Without pH | 2839 | 2582 |
| Without DO | 2690 | 2654 |
| DO only | 2839 | 2582 |

DO predictor alone reproduces the all-channel aggregate result on this
test. All three reactive guards and payload fields remain present. This
does not establish that temperature/pH are unimportant for aquaculture.
The original task has 6 positive temperature and 343 positive pH training
contexts vs 8,839 for DO. More calibrated diverse episodes are needed.

### Application-tolerance sensitivity (+10% validation ceiling)

| Tolerance multiplier | Guard packets / violations | INT8 packets / violations |
|---|---:|---:|
| 0.5 | 4768 / 4765 | 4774 / 4765 |
| 1.0 | 2681 / 2655 | 2839 / 2582 |
| 2.0 | 1033 / 783 | 1107 / 605 |

At 2×: 22.73% fewer pre-update violation observations for INT8 vs guard,
7.16% more packets. Both metrics refer to the same relaxed budget within
that scenario, not the original tolerances. Temperature target has zero
positive training contexts under 2×; constant zero fallback, no fabricated
positive rows. At 0.5× the predictive benefit is absent. The doubled budget
must NOT be selected merely because it produces a more favorable outcome;
the application tolerance requires independent engineering justification.

### Separate measurement-perturbation stress tests

Mean across seeds 11,22,33; all models/thresholds frozen on clean validation.
Rates below are post-update violations measured against the original
unperturbed observed minute median, **not** a reference-grade physical sensor.

| Stress | Guard | Original INT8 | Quality INT8 |
|---|---:|---:|---:|
| Gaussian 0.1× budget SD | 1.74% | 1.38% | 1.30% |
| Gaussian 0.25× budget SD | 3.86% | 2.94% | 2.78% |
| Step bias 0.25× budget | 1.47% | 1.29% | 1.20% |

The advantage is small and may cost more messages: in the 0.25 Gaussian
case mean packet rates are 38.01%, 41.71%, 41.80%, respectively. Noisy
observed post-update guard violations are zero by construction, but error
to the clean proxy may remain nonzero after transmitting a bad reading.
This is synthetic *stress testing*, not new real measurements or a
calibration model. Quality features do not measure the noise added after
aggregation. No new biological events or train augmentations were added.

## Reproduce

From smart-aquaculture root, using the exact Oman ZIP:

```bash
python -m pip install -r P-UrgSync/models/requirements.txt
python P-UrgSync/sync_v3/extended/evaluate.py --oman "path/DO-Forecasting-Tilapia-Dataset.zip" --output-dir P-UrgSync/sync_v3/extended/results/experiment_v31
python P-UrgSync/sync_v3/extended/export_quality_contexts.py --oman "path/DO-Forecasting-Tilapia-Dataset.zip" --output-dir P-UrgSync/sync_v3/extended/results/quality_dataset
python -m unittest discover -s P-UrgSync/sync_v3/extended -p "test_*.py" -v
```

Exports minute quality sidecars and full test/validation reports, plus
three quality-enriched labelled CSVs with 27 causal input features
(9 per sensor), future labels per sensor and last-send timestamps. Large
derived CSVs are ignored by Git. The committed quality dataset manifest
records SHA-256s; compact report and validation-candidate summary preserve
the study results. Six new regression tests passed. All 35 research tests
(29 previous + 6 new) pass.
