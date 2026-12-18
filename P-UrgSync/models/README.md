# P-UrgSync — predictor comparison v1 (18 December 2026)

The frozen input is the chronological v2 dataset (43,256 eligible windows).
Its SHA-256 is verified against the committed
`../data/full_chronological_split_summary_v2.json`. No labels or partitions
are changed. There is no model fit on validation/test, random row split,
or test-based selection.

## Reproduce locally

From smart-aquaculture:

```bash
python -m pip install -r P-UrgSync/models/requirements.txt
python P-UrgSync/models/train_compare.py --dataset P-UrgSync/data/results/chronological_v2/predictive_dataset_chronological_v2.csv --manifest P-UrgSync/data/full_chronological_split_summary_v2.json --output-dir P-UrgSync/models/results/experiment_v1
python -m unittest discover -s P-UrgSync/models -p "test_*.py" -v
```

Use the exact frozen v2 CSV (SHA-256 reported in the manifest), or generate
it with the stage 3 command in the data README. The training environment
used Python 3.12, pandas 2.2.3, NumPy 2.3.5 and scikit-learn 1.8.0; see
`comparison_summary_v1.json` for exact versions and selected configurations.
The script also saves the train-only scaler, trained models (local joblib;
never load untrusted pickle/joblib), quantized parameters, selection
manifest, all candidate metrics, and test predictions. Results are ignored
by Git; aggregate comparison is committed.

## Protocol and choices

- Inputs are exactly eight causal features. All scaling is fit on train;
  standardized LR/NN input is clipped at ±6 (design choice). Tree models
  use original feature units. Optional balanced class weights are train-only.
- Fixed linear threshold extrapolation (no learned weights) and the same
  baseline with a validation-selected threshold. LR/DT/RF/MLP grids contain
  46 fits (single seed 42). A model threshold is the largest score with
  at least 90% validation **event recall**. Among model hyperparameters,
  select the lowest validation false-positive-window rate, then recall,
  average precision, then a size proxy. The 90% target is a provisional
  research operating point, not a certified safety requirement.
- An event is a distinct first-event ID represented by one or more positive
  eligible windows. Recovery means at least one correct positive window.
  Median earliest correct lead is computed among detected events only.
  False-positive rate is per negative window, not per alert episode or
  network transmission. The positive class prevalence differs across
  temporal splits. F1 and recall below are window-level except event recall.
- The selected float NN is 8→16→1 (144 weights, 17 biases), with symmetric
  int8 weights/activations, int32 biases and MAC and floating normalization,
  requantization and sigmoid in the Python reference. Its activation scales
  are calibrated on training only (99.9th percentile). Its threshold is
  separately calibrated on validation. **This is not TFLite Micro or an
  integer-only/hardware measurement.**
- Cascade: use the fixed DT decision unless its score is inside a validation-
  selected asymmetric interval around the DT threshold; only in this
  interval use the fixed quantized NN decision. Evaluate 50 route options,
  including pure DT. Among options with validation event recall ≥90% and
  routing fraction ≤30%, choose minimal validation FPR, then fraction
  routed, then event recall. These are predeclared experimental proxy
  constraints, not energy measurements. DT/NN scores are not calibrated
  probabilities, and the combined signed margin is not a probability.
- Persist selected configurations and thresholds before test prediction.
  Test metrics are final for this protocol; no post-test retuning.

## Actual held-out results

| Predictor | Events detected / 149 | Event recall | Window FPR | Window F1 | AP |
|---|---:|---:|---:|---:|---:|
| Linear rule fixed | 90 | 60.40% | 11.29% | .338 | .240 |
| Linear rule tuned | 138 | 92.62% | 23.95% | .371 | .240 |
| LR | 115 | 77.18% | 2.32% | .573 | .560 |
| DT | 117 | 78.52% | 2.52% | .589 | .447 |
| RF | 117 | 78.52% | 1.73% | .601 | .596 |
| NN | 109 | 73.15% | 2.27% | .517 | .534 |
| NN INT8 reference | 114 | 76.51% | 2.44% | .549 | .528 |
| Cascade | 118 | 79.19% | 2.37% | .607 | .439 |

The cascade's selected route interval relative to the DT threshold is
[-0.30,+0.025]; validation routing 7.50%, test routing 3.76% (325/8648).
It detects one more test event than DT or RF, and reduces false-positive
windows from 201 (DT) to 189, but RF has 138. This is a candidate tradeoff,
not a statistically demonstrated improvement or a measured energy saving.
The selected DT has 65 nodes; RF has 878 nodes (32 trees). These are structural
size proxies, not RAM/flash measurements.

**Limitations:** none of the learned models or the cascade detect any of the
10 represented pH test events. In fact, validation has no represented pH
event and train has only eight positive pH windows. Learned models do not
retain the 90% validation event recall on test; the highest-recall tuned rule
has many false-positive windows. Do not claim general biological-risk
prediction or a safety guarantee. Data is dominated by pond 7, overlapping
windows are correlated, and the current test is temporal rather than
independent across pond sources. The original labels concern operating-range
excursions, not mortality. Report per-pond and per-sensor results; acquire an
independent, calibrated trace with sufficient pH/DO excursions for further
development/confirmation, and do not retune to this test. Five model tests
pass; full ESP32 deployment, measured memory/latency/energy, and full
synchronization replay with reactive safeguards remain future stages.
