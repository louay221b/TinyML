# P-UrgSync — real sensor dataset intake

This is the dataset **audit** stage, not the final training dataset or a model evaluation.
The existing Eya synthetic dataset and model headers remain unchanged.

## Source and reproducibility

- Udanor et al., *An internet of things labelled dataset for aquaponics fish pond water quality monitoring system*, Data in Brief 43 (2022), 108400. https://doi.org/10.1016/j.dib.2022.108400
- Original dataset: https://www.kaggle.com/datasets/ogbuokiriblessing/sensor-based-aquaponics-fish-pond-datasets
- Existing copy: https://github.com/louay221b/AquaSmart/tree/research/improve-experiments/AquaSmart-v2-FL-SMPC/dataset
- Source commit audited: `3fb7fe8b5aa178e37401617c029a246c81d99b75`.
- The existing copy contains 11 CSVs; the legacy audit reports 1,114,970 raw rows. This is not the number of usable time-series records.
- Raw CSVs are not duplicated in this repository; verify the original dataset license and attribution before redistribution.

## Preliminary results (18 December 2026)

`pilot_audit.json` records a pilot scan of **8,967** rows: the entire three small files (IoTPond10/11/12), and the first 199 observations of each of the eight larger files. The three complete downloaded files were checked against their source Git blob SHA. Partial scans must not be represented as full corpus results.

| Pond | Scope | Rows scanned | Precise timestamps | Median interval (s) |
|---|---|---:|---:|---:|
| 1 | Sample | 199 | 199 | 20 |
| 2 | Sample | 199 | 199 | 20 |
| 3 | Sample | 199 | 199 | 20 |
| 4 | Sample | 199 | 199 | 20 |
| 6 | Sample | 199 | 199 | 98 |
| 7 | Sample | 199 | 199 | 20 |
| 8 | Sample | 199 | 199 | 20 |
| 9 | Sample | 199 | 199 | 20 |
| 10 | Complete | 620 | 310 | 20 |
| 11 | Complete | 3,165 | 627 | 20 |
| 12 | Complete | 3,590 | 26 | 20 |

Critical findings:

- Many records in the small files contain only a date, not a precise clock reading; no artificial time is assigned.
- The nominal 5-second period described in the publication must not be assumed in replay: median intervals in the pilot were generally 20 seconds and one sampled pond had 98 seconds. Longer gaps also occur.
- All 199 sampled records from pond 1 and pond 2 have identical UTC timestamps and four core sensor values. This demands a full-record overlap audit before using these ponds as independent train/test units.
- Oxygen headers are inconsistent (e.g. g/ml, mg/L, and unspecified). No conversion or biological interpretation is assumed. Negative turbidity, -127 temperature, pH >14 and non-finite readings also occur.
- No real annotated urgency/intervention target has been established. Do not treat threshold-derived events as observed health outcomes.

## Run the complete audit

Python 3.10+ with pandas 2.x and NumPy. From the smart-aquaculture checkout:

```bash
python -m pip install "pandas>=2,<3" numpy
python P-UrgSync/data/audit_dataset.py --input-dir "../AquaSmart/AquaSmart-v2-FL-SMPC/dataset" --output P-UrgSync/data/results/full_audit.json
python -m unittest discover -s P-UrgSync/data -p "test_*.py" -v
```

Adjust the input path to your local AquaSmart checkout. To get the pinned source separately:

```bash
git clone --filter=blob:none --no-checkout https://github.com/louay221b/AquaSmart.git ../AquaSmart-data
git -C ../AquaSmart-data sparse-checkout init --cone
git -C ../AquaSmart-data sparse-checkout set AquaSmart-v2-FL-SMPC/dataset
git -C ../AquaSmart-data checkout --detach 3fb7fe8b5aa178e37401617c029a246c81d99b75
python P-UrgSync/data/audit_dataset.py --input-dir "../AquaSmart-data/AquaSmart-v2-FL-SMPC/dataset" --output P-UrgSync/data/results/full_audit.json
```

The audit is read-only: it reports headers, finite measurements, raw plausibility flags, exact timestamp availability, interval/gap statistics, and shared timestamps with identical core sensor tuples. It does not convert oxygen units, impute missing measurements or generate labels. ISO timestamps with seconds are recognized (including CET/UTC and explicit offsets); other timestamp formats are flagged rather than guessed. Naive times are included for descriptive within-pond statistics, not cross-pond matching.

## Next decision gate

1. Resolve sensor units from dataset documentation/calibration or exclude unverified sensors from biological targets.
2. Audit full timestamp coverage and cross-pond overlap; deduplicate or group shared data in the same partition, never split duplicates across train/test.
3. Define contiguous segments and physically justified thresholds for future threshold-crossing events; count event episodes per pond and horizon before training.
4. Select prediction windows and splits chronologically, with a purge gap at least as long as the combined lookback/forecast window to prevent shared observations across partitions.
5. If this corpus does not support sufficient reliable DO-based events, use the independent, hourly, explicitly unit-documented tilapia dataset as a candidate: https://doi.org/10.17632/dgdr2kfbyt.1 (CC BY 4.0). Its raw files and actual event counts still require auditing.

The P-UrgSync model and synchronization thresholds must not be tuned until this gate is completed.

## Stage 2 — causal predictive dataset (pilot design)

Run the complete source audit first, then:

```bash
python P-UrgSync/data/prepare_predictive_dataset.py --input-dir "../AquaSmart/AquaSmart-v2-FL-SMPC/dataset" --audit-report P-UrgSync/data/results/full_audit.json --output-dir P-UrgSync/data/results/predictive
python -m unittest discover -s P-UrgSync/data -p "test_*.py" -v
```

Use the same pinned input directory for both commands. The full mode requires
the 11 expected filenames, a matching full audit, and identical SHA-256 input
hashes. The audit hash checks establish consistency, not independently verified
authenticity of the entire input. The CSV and report are written under ignored
`results/`; no raw or derived observations are redistributed.

### Label, features, and evaluation boundaries

- The source article (Udanor et al., DOI 10.1016/j.dib.2022.108400, section 2)
  gives recommended temperature 25.5–30.5 °C and pH 6.5–8.2.
  These are **operating-range** limits, not proven life-threatening thresholds.
  The article documents DO in mg/L; inconsistent headers and extreme readings
  still require calibration/quality resolution, so DO is not a target or feature
  here.
- Default parameters in `predictive_config.json` are provisional: 300 s
  lookback, 300 s forecast, gaps no longer than 60 s, two consecutive observations
  violating the same sensor's same-direction limit. They are design choices,
  not optimized settings. Revise only based on training/validation or prior
  scientific rationale, never on test outcomes.
- A current out-of-range observation is routed to a reactive rule, not used
  as a prediction anchor. Otherwise, label 1 means a confirmed future excursion
  starts strictly after the anchor and is confirmed within the forecast horizon.
  Label 0 means no such **observed** confirmed event; not guaranteed real-world safety.
- Eight causal inputs: for each of temperature and pH, current value,
  past-window mean, population standard deviation, and endpoint change per minute.
  Timestamp, pond, segment, label, event ID and lead time are metadata, never
  model inputs. No interpolation, noise synthesis, normalization or balancing.
- Require explicit timezone and full clock; invalid/conflicting observations
  break segments. Exact cross-pond timestamp + four-sensor fingerprints are
  invalidated for all but the lexically first pond. This conservative choice
  does not prove source independence; inspect full overlap and near-duplicates.
- Cut the global chronology at 60% and 80% of distinct valid timestamps,
  before constructing any windows. No history, future, or coverage observation
  may cross a split, sensor-quality break or long gap. A valid observation at or
  after the horizon is required to confirm coverage but its value is not used
  beyond the horizon. The evaluation is chronological, not an unseen-pond test.
- Review counts of **distinct events** as well as windows. Overlapping windows
  are correlated; final reporting needs episode-level metrics and a separate
  robustness check. Do not train if classes or independent events are inadequate.

### Actual pilot results (18 December 2026)

Seven unit tests passed (two audit tests and five predictive preparation tests).
The 8,967-row pilot input generated the following, **not** a training dataset:

| Split | Normal | Future excursion | Distinct predicted sensor events |
|---|---:|---:|---:|
| Train | 186 | 0 | 0 |
| Validation | 65 | 5 | 2 |
| Test | 0 | 0 | 0 |

199 cross-pond duplicate rows from pond 2 were invalidated. 666 otherwise
window-eligible anchors were already outside the chosen operating ranges and
were reserved for a reactive mechanism (not included as classifier examples).
There are only 256 predictive windows in total and no positive training cases.
See `pilot_preparation_summary.json`. Do **not** train or report accuracy from
this pilot. Full data preparation and review is the next gate; if confirmed
excursions are too scarce, consider the independent tilapia time series noted
above and adapt its sampling windows and species-specific ranges separately.

## Stage 3 — full input reviewed, chronological window-rank split v2

The complete audit supplied on 18 December 2026 contains 1,114,970 rows,
1,108,476 precise timestamps, and 81,215 exact shared timestamp/four-sensor
tuples between ponds 1 and 2 (81,174 valid duplicate rows invalidated by the
preparation pipeline). Full preparation produced 43,303 windows, but the
original raw-timestamp split left only 54 test examples. No model was trained.

Use a predeclared 60/20/20 chronological split based on the ranks of eligible
anchor timestamps, not raw measurement timestamps or labels. The new cutoffs
are 2021-07-19 15:19:40 UTC and 2021-07-31 18:24:10 UTC. The full nominal
history (t−300 s) through the actual follow-up coverage endpoint must stay
inside its partition; exact timestamp ties cannot cross partitions. The
script verifies input audit hashes against preparation metadata, original
per-split counts, finite features, event metadata, and global disjointness of
both source intervals and event IDs. It preserves the input values and labels.
Original windows lost at the previous raw-timestamp split are not recovered.

From smart-aquaculture, after the full audit and preparation:

```bash
python P-UrgSync/data/resplit_predictive_dataset.py --input P-UrgSync/data/results/predictive/predictive_dataset.csv --preparation-report P-UrgSync/data/results/predictive/preparation_report.json --audit-report P-UrgSync/data/results/full_audit.json --output-dir P-UrgSync/data/results/chronological_v2
python -m unittest discover -s P-UrgSync/data -p "test_*.py" -v
```

Validated against the user's complete generated CSV and both reports:

| Partition | Normal | At-risk | Total | Distinct predicted sensor event IDs |
|---|---:|---:|---:|---:|
| Train | 25,241 | 735 | 25,976 | 211 |
| Validation | 8,022 | 610 | 8,632 | 136 |
| Test | 7,986 | 662 | 8,648 | 149 |

47 crossing windows were purged. Ten unit tests pass. See
`full_chronological_split_summary_v2.json` for hashes and partition details.
The derived CSV and raw observations are not added to Git.

Freeze this split for the main temporal experiment; tune only on training and
validation. Class weighting, preprocessing, and decision threshold selection
must not use test data. Test labels are reviewed here for dataset feasibility,
not model selection. The source is imbalanced across ponds (pond 7 contributes
about 77% of windows), and temperature dominates the predicted first events
(1,977 windows vs 30 for pH). Report per-pond and per-event metrics; do not
claim generalization to unseen ponds. A separate grouped held-out source
evaluation should keep ponds 1 and 2 together. This classifier dataset only
contains currently in-range anchors, not a full chronological sensor replay;
the synchronization policy must separately evaluate valid current excursions,
missing data and all traffic decisions on an independent full replay. The
operating-range label is not an observed intervention or clinical outcome.

## Stage 4 — predictor comparison

The chronological V2 CSV is now the frozen input to
[`../models/train_compare.py`](../models/train_compare.py). See the
[model experiment README](../models/README.md) for reproduction, actual
held-out detector results, and limitations. Do not reselect this test split
or tune decision thresholds using test results.

## Stage 5 — external source audit and V3 candidate

See [external-source investigation](external/README.md). Complete audits
of the two new supplied sources reveal limited clean pH onsets in KU-MWQ
and sensitivity to within-minute disagreement in the Indonesian trace.
The V2 dataset is retained. A separate sensor-target preparation script
revisits the original data with fixed V2 cutoffs; full-run counts still
await the complete local IoTPond files.
