# Aggregate experimental evidence

The files in this directory contain summary metrics and verification metadata, not observation-level datasets or raw serial logs.

| File group | Contents |
| --- | --- |
| dataset_audit, label_manifest, selection_protocol, frozen_selection | Frozen corpus, labeling, model and policy selection metadata |
| classifier_metrics, baseline_comparison, fidelity_metrics | Predictive metrics, software operating points, MAE/RMSE and replay AoI |
| esp32_summary, esp32_verified_runs, esp32_verification | Original six-policy physical 240 MHz campaign |
| multifrequency_frequency_comparison, multifrequency_summary, multifrequency_verified_runs | Separate fixed-frequency physical campaign |
| multifrequency_verification, multifrequency_audit_provenance | Audit and checksums of the fixed-frequency campaign |
| computation_scope | Measurement scope and interpretation |

The full software aggregate replay report is archived [here](../../P-UrgSync/sync_v8/replay_report.json). The fidelity recomputation and consolidation scripts require the exact authorized V8 inputs and/or private hardware archives. The fidelity script expects a V8 working directory with the software source and a `results/` subdirectory containing the frozen software replay outputs. See each script's CLI help. The published summary files can be checked and visualized without private inputs using the figure scripts.

These experiments quantify logical synchronization fidelity and embedded computation, not electrical energy consumption or actual network delivery.
