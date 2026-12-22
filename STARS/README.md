# STARS reproducibility guide

The final software model and policy are frozen at V8. The original paths in `P-UrgSync/` are intentionally preserved. The two hardware campaigns are distinct and use the same frozen decision logic.

## 1. Data and software replay

Use Python with the dependencies in [requirements.txt](requirements.txt); a C compiler is required for native replay. From the repository root:

```bash
python -m pip install -r STARS/requirements.txt
python P-UrgSync/data/oman_gain_v3/prepare_oman_gain.py --base AquaSmart_Unified_Real_Dataset_v1_1.zip --gain ZUT_data_archive.zip --output-dir oman_gain_output
python P-UrgSync/data/labels_multirate_v8/build_labels_multirate.py --measurements oman_gain_output/oman_gain_measurements.csv --output-dir labels_v8_output
python P-UrgSync/sync_v8/run_v8.py --measurements oman_gain_output/oman_gain_measurements.csv --labels labels_v8_output --output-dir v8_results
python P-UrgSync/sync_v8/verify_v8.py --measurements oman_gain_output/oman_gain_measurements.csv --directory v8_results
```

The base archive and GAIN archive must be acquired separately under appropriate access terms. Oman minute aggregates and frozen chronological partitions are inherited from the versioned base archive, not reconstructed from scratch by this command. See the [data preparation details](../P-UrgSync/data/oman_gain_v3/README.md), [label protocol](../P-UrgSync/data/labels_multirate_v8/README.md), [software protocol](../P-UrgSync/sync_v8/README.md). Original sources: [Oman](https://github.com/AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset) ([DOI](https://doi.org/10.3390/s26134242)); [GAIN](https://doi.org/10.5281/zenodo.5863000). The pinned derived input archive is not redistributed, so the public repository alone is insufficient to reconstruct the exact corpus.

## 2. Embedded replay

- [Original 240 MHz benchmark](../P-UrgSync/esp32_v8/README.md): six policies, 36 runs.
- [Fixed-frequency benchmark](esp32_multifrequency/README.md): STARS versus independently calibrated Always NN at three CPU frequencies, 36 further runs.

Both campaigns require regenerated private replay inputs. The published files include the firmware, replay and verification tools, expected hashes, and aggregate measured results. No private row-level samples or raw hardware logs are included.

## 3. Results and figures

See [evidence](evidence/README.md) and [figure generation](figures/README.md). Every published experimental plot can be recreated from aggregate files without raw inputs or a connected board. Only the fixed-frequency campaign is used for comparisons across CPU frequencies, including its 240 MHz condition.
