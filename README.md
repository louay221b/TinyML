# STARS — Resource-aware TinyML synchronization for aquaculture digital twins

Research project targeting AINA 2027.

STARS combines deterministic synchronization guards, counterfactual refresh-benefit prediction, and resource-aware admission to selectively execute a compact INT8 neural network on an ESP32. The final frozen evaluation uses temperature, pH and dissolved oxygen measurements from Oman for training, calibration and historical testing, and GAIN (Poland) for external evaluation without recalibration.

## Final implementation and reproducibility

| Component | Location |
| --- | --- |
| Reproduction guide | [STARS](STARS/README.md) |
| Oman–GAIN corpus preparation | [Data preparation](P-UrgSync/data/oman_gain_v3/README.md) |
| Causal labels and features | [V8 labels](P-UrgSync/data/labels_multirate_v8/README.md) |
| Model training and policy calibration | [V8 software replay](P-UrgSync/sync_v8/README.md) |
| Original physical 240 MHz six-policy campaign | [ESP32 V8 benchmark](P-UrgSync/esp32_v8/README.md) |
| Fixed-frequency validation (80, 160 and 240 MHz) | [Multifrequency benchmark](STARS/esp32_multifrequency/README.md) |
| Aggregate experimental evidence | [Evidence](STARS/evidence/README.md) |
| Experimental figure generation | [Figures](STARS/figures/README.md) |

The physical campaigns comprised 72 technical replays, totaling 3,200,400 decisions across 88,900 distinct observations. Relative to independently calibrated Always NN, STARS reduced neural invocations by 98.84% on Oman and 99.96% on GAIN. Across the separate fixed-frequency campaign, median local decision latency was reduced by 62.72–80.60%, and cumulative decision time by 58.61–72.04%. See the evidence for per-site comparisons and reconstruction quality.

These are local decision measurements and logical refresh counts, not measured radio traffic or electrical energy. The replay assumes immediate successful delivery.

## Data access

Raw source datasets, derived observation-level inputs and outputs, and raw timing logs are not distributed here. Obtain authorized source inputs and follow the preparation guides. Aggregate reports, source code and checksums are provided; reproducing the full replay requires the exact authorized input archives.

## Development history

The original directory name `P-UrgSync/` is retained for compatibility. Earlier exploratory stages remain available: [data audit](P-UrgSync/data/README.md), [model comparison](P-UrgSync/models/README.md), [V3](P-UrgSync/sync_v3/README.md), [V4](P-UrgSync/sync_v4/README.md), [V5](P-UrgSync/sync_v5/README.md), [V6](P-UrgSync/sync_v6/README.md), [V7](P-UrgSync/sync_v7/README.md), [ESP32 V7](P-UrgSync/esp32_v7/README.md). They are not the final STARS measurements.
