# P-UrgSync — Predictive, budget-aware TinyML synchronization for aquaculture digital twins

Research in progress, targeting AINA 2027.

P-UrgSync studies how resource-constrained IoT nodes can selectively synchronize a digital twin with a predictive, budget-aware policy. The approach combines reactive guards, adaptive communication and selective TinyML inference.

## Repository guide

| Directory | Contents |
| --- | --- |
| [Data pipeline](P-UrgSync/data/README.md) | Audit, real-data unification, provenance, chronological splits and sensor-specific label preparation. |
| [Models](P-UrgSync/models/README.md) | Predictor comparison, training and software quantization. |
| [V3](P-UrgSync/sync_v3/README.md) | Predictive synchronization replay and exploratory stress/quality studies. |
| [V4](P-UrgSync/sync_v4/README.md) | Per-sensor predictors and joint sequential replay. |
| [V5](P-UrgSync/sync_v5/README.md) | Budget-aware policies and mixed experts. |
| [V6](P-UrgSync/sync_v6/README.md) | Validation-calibrated, matched-traffic comparison. |
| [V7](P-UrgSync/sync_v7/README.md) | Selective TinyML inference, budget and ablation studies. |
| [ESP32 benchmark](P-UrgSync/esp32_v7/README.md) | Portable C++ policy core, frozen INT8 model and Arduino serial benchmark. |

Each stage has its own protocol, reproduction instructions, tests and/or summary results. The original `P-UrgSync/` directory layout is retained so existing relative paths still work. In stage-level instructions referring to the former `smart-aquaculture` working directory, use the root of this repository instead.

## Current status

- Data preparation and software evaluation have been performed on real aquaculture measurements; raw datasets and derived observation-level tables are not distributed here. Source attribution, availability and preparation instructions are documented in the data READMEs. Obtain original data under their respective access and licensing terms.
- V4–V7 are exploratory experiments on previously examined traces; independent confirmation, particularly for dissolved oxygen, is still pending. The labels describe synchronization error, not validated biological hazard ground truth.
- The V7 C++ implementation was verified on a desktop. Physical ESP32 measurements (latency, RAM, flash and energy), live communication and security integration are future work, not measured results.

## Reproduction

Clone the repository, consult the stage-specific READMEs, obtain the authorized external datasets and install dependencies indicated in the relevant instructions. The committed ESP32 sketch can be opened in Arduino IDE; the full replay and serial runner require the separately prepared benchmark package, as documented in its README.

This independent repository contains only the P-UrgSync research subtree; it does not reproduce the original smart-aquaculture project or its history.
