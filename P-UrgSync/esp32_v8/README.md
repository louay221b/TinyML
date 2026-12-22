# P-UrgSync V8 — ESP32 hardware benchmark package

December 2026. Native-cadence Oman–GAIN frozen V8 implementation.

**Completed physical evaluation:** The six-policy V8 ESP32 campaign at 240 MHz has been completed. See the [aggregate results](../../STARS/evidence/esp32_summary.csv) and [verification](../../STARS/evidence/esp32_verification.json). The separate [fixed-frequency campaign](../../STARS/esp32_multifrequency/README.md) extends this evaluation to 80, 160 and 240 MHz. The instructions below describe how to reproduce the original campaign; the original P-UrgSync primary policy is called STARS in the manuscript. No new training, policy search or test/external tuning is required. V7 board evidence is **not** V8 evidence.

## Modes

| Mode | Method | Gate | Proximity | Risk | Inference quota | Score |
|---|---|---:|---:|---:|---:|---:|
| 0 | P-UrgSync selective (primary) | 2% | 0.9 | 1 | 25% | 0.4 |
| 1 | No NN, same parameters | 2% | 0.9 | 1 | 0% | 0.4 |
| 2 | Risk only | 2% | 0.9 | 1 | 100% | 0.4 |
| 3 | Always NN, same parameters | 2% | 0.9 | 0 | 100% | 0.4 |
| 4 | Reactive guard + heartbeat | 0% | disabled | disabled | 0% | disabled |
| 5 | Always NN, independently validation-calibrated | 5% | 1.01 | 0 | 100% | 0.9 |

"Always" means every eligible inference opportunity, after mandatory,
history, budget and proximity gates; not literally every row. Modes 1–3
are same-parameter ablations of 0. Mode 5 was calibrated on Oman validation
for the same 1%-target under-cap selection as the primary, not on test/GAIN.
See sync_v8/README.md for matched/unmatched traffic and scientific limitations.

Implementation: 6-8-1 DO-only MLP, 56 int8 weight bytes + 36 int32 bias
bytes; double normalization, floating sigmoid, int32 MACs and int8
activations. These 92 bytes are not total model or firmware memory.
Uses actual elapsed seconds, history of observed values in [t-300,t],
300-s segment readiness, 900-s heartbeat, full-vector reset/guard and
exact frozen credit rules. Ring capacity 32 (observed maximum 6);
overflow is a replay error, never silent truncation. Per-run counters
persist across segment resets; each new START clears engine and counters.

## Windows / ESP-IDF 5.5

Download the private ZIP and extract it, including the evidence folder.
Open ESP-IDF 5.5 PowerShell. Navigate to the extracted folder (adjust
path if necessary), then run:

```powershell
cd "$HOME\P-UrgSync_V8_ESP32\idf"
idf.py set-target esp32
idf.py build
idf.py size
idf.py -p COM3 flash
cd ..
python -m pip install pyserial
python run_board.py --port COM3 --smoke
```

Use COM3 if it is still the CP210x bridge. Close any serial monitor, Arduino
IDE serial plotter, or prior process using the port. Firmware takes over
UART0 at 460800 baud (bootloader may still use 115200). The runner opens
with DTR/RTS inactive, validates the model and selection hashes and checks
the configured 240 MHz clock, then uses bounded 16-row blocks, sequenced
responses and a 15 s timeout. If needed, reset using EN and retry after
checking COM3 and the flashed project. A fresh output folder is required.

First sanity check the primary on the historical Oman test:

```powershell
python run_board.py --port COM3 --split test --mode 0 --repeat 3 --output results_oman_v8_primary
```

Then the five comparators on exactly the same rows:

```powershell
python run_board.py --port COM3 --split test --mode 1,2,3,4,5 --repeat 3 --output results_oman_v8_comparison
```

Finally evaluate external GAIN (81,234 rows, much longer than Oman). Start
with key primary/no-NN/calibrated-always modes, then complete the other
three modes if feasible; run three repetitions each. A one-run check first
may be useful; do not mix partial single-run evidence with the final repeats.

```powershell
python run_board.py --port COM3 --split external --mode 0,1,5 --repeat 3 --output results_gain_v8_primary_comparison
python run_board.py --port COM3 --split external --mode 2,3,4 --repeat 3 --output results_gain_v8_ablation
```

Output files are written incrementally: per-row CSV, per-run JSON,
board_info.json, kernel_benchmark.json and board_summary.json. If
parity fails, do not interpret timing as a successful replay. Send the
failure.json, per-run CSV/JSON or console error. Keep outputs in separate
folders; nothing is overwritten. Do not commit raw rows to public GitHub.

Optional: record full application flash size/section sizes with
`idf.py size` and `idf.py size-components` from idf/. Compare build
configuration and map, not partition capacity, with model payload.
Engine size and free/minimum heap are reported by firmware: free heap is
system-wide, minimum is since boot, not specifically per run/model.

## What timings mean

Firmware times Engine::step using esp_timer_get_time(), **excluding**
UART receive, ASCII parse, formatting and response. Median, nearest-rank
p95 and max are reported separately for all decisions, decisions with and
without inference. All modes run in the same firmware. BENCH measures a
128-inference batch using synthetic varying features and a volatile score
checksum; 32 separate batch means summarized per invocation. This isolates
the kernel (including normalization/scaling, plus the small loop/checksum
overhead), not the whole decision or live sensor/network delay. No inference
observations => null statistics, not zero latency. Wall-clock serial replay
duration is NOT decision time. Run repetitions are technical repeats on
identical rows, not additional independent aquatic observations.

Power consumption requires a separate calibrated electrical measurement.
No energy or live radio/packet-loss result is derived from latency alone.
"Packets" are synchronization decisions, not measured radio transmissions;
"violations" are observed pre-update held-value budget exceedances.

## Expected desktop counts (packets / violations / inferences)

| Mode | Oman test (7,666 rows) | GAIN external (81,234 rows) |
|---|---:|---:|
| 0 | 2723 / 2645 / 57 | 11866 / 92 / 28 |
| 1 | 2727 / 2651 / 0 | 11864 / 91 / 0 |
| 2 | 2732 / 2655 / 68 | 11866 / 92 / 28 |
| 3 | 2734 / 2658 / 73 | 11963 / 98 / 47940 |
| 4 | 2681 / 2655 / 0 | 11848 / 107 / 0 |
| 5 | 2701 / 2644 / 4926 | 11848 / 107 / 62499 |

GAIN no-NN has one fewer observed exceedance and two fewer packets than
primary; do **not** claim that TinyML improves quality over this reference.
Matched traffic is not guaranteed by modes sharing thresholds. See frozen
report. Board runner compares all seven expected per-row fields (including
absolute score tolerance 1e-6), sequence and every deterministic counter.
Reference data never sent to board.

## Desktop verification and reproduction

Private evidence CSV files remain in the private ZIP. Public repo contains
only code, hashes and aggregate metrics. To reproduce references use the
frozen Oman-GAIN corpus and previous V8 training archive (no refit):
```bash
python build_evidence.py --sync-dir ../sync_v8 --measurements /path/oman_gain_measurements.csv --results /path/frozen_v8_results --output evidence
python export_model.py --model /path/frozen_v8_results/do_model.json --selection /path/frozen_v8_results/frozen_selection.json --output idf/main/model.h
python verify_host.py --output host_verification.json
```
Same portable engine and command parser compiled with g++ -O2,
-fno-fast-math and -ffp-contract=off. Reference built independently from
frozen measurement data and checked against all previously recorded
aggregate replay counters; primary additionally compared to the original
V8 board seeds. V8 firmware and UART runner still require actual ESP32
validation. Do not report desktop latency as physical performance.
