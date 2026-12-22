# STARS fixed-frequency ESP32 benchmark (final stop-and-wait UART version)

The physical evaluation was completed on an ESP32-D0WD-V3 (4 MB flash) with ESP-IDF 5.5.6. Frozen firmware and decision parameters are used at 80, 160 and 240 MHz with dynamic frequency scaling disabled. Mode 0 is STARS; mode 5 is independently calibrated Always NN. This campaign is separate from the original six-policy 240 MHz benchmark.

## Prepare the private replay vectors

From the repository root, after reproducing the software artifacts as described in [the reproduction guide](../README.md):

```bash
python STARS/esp32_multifrequency/build_evidence.py --sync-dir P-UrgSync/sync_v8 --measurements oman_gain_output/oman_gain_measurements.csv --results v8_results --output STARS/esp32_multifrequency/evidence
```

Alternatively use the original authorized frozen V8 results directory. The manifest records checksums of the exact corpus and reference outputs. Do not publish generated row-level CSV files. The committed firmware model header is already frozen.

## Reproduce physical measurements

Open ESP-IDF 5.5.6 PowerShell, connect the board, close serial monitors and adapt the port as needed. From the repository root:

```powershell
cd STARS/esp32_multifrequency
python -m pip install pyserial
python test_multifrequency.py -v
python run_frequency.py --port COM3 --mhz all --split test --output results_multifrequency_v3
python summarize_frequency.py --input results_multifrequency_v3 --split test --output summary_oman_v3
python run_frequency.py --port COM3 --mhz all --split external --output results_multifrequency_v3
python summarize_frequency.py --input results_multifrequency_v3 --split all --output summary_final_v3
```

The tests verify the tooling (some require regenerated private vectors); they do not measure real ESP32 performance. The runner builds and flashes the application, verifies CPU configuration and firmware, and performs three alternating repeats of each policy per dataset and frequency. The UART transport uses 460,800 baud with one observation outstanding and verified responses. A failed session must not be mixed with successful measurements or retried mid-replay. Preserve failed sessions separately for diagnosis.

The firmware times the local decision routine, not UART, network delivery or energy. Output directories contain private replay logs: do not commit them. The public [aggregate comparison](../evidence/multifrequency_frequency_comparison.csv), [per-run summary](../evidence/multifrequency_verified_runs.csv), and [verification](../evidence/multifrequency_verification.json) document the successful completed campaign: 36 runs, 1,600,200 decisions. All verified actions and invocation indicators agree with the frozen reference. No new measurements are claimed by these reproduction instructions.
