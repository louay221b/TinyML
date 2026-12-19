# P-UrgSync V7 — ESP32 benchmark preparation

Frozen V7 DO INT8 weights, no retraining. Streaming portable C++ core and Arduino serial benchmark sketch. Desktop GCC C++11 verified across 120 series/policy comparisons (1,631,226 cumulative row evaluations of 271,871 rows), 7,897 actual-path INT8 score checks, zero max float32 score difference. Counts match archived V7 reports, not a per-row comparison with archived Python actions. No ESP32 compilation, physical measurement, or new independent validation has been performed.

Primary parameters: proximity .95, risk .8, score .8, transmission credit 10%, inference quota 25%. Model 6-8-1, INT8 weights/activations, int32 accumulators, double scaling/requantization/sigmoid; 92 raw weight and bias bytes only. State assumes immediate successful delivery, not live radio ACK. No live sensor drivers, secure transport or safety controller. Never infer measured energy from invocation counts.

Modes: 0 reactive; 1 same-threshold proximity no NN; 2 always DO after proximity; 3 risk-only without quota; 4 selective V7; 5 independently calibrated proximity-only .9. UART protocol at 115200: PING -> READY; M 0..5 resets the state -> OK; row n gap temperature pH DO (whitespace delimited, gap=1 on first row or missing minute, n=1/2/3 channels in fixed order) -> D action called score decision_us; S -> SUMMARY counters and heap/CPU; F reps six_features -> F reps score batch_us. Action 0 hold, 1 reset, 2 mandatory error guard, 3 heartbeat, 4 optional update. New series requires M; gaps preserve cumulative budgets.

Open firmware/P_UrgSync_Benchmark/P_UrgSync_Benchmark.ino in Arduino IDE, select actual ESP32 board and serial port, compile/flash. The separate P-UrgSync_V7_ESP32_Benchmark.zip delivered in the research conversation contains the exporter, full desktop verification script/report, 7,666-row Oman replay, expected outputs and run_board.py. Data not committed to Git. Run python -m pip install pyserial then python run_board.py --port COM5 --mode 4 --repeat 3 --output results_v7 from that package. Use distinct output directories for each mode. Record actual board/core/CPU frequency, flash and static RAM from compilation; benchmark per-decision time excluding UART and inference-only batches. Common sketch includes all policies, so separate builds required for model-specific flash comparisons. Measure energy with an external calibrated power analyzer, separate idle baseline and inference batches, and actual LoRa + security + ACK/retry operations under identical conditions. No hardware energy claim yet.

Host compilation: g++ -std=c++11 -O2 -ffp-contract=off -Wall -Wextra -pedantic host.cpp -o host
Then ./host 4 < oman_test_input.txt. Full archive has reproduction instructions. Prior TinyML, sync_v4-v7 and main branch untouched. Independent DO validation still pending.

## Native ESP-IDF alternative

For the ESP32-D0WD-V3 with ESP-IDF 5.5.6 installed, see [the native firmware project](idf/README.md). It reuses the same frozen core/model and replay protocol without Arduino. Host protocol smoke tests passed; the target build and board measurements have not yet been performed.
