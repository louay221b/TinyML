# Native ESP-IDF V7 benchmark firmware

The detected board is ESP32-D0WD-V3, revision 3.0, 4 MB flash, CP210x UART
(COM3 on the research PC). Target: ESP-IDF 5.5.6, original ESP32 target,
240 MHz fixed configured CPU, 4 MB flash, compiler -O2, floating-point
contraction and fast-math disabled, 8 KiB main-task stack.
No radio/sensor drivers, training, secure transport or power measurements
are included. The UART is a test harness with logical successful delivery.

The native project directly includes the unchanged, previously tested
`../firmware/P_UrgSync_Benchmark/core.h` and `model.h`. It preserves the
existing six policies, frozen parameters and serial replay format including
the inference-only warmed-up microbatch. The portable serial parser
`main/protocol.h` was compiled and passed host smoke tests for all six
modes, basic counters, expected score, malformed inputs and line overflow.
The ESP-IDF toolchain build and physical-board verification are pending.

## Build in ESP-IDF 5.5 PowerShell (Windows)

From the repository root:

```powershell
cd P-UrgSync\esp32_v7\idf
idf.py set-target esp32
idf.py build
idf.py size
```

Record the exact ESP-IDF version, commit, generated sdkconfig (local file)
and full compilation size output. Do not rebuild with different optimization
or CPU frequency between policies. If previous configuration exists, verify
the generated sdkconfig or recreate it using the committed defaults.

## Flash and verify (only once authorized to overwrite existing flash)

```powershell
idf.py -p COM3 flash
python -m pip install pyserial
python smoke_board.py --port COM3
```

Close other serial monitors before using the script. The firmware uses UART0
at 115200 baud, no flow control, and leaves the default console pins intact.
The script checks PING, INFO, each policy's reset/hold/guard outputs and
counters, and one model score against the frozen desktop reference
(absolute tolerance 1e-6). This limited smoke test is not a full replay
or a latency estimate. Use the separately delivered V7 benchmark package
and run_board.py for the real trace and repeated timing measurements.
Do not commit raw traces, serial logs with secrets, or firmware backups.

The serial command set is the same as the original Arduino sketch (see
../README.md); INFO additionally returns IDF version and configured CPU MHz.
The SUMMARY fields after its label are rows, packets, violations, NN calls,
opportunities, reactive shadow packets, optional packets, optional-budget
breaches, inference-budget breaches, sizeof(Engine), available heap bytes,
minimum free heap bytes since boot and configured CPU MHz. Heap diagnostics
include the firmware/runtime and UART buffers; they are not model RAM
alone. Model weights and biases occupy 92 raw bytes, not total deployment
footprint. Record static RAM and flash from idf.py size. Do not interpret
logical packet counts or inference timing as physical energy measurements.

## Desktop test (no IDF installation required)

From this directory, using GCC:

```sh
g++ -std=c++11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -pedantic -Imain -I../firmware/P_UrgSync_Benchmark tests/test_protocol.cpp -o test_protocol
./test_protocol
```

This uses a mock clock and mock heap: no test timing or RAM value from
the desktop unit tests is a physical ESP32 measurement.
