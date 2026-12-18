# P-UrgSync V6 — validation-calibrated traffic comparison

18 December 2026. **Exploratory analysis, not independent confirmation.**
V4/V5 train/validation/test and KU traces are reused; the old test has
already been observed. No model refitting, no synthetic data augmentation,
no hardware measurements, no new DO site. All operating points frozen
using validation only before the V6 test replay. Do not choose a final
model using these known test results.

## Protocol

Identical minute-level complete-case traces, guards, heartbeat (15 min),
mandatory resets, lossless joint packets, error thresholds and causal
features as V5. Compare 12 method families: nine V5 model families,
fixed V5.1 expert assignment (recalibrate thresholds), and two new
non-learning baselines. All optional policies require the same causal
history eligibility as V5 (five past minutes, no current guard).
Periodic Guard requests optional packets at fixed age; Proximity Guard
requests when max over observed sensors of absolute current hold error
divided by its fixed error threshold reaches a calibrated scalar.
Neither uses future observations. All use the same V5 optional gate with
candidate credit percentages 1, 2, 5 and 10. Mandatory packets bypass it.

For each method enumerate the complete Cartesian V5 sensor threshold
grid (fixed mixed-expert mapping) or the baseline age/ratio grid.
Evaluate 16,476 validation configurations, including inactive cases.
Require per-series final cap for the selected gate. Select two operating
points per method and target (0.5%, 1%, 2%, 5%):
- under-cap: actual pooled validation packets <= floor((1+target/100)*R);
- matched band: also actual packets >= ceil((1+(target-.25)/100)*R).
Within constraints minimize joint pre-update exceedance minutes, then
packets, then smaller gate, then enumeration order. Missing band
candidates stay missing; no artificial traffic padding.
This is *validation traffic calibration*, not a guarantee of realized
test overhead. The optional gate caps predictive packets, not all
mandatory packets at every prefix. Compare test points as approximately
traffic-matched only if absolute packet difference <= floor(.0025*R_test)
(103 packets; 27 on validation). Report actual traffic and error separately.
Pointwise comparable does not mean statistically equivalent, and does not
guarantee traffic is comparable per site, either.

## Main results: under-cap validation calibration

Reactive: validation 10,807 packets / 1,201 exceedance minutes; old test
41,558 / 4,913. Here 'exceedance' is a minute with at least one channel
above its hold-error threshold *before* the mandatory update; not a
biological safety alarm or physical sensor error.

| Method | 0.5% validation packets / exceedances | Old test packets / exceedances | 1% validation packets / exceedances | Old test packets / exceedances |
|---|---:|---:|---:|---:|
| Periodic Guard | 10840/1194 | 41690/4912 | 10840/1194 | 41690/4912 |
| Proximity Guard | 10829/1190 | 41776/4767 | 10903/1171 | 41993/4607 |
| Linear | 10855/1181 | 41682/4886 | 10908/1177 | 42404/4614 |
| LR | 10850/1186 | 41684/4906 | 10903/1181 | 41779/4866 |
| DT | 10856/1185 | 41861/4856 | 10907/1184 | 42010/4841 |
| RF | 10854/1187 | 41731/4880 | 10912/1182 | 41953/4861 |
| NN float | 10851/1189 | 41675/4901 | 10909/1166 | 41807/4841 |
| NN INT8 | 10858/1182 | 41748/4868 | 10898/1163 | 41791/4842 |
| Residual float | 10848/1188 | 41681/4875 | 10906/1170 | 41808/4843 |
| Residual PTQ | 10829/1186 | 41642/4895 | 10868/1184 | 41684/4893 |
| Residual QAT | 10853/1190 | 41664/4881 | 10907/1185 | 41798/4883 |
| Mixed P-UrgSync | 10855/1180 | 41687/4883 | 10893/1161 | 41772/4834 |

At the 0.5% under-cap point, the mixed policy leads validation on error,
but Proximity Guard is better on old test: 116 fewer exceedances at 89 more
packets (within tolerance 103). At 1% validation point, mixed beats NN
INT8 by 19 packets and eight exceedances on old test (approximate traffic
match). Proximity Guard cuts test exceedances 6.23% with overhead 1.05%;
mixed 1.61% with overhead 0.52%. That pair is **not** test traffic matched
(221 packets difference). Linear realizes 2.04% overhead despite 1%
validation target and is not comparable to mixed on test. Do not claim
TinyML broadly dominates non-learning baselines. The forced matched-band
analysis is distinct, and missing points at 5% mean some families did not
use as much traffic; see full reports (no post-test tuning).

At the 0.5% **matched-band** point, Proximity Guard reaches 41,794/4,721
on old test versus NN INT8 41,748/4,868 (46 more packets, 147 fewer
exceedances), whereas mixed 41,687/4,883 is 107 packets away from proximity
and thus outside the predefined tolerance. The under-cap comparison above
has different validation-selected proximity parameters.

## Source-specific observations (1% under-cap validation target)

| Source | Reactive | Proximity Guard | Mixed | NN INT8 | Linear |
|---|---:|---:|---:|---:|---:|
| AquaSmart test packets / exceedances | 38877/2258 | 39114/2017 | 38896/2250 | 38911/2253 | 39607/1979 |
| Oman test packets / exceedances | 2681/2655 | 2879/2590 | 2876/2584 | 2880/2589 | 2797/2635 |

On Oman the proximity and mixed points differ by only three packets and
six exceedance minutes; DO-only exceedances: 2,588 vs 2,581 (reactive
2,652), so any additional TinyML gain against proximity is small and
single-site. AquaSmart proximity reduces pH exceedances more effectively
than mixed (which disables the optional pH path), but sends more packets.
The dataset shift is large (AquaSmart validation only 55 joint
exceedances versus 2,258 test). KU has zero reactive exceedances and no
DO; it provides no evidence of predictive benefit. No claim of statistical
significance; temporally correlated rows are not independent samples.

## Verification and reproducibility

4 unit tests, 144 native-C / Python randomized action checks (code only),
88 selected validation operating point parity checks, and 264 replay
accounting checks across validation/test/external. All selected cases
respect chosen gate's per-series final cap, and zero optional prefix
breaches. Mandatory temporary total-cap overruns are still possible.
Native C accelerates validation enumeration only; not ESP32 firmware.
Python reference generates final detailed replays. Require Python with
the same V4/V5 dependencies, NumPy, and GCC (Linux/WSL recommended;
Windows native compiler not tested). Never load untrusted joblib files.
From repository root, using verified V4/V5 artifacts:

```bash
python P-UrgSync/sync_v6/matched_traffic.py --master path/unified_real_water_quality.csv --labels path/v4_labels --v4-models path/experiment_v4/models.joblib --v5-directory path/experiment_v5 --v5-mixed-directory path/experiment_v5_1 --output-dir P-UrgSync/sync_v6/results/experiment_v6
python -m unittest discover -s P-UrgSync/sync_v6 -p 'test_*.py' -v
python P-UrgSync/sync_v6/verify_and_summarize.py --directory P-UrgSync/sync_v6/results/experiment_v6 --summary P-UrgSync/sync_v6/results/experiment_v6/comparison_report.json
```

Full candidate CSV, frozen selection, detailed per-source/per-series/per-
sensor replays and verification live in the V6 ZIP. Git includes compact
summary (each method/target/selection triple: packets, pre-update
exceedances, final per-series cap adhered), code and protocol.

## Next research step

Keep the strong non-learning baselines. Do not declare NN superior.
Prospectively investigate a low-cost proximity-first cascade with
selective INT8 inference for DO, but lock the protocol and collect a new
independent trace before claiming generalization. Compare at comparable
traffic and energy, include inference cost and actual ESP32 communication.
A new independent high-frequency DO site is especially valuable.
