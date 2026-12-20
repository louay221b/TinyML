# Prospective independent confirmation plan — no new traces yet

The V4-V7 old test and KU are not confirmatory data. Lock the primary
V7 operating point (.95 proximity, .8 risk, .8 classifier, 25% inference
credit, 10% optional transmission credit) and same-parameter ablations
from frozen selection SHA256 2ec5e630abd6bef2ad737241f4ef0741de3ca3a0ae917c80ec7828f53050b089.
Also retain the independent V6/V7 validation-selected proximity-only
1% operating point (.9 proximity, gate 10%) and reactive reference.
Report secondary 0.5% settings separately, never choose by external result.
Use frozen V4 model hash recorded in replay_report.json.

Eligibility decided from provenance and time coverage, not performance:
new aquaculture monitoring site(s), measured chronological temperature,
pH and DO, documented units/timezone, site/sensor IDs, actual <=60s
cadence, permissive authorization for external research evaluation.
Do not fabricate samples or interpolate missing minutes. Aggregate
faster raw measurements using a fixed non-overlapping minute convention
available by decision time; reset on gaps and use identical complete-case
rows for each method. Prefer multiple independent farms and at least a
week of measurements per site as collection goal, not an exclusion based
on model performance. Report all qualifying traces, coverage and reactive
error events even when zero. Preserve data provenance, raw checksum,
audit and locked parameters before replay. No threshold or model
adaptation on the external set. If new sites are unavailable, report
exploratory work without independent-confirmation claim.

Report per-site and pooled paired counts of pre-update joint and
per-channel threshold exceedances, actual packets, NN opportunities,
actual calls and prefix cap breaches. Approximate traffic match criterion
<=0.25pp relative to that split's reactive count. Do not claim statistical
equivalence; report differences, and when enough independent sites are
available use site-level uncertainty (not treating minute rows as iid).
Real ESP32 trials separately measure inference time, RAM/flash, energy
per inference, radio energy and full operating energy. Compare same
firmware, sampling, payload, transport and radio configuration.

## External source candidate, not acquired or audited (18 December 2026)
- Korea AI-Hub dataset 640, Intelligent smart fish farm integrated data
  (eel): https://www.aihub.or.kr/aihubdata/data/view.do?aihubDataSe=data&currMenu=1&dataSetSn=640&topMenu=
- Kim, Park, Jung, "Machine Learning for the Prediction of Water Quality
  for Smart Aquaculture", ICMIC 2023, proceedings:
  https://icmic-conf.org/media?key=site%2Ficmic2023%2FICMIC2023_Proceedings_Online2.pdf#page=59
  Paper reports ~200,000 one-minute records (July–December 2021) including
  water temperature, pH, DO, other sensors. Paper also notes potential
  sensor issues; audit raw data without copying their interpolation.
- AI-Hub official data application is restricted to Korean nationals;
  usage policy describes a separate agreement for overseas users and
  export, and limitations on purpose/redistribution:
  https://www.aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105
  Ask AI-Hub (aihub@aihub.kr) / ETRI authors for explicit permission
  for overseas evaluation and a sensor-only raw subset. Do not bypass
  application or redistribute without permission. No dataset access
  or suitability confirmation today.
- Zenodo 10.5281/zenodo.19210095 (2153 freshwater fishpond samples with
  T/pH/DO): https://zenodo.org/records/19210095
  Metadata does not establish timestamp/cadence. Candidate only, not
  usable for replay until raw file audited; no assumption of continuity.

## Additional source screening (20 December 2026)

The original V7 operating point, eligibility criteria, and model remain
locked. No independent trace has been downloaded or evaluated.

- **Priority:** request authorized overseas research access to AI-Hub 640
  (eel farm). Request only the chronological water temperature, pH and DO
  subset, raw quality flags, units, time zone, and farm/tank/sensor IDs.
  The publication describes approximately 200,000 measurements at one-minute
  intervals; neither raw coverage nor license compliance has been verified.
- **Open candidate:** Cure4Aqua WP6 (Hellenic Centre for Marine Research),
  https://doi.org/10.5281/zenodo.17278396, file
  `Cure4Aqua WP6 - environmental parameters.xlsx`. Metadata lists two
  flow-through and two RAS tanks, with temperature, pH and DO. Download
  and audit actual timestamps, cadence, units and simultaneous completeness
  before eligibility. The earlier record
  https://doi.org/10.5281/zenodo.10939769 describes the same project;
  do not count the releases as independent farms without checking overlap.
- **Not confirmed eligible:** Zenodo 19210095 describes a static labeled
  fishpond classification dataset and does not establish chronological
  one-minute measurements in the public metadata.
- **Cross-domain only:** NEON water quality DP1.20288.001 provides minute
  measurements of pH and DO in wadeable streams; the separate PRT surface
  water temperature product DP1.20053.001 provides five- and thirty-minute
  averages. Do not treat streams as aquaculture farms or upsample the
  PRT product to simulate one-minute temperature. Any future cross-domain
  experiment requires compatible measured inputs and separate reporting.

Next action: obtain the open Cure4Aqua workbook and audit it without
training, adjusting thresholds, selecting by performance or fabricating
minute-level rows. In parallel, seek authorization for the Korean data.


## Audit completed (20 December 2026, later)

See [dataset_screening_2026-12-20.md](dataset_screening_2026-12-20.md) for
four additional raw-file audits (Cure4Aqua, GAIN Poland, Indonesia 2153
samples, Fish Welfare Initiative India) with data checksums and coverage
counts, plus further source screening. The Indonesia raw CSV **does**
contain timestamp and sample_id; actual cadence is 5 minutes. Poland's
nominal one-minute instrumentation yielded a median actual 124-second
cadence in the archive. No new source was confirmed eligible as a
continuous one-minute three-channel trace. No new model evaluation was
performed. Keep V7 frozen; investigate native-cadence evaluation
separately and request authorized raw one-minute data.
