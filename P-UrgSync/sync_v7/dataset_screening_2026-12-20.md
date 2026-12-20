# Independent aquaculture data screening — 20 December 2026

This is an acquisition and temporal-coverage audit only. No model has been
retrained, no policy threshold has been changed, and no new performance
claim has been made. The V7 confirmatory eligibility remains unchanged:
real new aquaculture source, documented units and time, measured
temperature, pH and dissolved oxygen (DO), and actual minute-level cadence,
with gaps reset. A slower source is not converted to one-minute data.

## Raw data actually inspected

### Cure4Aqua WP6 (Greece)
Source: https://doi.org/10.5281/zenodo.17278396
User-supplied workbook `Cure4Aqua WP6 - environmental parameters.xlsx`,
SHA256 `06d565a3a9fbd39af24b50e43b69fc05aa2c4ea908554389eb09f1d3d05fb584`.
One sheet, four tanks (G01/02 flow-through and G03/04 RAS).
DO 302 dates, pH and temperature 304 dates, 2023-09-07 to 2025-09-30.
All timestamps contain date only (midnight Excel values); successive
distinct observed dates are 1 to 14 days apart; median 2 days.
Oxygen is reported as **percent saturation**, not mg/L. No conversion
without the necessary documented physical/environmental context.
Intersection: 302 dates x 4 tanks = 1,208 numeric triplets, of which
973 are strictly positive across all three measurements
(G01 202, G02 191, G03 290, G04 290). Exact zero may denote missing or
invalid readings; source semantics require verification. These are not
quality-approved rows. Not eligible for V7; descriptive daily-scale only.

### GAIN Nowe Czarnowo carp farm (Poland)
Source: https://doi.org/10.5281/zenodo.5863000 (CC BY 4.0).
Downloaded original `ZUT_data_archive.zip`, MD5
`e1a2c0f1537739a3aa1669d5f022c430` matches published value;
SHA256 `6caebec50dc05806ce534e50b36f2b35acc061836dc21a64a34a469f0b433e3f`.
The project instrument report table 3.19 describes minute-level RAS sensing:
https://www.unive.it/pag/fileadmin/user_upload/progetti_ricerca/gain/documenti/GAIN_D11_Report_on_instrumentation_of_GAIN_pilot_sites.pdf
But the original timestamps matter, and the archive's observed median cadence
is 124 s (the planned cadence does not establish actual coverage).

| Sensor file | Rows | Median native interval (s) | Observed min–max |
|---|---:|---:|---|
| inflow_PH_sensor.csv | 125578 | 124 | 4.978068–8.07751 |
| inflow_o2_sensor.csv | 129676 | 124 | 0.152402–11.754541 mg/L |
| inflow_temperature_sensor.csv | 129676 | 124 | 5.944333–27.917074 °C |
| outflow_PH_sensor.csv | 0 | — | Empty file (header only) |
| outflow_o2_sensor.csv | 127552 | 124 | 0–16.77681 mg/L |
| outflow_temperature_sensor.csv | 127552 | 124 | 5.956093–27.695597 °C |

No duplicates within individual sensor timestamps; timestamps have explicit UTC
offsets. Inflow pH spans Dec 2 2019–Jun 3 2020. DO and T start Oct 24 2019.
All three inflow files have 81,234 exact common timestamps. With independent
fixed, non-overlapping minute bins (floor timestamp for grouping, available
only at right boundary), median aggregation and inner alignment produce
102,558 three-sensor bins; no interpolation. The median gap between occupied
bins is 120 s. Only 1,056 adjacent occupied-bin pairs are 60 s apart.
There are 101,502 contiguous minute runs, maximum length 27. Of these,
62 runs have at least six rows (1,114 rows total); 59 have at least eleven
rows (1,085 rows total). These are coverage diagnostics, not inference
opportunity counts; sensor calibration/quality and location still need review.
No complete triplet in outflow. The inflow is promising for a **separate
native-cadence experiment**, and short minute segments may support expressly
limited exploratory replay with gaps reset, but the whole trace does not
qualify as a continuous one-minute confirmatory dataset.

### Freshwater Fishpond Multisensor (Indonesia)
Source: https://doi.org/10.5281/zenodo.19210095 (CC BY 4.0).
Original CSV MD5 `01001e886aec885d6b58de69deeadc64` matches published value,
SHA256 `d99eb002f7cf6d2c842415a83ed044bc8bbe2cd25ff02a866c3a7c95f6eba0bc`.
**Correction to earlier metadata screening:** the CSV DOES contain
`timestamp` and `sample_id`, even though the descriptive README omits them.
2,153 unique timestamps, 2026-01-01 00:00 through 2026-01-08 11:20;
all 2,152 intervals = 300 s after chronological sorting. T/pH/DO complete;
T 15–37.99 °C, pH 4.51–10.50, DO 0.52–15.98 mg/L. The four classes occur
in nonoverlapping chronological blocks: Normal 638, Caution 670, Warning
478, Severe 367. The source describes threshold-generated labels; this
unusual ordering calls for provenance verification, not a conclusion
of fabrication. Do not treat labels as independently observed biological
outcomes, and do not upsample the 5-min trace.

### Fish Welfare Initiative (India)
Source: https://github.com/fish-welfare-initiative/Data-Campaign-Data
(the 17 pond CSVs as published; cite the organization, verify reuse terms).
This is a multi-pond dataset with IST timestamps, DO mg/L, pH, temperature
°C, sensor calibration/events and measurement-level QC flags. Complete
CSV contents fetched for all 17 pond files, IDs from Key_Events.csv.
All per-pond median timestamp gaps = 900 s (15 min). Across ponds:
72,750 timestamped triplets, 72,492 distinct within-pond timestamps
(258 duplicate timestamps beyond one per timestamp); 72,119 strictly
positive complete triplets; 63,936 strictly positive rows with all three
QC fields empty, before resolving timestamp duplication. The simple
nonzero/empty-flag check is not a finalized quality filter; any future
analysis must distinguish actual QC flags and event flags and resolve
duplicate/conflicting timestamps. Only three adjacent distinct within-pond
intervals <=60 s. Not a one-minute V7 dataset.

| Pond ID | Rows | Unique timestamps | Positive triplets | Positive unflagged rows | Git blob SHA |
|---|---:|---:|---:|---:|---|
| ara2_3b2f3973 | 4930 | 4930 | 4924 | 4174 | da25c26a6e14c0f40baed78651d7bc44917e3d95 |
| ara2_858b914c | 2338 | 2338 | 2338 | 2191 | b7eaf9a97c2e34b5bf6cf788e33b6b63ce77f4f4 |
| ara2_148f1633 | 2298 | 2298 | 2297 | 1915 | 2e71848b4dc78c982413e86e32cf874c5dcb9654 |
| ara2_29660d32 | 5592 | 5592 | 5589 | 5114 | 03bc40fdf3ca91cd7a4057d8bf632f49a11e7373 |
| ara2_3eab831e | 5584 | 5584 | 5563 | 4716 | 8218e6894e3a869efdf196365e1fb55599b5cb2a |
| ara2_c9cdacda | 5477 | 5477 | 5477 | 5034 | 38230b4530505b768043bf164999e4863969413d |
| ara2_573a2826 | 4480 | 4480 | 4480 | 3672 | 90208306fe08dcbcc859291fc67fc89559fca264 |
| ara2_4f79fc8d | 4436 | 4436 | 4435 | 4064 | d0b9dd8c5c5380cf38fae9dae2b7a13e22e3686a |
| ara2_0f143c64 | 4470 | 4470 | 4469 | 3944 | a82fbd3a321afe1fac7c846841da5822df201889 |
| ara2_0677080b | 3042 | 3042 | 3041 | 2794 | 50a1de266889fb2acdcf11511fac02186f3baf32 |
| ara2_ca187575 | 4206 | 4206 | 3711 | 3318 | 781884e2a7bb7873efd3e8a37a45b8030255179e |
| ara2_3ed4df8e | 4665 | 4441 | 4568 | 4068 | 254c1f0f3442ec32a8bc1d3401464335938fa747 |
| ara2_b3d128ac | 4435 | 4435 | 4434 | 4032 | 8d83580711b087ac93850785d2ddef8210e202d8 |
| ara2_45e1cde5 | 4414 | 4414 | 4413 | 3884 | 203b92eeede7031f2c21592210dc3fae1c639a3f |
| ara2_176528d3 | 4149 | 4149 | 4148 | 3619 | 3cc22b9880d2cc74fd5e20d3ffd339bea0e7bae9 |
| ara2_d52ddb31 | 4458 | 4458 | 4457 | 4030 | ad0ada61ab9fa270c4cf19ed3f6d742add627e53 |
| ara2_6ca69422 | 3776 | 3742 | 3775 | 3367 | ba8bc3d06f97c5e01f1241769507bb373e299781 |

## Other sources screened from descriptions/publications only

| Source | Reported cadence/coverage | Status |
|---|---|---|
| AI-Hub 640 eel farm, Korea | ~200,000, 1 min T/pH/DO | Priority authorization request; https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=640 |
| Thailand koi, Sensors 2026, 3238 | 45 days, raw 1 min, processed 5 min; T/pH/DO + actuator energy | Request raw data from authors; https://doi.org/10.3390/s26103238 |
| Indonesia shrimp-lettuce, Ula et al. | 60 days, reported 1 min T/pH/DO | Request raw data; https://doi.org/10.62527/joiv.10.5.4551 |
| China Shanghai bass feeding experiment | 5 s T/pH/DO, measurement during feeding study | Ask whether continuous raw logs available; https://doi.org/10.7671/j.issn.1001-411X.202410002 |
| Korea AI-Hub 500 whiteleg shrimp | 180,000 time-series entries, eight tanks, T/pH/DO, cadence not established | Same overseas authorization needed; https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=500 |
| Korea AI-Hub 71325 crab hatcheries | timestamp, tank ID, T/pH/DO; cadence unverified | Same overseas authorization needed; https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71325 |
| Montenegro coastal aquaculture | Four adjacent cages, eight weeks, 5 min; sensor drift concerns | Slow-cadence candidate; https://zenodo.org/records/22083546 |
| Mexico goldfish RAS | 7,399 automatic 30 s records with T/pH; only 17 manually measured DO values | Two-sensor candidate, no three-sensor minute replay; https://zenodo.org/records/20277084 |
| Norway marine post-smolt RAS | Four production cycles T/pH/O2 and other parameters; cadence unknown | Download attempt returned HTTP 502; not audited; https://doi.org/10.17632/zrmjktk992.6 |
| Vietnam rice-shrimp | 69 days, 19,500+ observations 5 min, T/pH/DO/EC | Request from author; slower cadence; https://jst-ud.vn/jst-ud/article/download/10847/7058 |
| Korea flow-through imputation study | T/pH/DO/salinity, minute missingness | Authors state they lack permission to share data; https://doi.org/10.1016/j.aquaculture.2025.742303 |
| Colombia Mugil incilis | 500 records per sensor, 5 min time windows | Slower cadence, separate study; https://doi.org/10.3390/technologies13070279 |
| India AWD | 4,300 threshold-based class samples | Static dataset, not verified measured time series; https://doi.org/10.17632/y78ty2g293.2 |
| AquaSense | Computer-generated | Exclude from independent real validation; https://doi.org/10.17632/fhnb2h7hyc.1 |

Previously audited sources are unchanged: Oman remains the main usable
high-frequency three-channel trace, not independent of V7 development;
AquaSmart/Nigeria DO quality/units unresolved; KU-MWQ and Siswanto omit
DO; Colombia hourly; Furqan and Islam have sampling/quality limitations.
See existing external audits.

## Decision
Prioritize author requests for true minute-level raw measurements (Korea,
Thailand, Indonesia and China), preserving permissions and metadata.
Consider GAIN Poland as first open native-cadence complementary trace and
India FWI as potential multi-pond slower-cadence evaluation. Do not silently
change V7 cadence, fit on external data and call it an independent test, or
pool neighboring tanks as independent farms. A new sampling-aware policy
would require a separately frozen V8 design and held-out sites.

No raw files or row-level derived observations are committed.
