"""Audit Oman and Colombia archives for a multi-sensor P-UrgSync extension.

No training, interpolation, synthetic events, or change to the V2 dataset.
Oman's minute-level view requires >=5 distinct timestamps, bans invalid
measurements for the affected sensor in that minute, and uses the right
boundary as availability time. It is an exploratory operational proxy.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from audit_external_sources import event_audit, qstats, range_state

SENSORS = ("temperature", "ph", "do")
# V2 temperature/pH references (not tilapia-specific health thresholds).
# DO <5 is an exploratory early-warning reference; <3 is the Oman paper's
# hypoxia reference. pH upper 9 is only a sensitivity setting.
TARGETS = {
    "temperature_v2": ("temperature", (25.5, 30.5)),
    "ph_v2": ("ph", (6.5, 8.2)),
    "ph_upper9_sensitivity": ("ph", (6.5, 9.0)),
    "do_below5_warning": ("do", (5.0, np.inf)),
    "do_below3_hypoxia": ("do", (3.0, np.inf)),
}
OFFLINE_END = pd.Timestamp("2026-04-01")
MIN_READINGS = 5


def read_member(z, suffix):
    names = [n for n in z.namelist() if n.endswith(suffix) and "/.git/" not in n]
    if len(names) != 1:
        raise ValueError(f"Expected exactly one {suffix}, found {names}")
    raw = z.read(names[0])
    return raw, {"member": names[0], "sha256": hashlib.sha256(raw).hexdigest()}


def read_oman(z, suffix):
    raw, meta = read_member(z, suffix)
    d = pd.read_csv(io.BytesIO(raw)).rename(columns={
        "temp_c": "temperature", "do_mgL": "do", "timestamp": "time"
    })
    d.time = pd.to_datetime(d.time, format="mixed", errors="raise")
    if d.time.isna().any() or d.node_id.nunique(dropna=False) != 1:
        raise ValueError("Expected one node and valid timestamps")
    for s in SENSORS:
        d[s] = pd.to_numeric(d[s], errors="coerce")
    return d, meta


def fingerprint_overlap(offline, live):
    """Diagnostic only: nearest timestamps within 3 s at 0 and +/-4h.
    Count offline rows whose three sensor values exactly match the nearest
    live row. Not a justified clock correction, independent-pair count,
    or proof of the true timezone.
    """
    a = offline[["time", *SENSORS]].sort_values("time").copy()
    b = live[["time", *SENSORS]].sort_values("time").rename(columns={"time": "live_time"})
    result = {}
    for offset in (0, -4, 4):
        a["shifted_time"] = a.time + pd.Timedelta(hours=offset)
        m = pd.merge_asof(a, b, left_on="shifted_time", right_on="live_time",
                          direction="nearest", tolerance=pd.Timedelta(seconds=3),
                          suffixes=("_offline", "_live"))
        exact = np.logical_and.reduce([
            m[s+"_offline"].eq(m[s+"_live"]) for s in SENSORS
        ])
        result[str(offset)] = {
            "nearby_timestamp_offline_rows": int(m.live_time.notna().sum()),
            "exact_three_sensor_matches": int(exact.sum()),
            "matches_by_offline_date": {
                str(k): int(v) for k, v in m.loc[exact].groupby(m.time.dt.date).size().items()
            },
        }
    return result


def valid_mask(d, sensor):
    x = d[sensor]
    finite = np.isfinite(x)
    if sensor == "temperature":
        return finite & x.between(0, 50)
    if sensor == "ph":
        return finite & x.between(0, 14)
    # Zero DO readings are reported as anomalies by the Oman authors.
    # Positive extreme readings are not automatically declared calibrated.
    return finite & x.gt(0)


def stats(d):
    t = d.time.sort_values()
    g = d.groupby("time")
    return {
        "rows": len(d),
        "first_time": str(t.iloc[0]),
        "last_time": str(t.iloc[-1]),
        "additional_same_timestamp_rows": int(t.duplicated().sum()),
        "time_order_inversions": int(d.time.diff().lt(pd.Timedelta(0)).sum()),
        "conflicting_timestamp_groups": {
            s: int(g[s].nunique(dropna=False).gt(1).sum()) for s in SENSORS
        },
        "zero_do_rows": int(d.do.eq(0).sum()),
        "interval_seconds": qstats(t.drop_duplicates().diff().dt.total_seconds()),
        "distinct_timestamp_gaps_over_60s": int(t.drop_duplicates().diff().dt.total_seconds().gt(60).sum()),
        "sensor_quantiles": {s: qstats(d[s]) for s in SENSORS},
        "broad_invalid_rows": {s: int((~valid_mask(d, s)).sum()) for s in SENSORS},
    }


def clean_timestamps(d):
    f = d.sort_values("time", kind="stable").copy()
    g = f.groupby("time", sort=False)
    for s in SENSORS:
        f[s+"_valid"] = valid_mask(f, s) & ~g[s].transform("nunique", dropna=False).gt(1)
    # Identical repeats collapse; conflicts remain as invalid positions.
    return f.drop_duplicates("time").copy()


def seconds(t):
    return pd.DatetimeIndex(t).astype("datetime64[ns]").astype("int64").to_numpy()/1e9


def minute_view(f):
    f = f.copy()
    f["end"] = f.time.dt.floor("min") + pd.Timedelta(minutes=1)
    g = f.groupby("end", sort=True)
    b = g.size().rename("readings").to_frame()
    for s in SENSORS:
        b[s] = g[s].median()
        b[s+"_valid"] = g[s+"_valid"].all() & b.readings.ge(MIN_READINGS)
    return b, f


def counts_by_target(f, b, rows):
    result = {}
    for name, (s, bounds) in TARGETS.items():
        valid = f[s+"_valid"].to_numpy(bool)
        minute_valid = b[s+"_valid"].to_numpy(bool)
        state = pd.Series(range_state(rows[s].to_numpy(), bounds), index=rows.index)
        extremes = state.groupby(rows.end).agg(["min", "max"]).reindex(b.index)
        unanimous = minute_valid & extremes["min"].eq(extremes["max"]).to_numpy()
        views = {
            "native": (seconds(f.time), f[s].to_numpy(), valid),
            "minute_median": (seconds(b.index), b[s].to_numpy(), minute_valid),
            "minute_consensus": (seconds(b.index), b[s].to_numpy(), unanimous),
        }
        result[name] = {
            view: event_audit(t, x, mask, mask, bounds)
            for view, (t, x, mask) in views.items()
        }
        result[name]["minute_disagreement_count"] = int((minute_valid & ~unanimous).sum())
    return result


def audit_campaign(d):
    f = clean_timestamps(d)
    b, rows = minute_view(f)
    return {
        "stats": stats(d),
        "distinct_minutes": len(b),
        "minutes_with_at_least_5_distinct_times": int(b.readings.ge(MIN_READINGS).sum()),
        "readings_per_minute": qstats(b.readings),
        "targets": counts_by_target(f, b, rows),
    }


def audit_colombia(z):
    raw, meta = read_member(z, "Monteria_Aquaculture_Data.xlsx")
    x = pd.ExcelFile(io.BytesIO(raw))
    d = x.parse("Hourly Data").rename(columns={"DateTime": "time", "Temperature": "temperature",
             "Dissolved_Oxygen": "do", "pH": "ph", "Turbidity": "turbidity"})
    d.time = pd.to_datetime(d.time, errors="raise")
    d = d.sort_values("time")
    if d.time.isna().any() or d.time.duplicated().any():
        raise ValueError("Hourly timestamps must be unique and valid")
    t = seconds(d.time)
    counts = {}
    for name, (s, bounds) in TARGETS.items():
        valid = valid_mask(d, s).to_numpy(bool)
        state = range_state(d[s].to_numpy(), bounds)
        contiguous = np.diff(t)==3600
        # Two consecutive hourly excursions after a normal hour: diagnostic,
        # NOT the same event definition or predictive horizon as Oman.
        on = (state[1:-1]!=0) & (state[:-2]==0) & (state[1:-1]==state[2:])
        on &= contiguous[:-1] & contiguous[1:] & valid[:-2] & valid[1:-1] & valid[2:]
        counts[name] = {"outside_reference_rows": int((valid & (state!=0)).sum()),
                         "confirmed_two_hourly_observation_onsets": int(on.sum())}
    return {"file": meta, "stats": stats(d), "daily_aggregate_rows_not_used": len(x.parse("Daily Averages")),
            "turbidity_quantiles": qstats(d.turbidity), "targets": counts,
            "eligible_for_five_minute_forecasting": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oman", type=Path, required=True)
    p.add_argument("--colombia", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with zipfile.ZipFile(a.oman) as z:
        offline, offline_meta = read_oman(z, "/data/raw/offline/raw_readings.csv")
        live, live_meta = read_oman(z, "/data/raw/live/raw_readings_new.csv")
        events, events_meta = read_member(z, "/data/events/event_logs_new.csv")
        event_log = pd.read_csv(io.BytesIO(events))
    # Conservative campaign boundary: exclude all Apr 1+ from offline.
    # This also discards some potentially valid offline readings on Apr 1,
    # but avoids the known overlap and the out-of-documentation Apr 27 tail.
    safe = offline[offline.time < OFFLINE_END]
    with zipfile.ZipFile(a.colombia) as z:
        colombia = audit_colombia(z)
    result = {
        "purpose": "Exploratory suitability audit; no model fitting or independent confirmatory test",
        "sources": {"oman": "https://doi.org/10.3390/s26134242",
                    "colombia": "https://doi.org/10.17632/dgdr2kfbyt.1"},
        "history_s": 300, "horizon_s": 300, "max_gap_s": 60,
        "min_distinct_readings_per_minute": MIN_READINGS,
        "target_bounds": {n: {"sensor": s, "lower": b[0], "upper": None if np.isinf(b[1]) else b[1]}
                          for n,(s,b) in TARGETS.items()},
        "oman": {
            "offline_file": offline_meta, "live_file": live_meta,
            "offline_full_file_stats": stats(offline),
            "offline_rows_excluded_from_april_1": int(len(offline)-len(safe)),
            "offline_exclusive_end_local": OFFLINE_END.isoformat(),
            "offline_live_fingerprint_overlap": fingerprint_overlap(offline, live),
            "offline_before_april_1": audit_campaign(safe),
            "live": audit_campaign(live),
            "event_log": {**events_meta, "rows": len(event_log),
                          "used_as_model_features_or_ground_truth": False},
        },
        "colombia": colombia,
        "limitations": [
            "Source-reported IoT measurements, not independently verified fish-health labels.",
            "Do not merge offline and live: timestamp-shift fingerprint overlap and undocumented offline tail.",
            "Minute medians are available at the right edge; invalid/conflicting observations invalidate the affected sensor minute.",
            "Two consecutive native readings and two consecutive minute medians are different persistence definitions.",
            "Five readings per minute is a provisional coverage criterion, not a calibrated sensor-quality guarantee.",
            "Oman authors report pH sunlight artefacts and zero DO anomalies; remaining samples are not independently quality-certified.",
            "DO <5 is an exploratory warning proxy; DO <3 is the Oman article hypoxia reference. V2 temperature/pH thresholds are reference excursions only.",
            "Hourly Colombia series cannot label 5-minute events; daily aggregates are not new independent observations.",
        ],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for name in ("offline_before_april_1", "live"):
        c = result["oman"][name]
        print(name, c["stats"]["rows"], c["distinct_minutes"])
        for target, v in c["targets"].items():
            print(target, {k: (v[k]["eligible_windows"], v[k]["positive_windows"],
                               v[k]["predictable_distinct_onsets"]) for k in
                              ("native", "minute_median", "minute_consensus")})
    print("Colombia", colombia["targets"])


if __name__ == "__main__":
    main()
