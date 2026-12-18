"""Build causal TinyML features and future operating-range event labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from audit_dataset import SENSORS, normalize, parse_clock, timestamp_column

CORE = ("temperature", "ph", "oxygen", "turbidity")
TARGET = ("temperature", "ph")
EXPECTED = {f"iotpond{x}" for x in (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12)}
FEATURES = [f"{s}_{f}" for s in TARGET for f in ("last", "mean", "std", "delta_per_min")]
META = ["pond", "segment", "split", "timestamp_utc", "history_start_utc",
        "horizon_end_utc", "coverage_end_utc", "label", "future_event_id",
        "lead_time_s"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_inputs(files, audit, pilot):
    if len({p.stem.lower() for p in files}) != len(files):
        raise ValueError("Duplicate pond filenames")
    if not pilot:
        if {p.stem.lower() for p in files} != EXPECTED:
            raise ValueError("Full run requires all 11 ponds in pinned source")
        if not audit:
            raise ValueError("Full run requires --audit-report")
    if audit:
        report = read_json(audit)
        by_name = {r["file"].lower(): r for r in report["files"]}
        if set(by_name) != {p.name.lower() for p in files}:
            raise ValueError("Audit file list does not match input files")
        for p in files:
            a = by_name[p.name.lower()]
            if a["sha256_read_bytes"] != sha256(p):
                raise ValueError(f"Audit hash mismatch: {p.name}")
            if not pilot and a["scope"] != "full_file":
                raise ValueError(f"Partial audit: {p.name}")


def load_pond(path):
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig",
                      index_col=False, low_memory=False)
    clock, explicit = parse_clock(raw[timestamp_column(raw)])
    frame = pd.DataFrame({"timestamp": clock, "pond": path.stem.lower()})
    for key in CORE:
        cols = [c for c in raw.columns if re.match(SENSORS[key], normalize(str(c)))]
        if len(cols) > 1 or (key in TARGET and not cols):
            raise ValueError(f"{path.name}: missing or ambiguous {key}")
        frame[key] = (pd.to_numeric(raw[cols[0]], errors="coerce")
                      if cols else np.nan)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.loc[explicit].copy()
    # Physically broad quality bounds, NOT event thresholds.
    frame["valid"] = frame.temperature.between(0, 50) & frame.ph.between(0, 14)
    # Contradictions at one timestamp invalidate that timestamp; never average.
    grp = frame.groupby("timestamp", sort=False)
    conflict = (grp["temperature"].transform("nunique") > 1) | (grp["ph"].transform("nunique") > 1)
    any_invalid = ~grp["valid"].transform("all")
    frame["valid"] &= ~(conflict | any_invalid)
    stats = {"raw_rows": len(raw), "explicit_timestamp_rows": len(frame),
             "invalid_or_conflicting_rows": int((~frame.valid).sum()),
             "duplicate_timestamp_rows": int(frame.timestamp.duplicated().sum())}
    frame = frame.sort_values("timestamp", kind="stable").drop_duplicates("timestamp")
    return frame, stats


def remove_cross_duplicates(frame):
    # Only exact matches on the audited four-sensor fingerprint are removed.
    # Retain the lexically first pond; invalidated records break its peers' segments.
    keys = ["timestamp", *CORE]
    valid = frame.valid & frame[list(CORE)].notna().all(axis=1)
    idx = frame.loc[valid].sort_values("pond", kind="stable").index
    dup = frame.loc[idx].duplicated(keys, keep="first")
    duplicate_idx = idx[dup]
    frame.loc[duplicate_idx, "valid"] = False
    return frame.loc[duplicate_idx].groupby("pond").size().to_dict()


def split_and_segment(frame, max_gap):
    # All ponds use the same chronological cut points; no overlapping windows
    # or same-timestamp cross-pond copies can span partitions.
    stamps = frame.loc[frame.valid, "timestamp"].drop_duplicates().sort_values()
    if len(stamps) < 3:
        raise ValueError("Insufficient distinct valid timestamps")
    b1, b2 = stamps.iloc[int(len(stamps)*0.6)], stamps.iloc[int(len(stamps)*0.8)]
    frame["split"] = np.select([frame.timestamp < b1, frame.timestamp < b2],
                               ["train", "validation"], default="test")
    frame = frame.sort_values(["pond", "timestamp"], kind="stable").copy()
    start = ((frame.pond != frame.pond.shift()) |
             (frame["split"] != frame["split"].shift()) |
             (frame.timestamp.diff().dt.total_seconds() > max_gap) |
             ~frame.valid.shift(fill_value=False) | ~frame.valid)
    frame["segment"] = start.cumsum()
    return frame.loc[frame.valid].copy(), [b1.isoformat(), b2.isoformat()]


def event_onsets(x, bounds, persistence):
    """First sample of each consecutive violation in the same direction."""
    lo, hi = bounds
    mask = np.where(x < lo, -1, np.where(x > hi, 1, 0))
    changes = np.flatnonzero(np.r_[True, mask[1:] != mask[:-1], True])
    events = []
    for a, b in zip(changes[:-1], changes[1:]):
        if mask[a] and b-a >= persistence:
            events.append((a, a+persistence-1))
    return events, mask != 0


def build_segment(g, cfg):
    # Integer UTC seconds; raw timestamps include seconds. Preserve any subsecond
    # precision in the original datetime, use elapsed float seconds for features.
    times = g.timestamp.astype("int64").to_numpy() / 1e9
    times -= times[0]
    n = len(g)
    lookback, horizon = cfg["lookback_s"], cfg["horizon_s"]
    gap, persistence = cfg["max_gap_s"], cfg["persistence_samples"]
    all_events, already = [], np.zeros(n, dtype=bool)
    xs = {s: g[s].to_numpy(dtype=float) for s in TARGET}
    for sensor, x in xs.items():
        events, outside = event_onsets(x, cfg["bounds"][sensor], persistence)
        already |= outside
        all_events.extend((a, b, sensor) for a, b in events)
    # The whole retrospective interval must lie in this valid segment.
    # A coverage observation at or after t+h is required, but no later value
    # is used for the label. This makes sparse/gapped negatives conservative.
    i = np.arange(n)
    left = np.searchsorted(times, times-lookback, side="left")
    coverage = np.searchsorted(times, times+horizon, side="left")
    end = np.searchsorted(times, times+horizon, side="right")-1
    ok = ((times >= lookback) & (coverage < n) & (i-left+1 >= 3) &
          (times[left] - (times-lookback) <= gap) & (end > i))
    candidate = i[ok & ~already]
    result = {"segment": int(g.segment.iloc[0]), "pond": g.pond.iloc[0],
              "split": g["split"].iloc[0], "rows": n,
              "eligible_anchors": len(candidate),
              "already_outside_anchors": int((ok & already).sum()),
              "confirmed_sensor_episodes": len(all_events)}
    if not len(candidate):
        return pd.DataFrame(columns=META+FEATURES), result
    a, l = candidate, left[candidate]
    feature = {}
    for s, x in xs.items():
        ps = np.r_[0., np.cumsum(x)]
        ps2 = np.r_[0., np.cumsum(x*x)]
        size = a-l+1
        mean = (ps[a+1]-ps[l])/size
        variance = np.maximum(0, (ps2[a+1]-ps2[l])/size-mean*mean)
        feature.update({f"{s}_last": x[a], f"{s}_mean": mean,
                        f"{s}_std": np.sqrt(variance),
                        f"{s}_delta_per_min": (x[a]-x[l])*60/(times[a]-times[l])})
    # Find the next onset after each anchor, separately by sensor; require
    # confirmation before the horizon ends (both samples are strictly future).
    best = np.full(len(a), n, dtype=int)
    event_id = np.full(len(a), "", dtype=object)
    for sensor in TARGET:
        ev = sorted((on, confirm) for on, confirm, s in all_events if s == sensor)
        if not ev:
            continue
        starts, confirmations = np.asarray(ev).T
        pos = np.searchsorted(starts, a, side="right")
        safe = np.minimum(pos, len(starts)-1)
        use = ((pos < len(starts)) & (confirmations[safe] <= end[a]) &
               (starts[safe] < best))
        best[use] = starts[safe[use]]
        event_id[use] = [f"{g.pond.iloc[0]}:{g.timestamp.iloc[k].isoformat()}:{sensor}"
                         for k in best[use]]
    label = best < n
    lead = np.full(len(a), np.nan)
    lead[label] = times[best[label]]-times[a[label]]
    stamp = g.timestamp.reset_index(drop=True)
    out = pd.DataFrame({"pond": g.pond.iloc[0], "segment": int(g.segment.iloc[0]),
                        "split": g["split"].iloc[0],
                        "timestamp_utc": stamp.iloc[a].array,
                        "history_start_utc": stamp.iloc[l].array,
                        "horizon_end_utc": (stamp.iloc[a]+pd.Timedelta(seconds=horizon)).array,
                        "coverage_end_utc": stamp.iloc[coverage[a]].array,
                        "label": label.astype(int), "future_event_id": event_id,
                        "lead_time_s": lead, **feature})
    return out, result


def run(args):
    cfg = read_json(args.config)
    if (set(cfg["bounds"]) != set(TARGET) or
        any(not lo < hi for lo, hi in cfg["bounds"].values()) or
        min(cfg[k] for k in ("lookback_s", "horizon_s", "max_gap_s")) <= 0 or
        cfg["persistence_samples"] < 2):
        raise ValueError("Invalid configuration")
    files = sorted(p for p in args.input_dir.rglob("*.csv")
                   if re.fullmatch(r"iotpond\d+", p.stem, re.I))
    if not files:
        raise ValueError("No pond files found")
    validate_inputs(files, args.audit_report, args.pilot)
    frames, loading = [], {}
    for p in files:
        f, s = load_pond(p)
        loading[p.stem.lower()] = {**s, "sha256": sha256(p)}
        frames.append(f)
    frame = pd.concat(frames, ignore_index=True)
    removed = remove_cross_duplicates(frame)
    frame, cuts = split_and_segment(frame, cfg["max_gap_s"])
    rows, diagnostics = [], []
    for _, g in frame.groupby("segment", sort=False):
        out, stats = build_segment(g, cfg)
        diagnostics.append(stats)
        if not out.empty:
            rows.append(out)
    data = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=META+FEATURES)
    summary = {}
    for split in ["train", "validation", "test"]:
        d = data.loc[data["split"] == split]
        summary[split] = {"rows": len(d), "negative": int((d.label == 0).sum()),
                          "positive": int((d.label == 1).sum()),
                          "distinct_predicted_sensor_events": int(d.loc[d.label == 1,
                                                                         "future_event_id"].nunique()),
                          "ponds": sorted(d.pond.unique().tolist())}
    per_pond_split = []
    for (pond, split), d in data.groupby(["pond", "split"], sort=True):
        per_pond_split.append({"pond": pond, "split": split, "rows": len(d),
                               "positive": int((d.label == 1).sum()),
                               "negative": int((d.label == 0).sum()),
                               "distinct_predicted_sensor_events": int(d.loc[d.label == 1,
                                                                           "future_event_id"].nunique())})
    # Explicit diagnostics, not a claim of fitness for publication.
    report = {"scope": "pilot_only" if args.pilot else "full_input_pending_review",
              "config": cfg, "feature_columns": FEATURES, "metadata_not_model_inputs": META,
              "split_cutoffs_utc": cuts, "per_pond_input": loading,
              "cross_duplicate_rows_invalidated": removed,
              "partitions": summary, "per_pond_split": per_pond_split, "segments": diagnostics,
              "has_both_classes_each_split": all(s["positive"] and s["negative"]
                                                 for s in summary.values())}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_dir/"predictive_dataset.csv", index=False)
    (args.output_dir/"preparation_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"scope": report["scope"], "partitions": summary,
                      "has_both_classes_each_split": report["has_both_classes_each_split"]}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("predictive_config.json"))
    p.add_argument("--audit-report", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--pilot", action="store_true", help="Allow partial inputs; not for training claims")
    run(p.parse_args())
