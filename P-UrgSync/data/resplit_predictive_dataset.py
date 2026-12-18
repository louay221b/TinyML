"""Freeze a chronological, label-blind 60/20/20 split of prepared windows.

No raw measurements or labels are changed. Existing CSV window construction
and exclusions are preserved. The full nominal history through the observed
coverage endpoint must belong to the same split. Never fit to the test split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PARTITIONS = ("train", "validation", "test")
TIMES = ("timestamp_utc", "history_start_utc", "horizon_end_utc", "coverage_end_utc")


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def temporal_assignment(anchor, coverage, lookback_s):
    """Use anchor ranks alone; all ties remain in the same partition."""
    if len(anchor) < 5 or anchor.isna().any() or coverage.isna().any():
        raise ValueError("Not enough valid timestamps")
    ordered = anchor.sort_values().reset_index(drop=True)
    cuts = [ordered.iloc[len(ordered) * 6 // 10], ordered.iloc[len(ordered) * 8 // 10]]
    a, b = cuts
    if not a < b:
        raise ValueError("Chronological cutoffs are identical")
    nominal_start = anchor - pd.Timedelta(seconds=int(lookback_s))
    split = np.select([anchor < a, anchor < b], PARTITIONS[:2], default="test")
    keep = np.select([split == "train", split == "validation"],
                     [coverage < a, (nominal_start >= a) & (coverage < b)],
                     default=nominal_start >= b)
    return split, keep.astype(bool), cuts


def counts(frame, label):
    pos = frame.loc[label.eq(1)]
    return {"rows": len(frame), "negative": int(label.eq(0).sum()),
            "positive": int(label.eq(1).sum()),
            "positive_fraction": float(label.mean()) if len(frame) else None,
            "distinct_predicted_sensor_events": int(pos.future_event_id.nunique()),
            "positive_windows_by_first_event_sensor": {
                k: int(v) for k,v in pos.future_event_id.str.rsplit(":", n=1).str[-1].value_counts().items()},
            "ponds": sorted(frame.pond.unique().tolist())}


def main(args):
    prep = json.loads(args.preparation_report.read_text(encoding="utf-8"))
    audit = json.loads(args.audit_report.read_text(encoding="utf-8"))
    if prep["scope"] != "full_input_pending_review":
        raise ValueError("Expected a full preparation report")
    raw = {Path(f["file"]).stem.lower(): f for f in audit["files"]}
    if set(raw) != set(prep["per_pond_input"]):
        raise ValueError("Source pond sets do not match")
    for pond, entry in prep["per_pond_input"].items():
        if raw[pond]["scope"] != "full_file" or raw[pond]["sha256_read_bytes"] != entry["sha256"]:
            raise ValueError(f"Source audit mismatch: {pond}")
    # Read and write strings to preserve the exact feature values and labels.
    frame = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    if frame.empty or set(frame.columns) != set(prep["feature_columns"]+prep["metadata_not_model_inputs"]):
        raise ValueError("Missing or unexpected columns")
    if not set(frame.pond).issubset(raw):
        raise ValueError("Unknown pond")
    label = pd.to_numeric(frame.label, errors="raise")
    if not label.isin([0,1]).all() or frame.duplicated(["pond","timestamp_utc"]).any():
        raise ValueError("Invalid label or duplicate pond timestamp")
    prior = {}
    for s in PARTITIONS:
        mask = frame.split.eq(s)
        prior[s] = counts(frame.loc[mask], label.loc[mask])
        for key in ("rows", "negative", "positive", "distinct_predicted_sensor_events"):
            if prior[s][key] != prep["partitions"][s][key]:
                raise ValueError(f"CSV disagrees with preparation report: {s}/{key}")
    if sum(v["rows"] for v in prior.values()) != len(frame):
        raise ValueError("Unexpected original split")
    feature_numeric = frame[prep["feature_columns"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(feature_numeric.to_numpy()).all():
        raise ValueError("Nonfinite feature")
    clock = {c:pd.to_datetime(frame[c], format="mixed", utc=True, errors="raise") for c in TIMES}
    if any(x.isna().any() for x in clock.values()):
        raise ValueError("Missing timestamp")
    cfg = prep["config"]
    l, h = int(cfg["lookback_s"]), int(cfg["horizon_s"])
    t, hist, end, cov = (clock[c] for c in TIMES)
    if not ((hist >= t - pd.Timedelta(seconds=l)) & (hist <= t) &
            (end == t + pd.Timedelta(seconds=h)) & (cov >= end) &
            (cov <= end + pd.Timedelta(seconds=int(cfg["max_gap_s"])))).all():
        raise ValueError("Invalid window boundaries")
    lead = pd.to_numeric(frame.lead_time_s.replace("", np.nan), errors="raise")
    positive = label.eq(1)
    if not (frame.future_event_id.ne("") == positive).all() or not (lead.notna() == positive).all():
        raise ValueError("Invalid event/label metadata")
    if not lead[positive].between(0, h, inclusive="right").all():
        raise ValueError("Invalid event lead time")
    split, keep, cut = temporal_assignment(t, cov, l)
    result = frame.loc[keep].copy()
    result["split"] = split[keep]
    result = result.assign(_anchor=t.loc[result.index]).sort_values(["_anchor","pond"], kind="stable").drop(columns="_anchor")
    # Strong check: each nominal history-through-coverage interval is
    # globally disjoint from the other partitions, including across ponds.
    parts, intervals = {}, {}
    per_pond = []
    for s in PARTITIONS:
        x = result.loc[result.split.eq(s)]
        parts[s] = counts(x, label.loc[x.index])
        if not len(x) or not parts[s]["positive"] or not parts[s]["negative"]:
            raise ValueError(f"Partition has insufficient classes: {s}; do not fit")
        intervals[s] = {"nominal_history_min_utc": (t.loc[x.index].min()-pd.Timedelta(seconds=l)).isoformat(),
                        "coverage_max_utc": cov.loc[x.index].max().isoformat()}
        for pond, g in x.groupby("pond"):
            per_pond.append({"split": s, "pond": pond, **counts(g, label.loc[g.index])})
    for left, right in zip(PARTITIONS, PARTITIONS[1:]):
        if not pd.Timestamp(intervals[left]["coverage_max_utc"]) < pd.Timestamp(intervals[right]["nominal_history_min_utc"]):
            raise ValueError("Cross-partition interval overlap")
    event_splits = result.loc[result.future_event_id.ne("")].groupby("future_event_id").split.nunique()
    if (event_splits > 1).any():
        raise ValueError("Cross-partition event overlap")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir/"predictive_dataset_chronological_v2.csv"
    if target.resolve() == args.input.resolve():
        raise ValueError("Must not overwrite input")
    result.to_csv(target, index=False, lineterminator="\n")
    report = {"protocol": "P-UrgSync chronological window-rank v2; fixed 60/20/20",
              "input_sha256": digest(args.input),
              "preparation_report_sha256": digest(args.preparation_report),
              "audit_report_sha256": digest(args.audit_report),
              "output_sha256": digest(target),
              "input_rows": len(frame), "output_rows": len(result),
              "purged_rows": int((~keep).sum()),
              "split_cutoffs_utc": [c.isoformat() for c in cut],
              "purged_by_candidate_split": {s: int(((split==s)&~keep).sum()) for s in PARTITIONS},
              "previous_partitions": prior, "partitions": parts,
              "source_time_intervals": intervals, "per_pond_split": per_pond,
              "feature_columns": prep["feature_columns"],
              "config": cfg, "cross_partition_interval_overlap": False,
              "cross_partition_event_overlap": False,
              "limitations": [
                  "Cutoffs depend only on times of eligible windows, not labels.",
                  "Original raw-time split already excluded windows crossing its boundaries; they are not recovered.",
                  "Labels are observed first operating-range excursions, not fish-health outcomes.",
                  "Source dependence remains possible; report performance per pond and add grouped held-out pond checks.",
                  "Only currently in-range anchors are included; a separate raw-stream replay is needed for synchronization.",
                  "No model fitting, resampling, threshold tuning or test-based optimization was performed."
              ]}
    out = args.output_dir/"chronological_split_report_v2.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"output_rows":len(result),"purged_rows":report["purged_rows"],"partitions":parts},indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--preparation-report", type=Path, required=True)
    p.add_argument("--audit-report", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    main(p.parse_args())
