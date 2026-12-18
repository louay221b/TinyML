"""P-UrgSync sensor-independent synchronization labels, on real one-minute traces.

One compact row per real anchor, with age-specific counterfactual outcomes.
No model fitting, resampling, synthetic DO, or cross-partition windows.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

BUDGETS = {"temperature_c": .5, "ph": .2, "do_mg_l": .75}
LOOKBACK = HORIZON = 5
AGES = range(1, 15)
EPS = 1e-10
PARTITIONS = ("train", "validation", "test", "external_candidate")
META = ["source", "series_id", "site_group", "partition", "timestamp"]
BASE = ["current", "mean", "std", "change_per_min"]
QUALITY = ["valid_count", "mad", "range"]
FEATURES = BASE + ["signed_dt_error", "age_min"]
EXTRA_FEATURES = FEATURES + QUALITY


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def label_run(x, budget):
    """Accept contiguous valid observations from ONE series and ONE split.

    Five prior minutes plus current for features; five future minutes for
    targets only. An age state is eligible iff no earlier/current single-
    channel hard guard would have required transmission since that send.
    Other channels can still make a state unreachable in a joint replay.
    """
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite run")
    t = np.arange(LOOKBACK, max(LOOKBACK, len(x)-HORIZON))
    hist = x[t[:, None] - np.arange(LOOKBACK, -1, -1)]
    future = x[t[:, None] + np.arange(1, HORIZON+1)]
    cur = x[t]
    now = (np.abs(future - cur[:, None]) > budget + EPS).sum(axis=1)
    result = {"current": cur, "mean": hist.mean(axis=1), "std": hist.std(axis=1),
              "change_per_min": (cur-hist[:, 0])/LOOKBACK,
              "refresh_violations": now}
    eligible_count = np.zeros(len(t), dtype=np.int8)
    positive_count = np.zeros(len(t), dtype=np.int8)
    for age in AGES:
        ix = np.flatnonzero(t >= age)
        end = t[ix]
        # Guard checked for each intervening minute, including the anchor.
        path = x[end[:, None] - np.arange(age-1, -1, -1)]
        old = x[end-age]
        feasible = (np.abs(path-old[:, None]) <= budget+EPS).all(axis=1)
        ix, old = ix[feasible], old[feasible]
        delta = np.full(len(t), np.nan)
        benefit = np.full(len(t), np.nan)
        delta[ix] = cur[ix] - old
        hold = (np.abs(future[ix]-old[:, None]) > budget+EPS).sum(axis=1)
        benefit[ix] = hold - now[ix]
        result[f"error_age_{age:02d}"] = delta
        result[f"benefit_age_{age:02d}"] = benefit
        eligible_count[ix] += 1
        positive_count[ix] += (benefit[ix] > 0)
    result["eligible_context_count"] = eligible_count
    result["positive_context_count"] = positive_count
    return t, pd.DataFrame(result)


def label_group(group, sensor):
    """Remove only invalid readings of THIS channel; gaps break continuity."""
    g = group.loc[group[sensor+"_status"].eq("valid") & group[sensor].notna()].copy()
    g = g.sort_values("timestamp").reset_index(drop=True)
    if g.timestamp.duplicated().any():
        raise ValueError("Duplicate timestamp within series/partition")
    if not len(g):
        return 0, 0, pd.DataFrame()
    dif = g.timestamp.diff().dt.total_seconds().to_numpy()
    starts = np.r_[0, np.flatnonzero(dif[1:] != 60)+1, len(g)]
    pieces = []
    for lo, hi in zip(starts[:-1], starts[1:]):
        if hi-lo < LOOKBACK+HORIZON+1:
            continue
        t, frame = label_run(g[sensor].to_numpy(float)[lo:hi], BUDGETS[sensor])
        ix = lo+t
        prefix = g.iloc[ix][META].reset_index(drop=True)
        for key in QUALITY:
            prefix[key] = g.iloc[ix][sensor+"_"+key].to_numpy()
        pieces.append(pd.concat([prefix, frame], axis=1))
    return len(g), len(starts)-1, pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def expand_contexts(frame):
    """Convert the compact CSV to ordinary labelled rows; only FEATURES /
    EXTRA_FEATURES are model inputs. Metadata and future-derived fields
    must NEVER be used as features. Call on a single partition at a time.
    """
    for age in AGES:
        col = f"benefit_age_{age:02d}"
        err = f"error_age_{age:02d}"
        mask = frame[col].notna()
        result = frame.loc[mask, META+BASE+QUALITY].copy()
        result["signed_dt_error"] = frame.loc[mask, err].to_numpy()
        result["age_min"] = age
        result["benefit"] = frame.loc[mask, col].astype("int8").to_numpy()
        result["label"] = (result.benefit > 0).astype("int8")
        yield result[META+EXTRA_FEATURES+["benefit", "label"]]


def build(master, source_manifest, output):
    original = json.loads(source_manifest.read_text(encoding="utf-8"))
    checksum = sha256(master)
    if checksum != original["files"]["unified_real_water_quality.csv"]["sha256"]:
        raise ValueError("Master CSV hash mismatch")
    cols = META + ["cadence_s", "periodic_1min_candidate"]
    for s in BUDGETS:
        cols += [s, s+"_status"]+[s+"_"+q for q in QUALITY]
    all_rows = pd.read_csv(master, usecols=cols, parse_dates=["timestamp"])
    if len(all_rows) != original["files"]["unified_real_water_quality.csv"]["rows"]:
        raise ValueError("Master row count mismatch")
    if all_rows.duplicated(["series_id", "timestamp"]).any():
        raise ValueError("Duplicate unified key")
    selected = all_rows.loc[all_rows.periodic_1min_candidate.eq(True) &
                            all_rows.cadence_s.eq(60) &
                            all_rows.partition.isin(PARTITIONS)].copy()
    assert not selected.source.isin(["indonesia", "colombia"]).any()
    output.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": "sensor_labels_v4.0", "master_sha256": checksum,
              "master_rows": len(all_rows), "budgets": BUDGETS,
              "lookback_min": LOOKBACK, "horizon_min": HORIZON,
              "max_heartbeat_min": 15, "ages_min": list(AGES),
              "model_features": FEATURES, "optional_quality_features": QUALITY,
              "label_definition": "1 iff refresh now yields fewer future budget violations than holding age-specific last-sent value for five minutes",
              "eligibility": "valid contiguous single sensor; all intervening and current errors <= budget; within series/partition; 5 future samples observed",
              "partitions": list(PARTITIONS), "files": {}, "series": []}
    for sensor in BUDGETS:
        for part in PARTITIONS:
            pieces = []
            for keys, group in selected.loc[selected.partition.eq(part)].groupby(["source", "series_id", "site_group"], sort=True):
                n, runs, f = label_group(group, sensor)
                if not n:
                    continue
                counts = {"source": keys[0], "series_id": keys[1], "site_group": keys[2],
                          "sensor": sensor, "partition": part, "valid_minutes": n,
                          "contiguous_runs": runs, "anchors": len(f),
                          "eligible_anchors": int((f.eligible_context_count>0).sum()) if len(f) else 0,
                          "positive_anchors": int((f.positive_context_count>0).sum()) if len(f) else 0,
                          "contexts": int(f.eligible_context_count.sum()) if len(f) else 0,
                          "positive_contexts": int(f.positive_context_count.sum()) if len(f) else 0}
                report["series"].append(counts)
                if len(f):
                    pieces.append(f)
            if not pieces:
                continue
            frame = pd.concat(pieces, ignore_index=True)
            path = output/f"{sensor}_{part}.csv"
            frame.to_csv(path, index=False)
            report["files"][path.name] = {
                "sensor": sensor, "partition": part,
                "anchors": len(frame), "eligible_anchors": int((frame.eligible_context_count>0).sum()),
                "positive_anchors": int((frame.positive_context_count>0).sum()),
                "contexts": int(frame.eligible_context_count.sum()),
                "positive_contexts": int(frame.positive_context_count.sum()),
                "sha256": sha256(path)}
            print(path.name, report["files"][path.name], flush=True)
    (output/"label_manifest.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master", type=Path, required=True)
    p.add_argument("--unification-manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    build(a.master, a.unification_manifest, a.output_dir)


if __name__ == "__main__":
    main()
