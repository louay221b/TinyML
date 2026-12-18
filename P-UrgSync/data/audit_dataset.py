"""Read-only quality audit for IoTPond files. No imputation, relabeling or unit conversion."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SENSORS = {
    "temperature": r"^temperature",
    "ph": r"^ph$",
    "oxygen": r"^(dissolved|disolved)oxygen",
    "turbidity": r"^turbidity",
    "ammonia": r"^ammonia",
    "nitrate": r"^nitrate",
}
REQUIRED = ["temperature", "ph", "oxygen", "turbidity"]
ISO_CLOCK = r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}"
ZONE = r"(?:Z|[+-]\d{2}:?\d{2}|\s(?:CET|UTC|GMT))$"


def normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def timestamp_column(frame: pd.DataFrame) -> str:
    for c in frame.columns:
        if normalize(c) in {"createdat", "timestamp", "datetime"}:
            return c
    # IoTPond8 puts its full timestamp in the unnamed first column.
    return str(frame.columns[0])


def parse_clock(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse only unambiguous ISO timestamps that include seconds.
    Date-only rows and other formats are NOT assigned a fake midnight.
    Naive timestamps are retained for within-pond diagnostics but excluded
    from UTC-based inter-pond comparison.
    """
    raw = series.fillna("").str.strip()
    precise = raw.str.match(ISO_CLOCK)
    explicit = raw.str.contains(ZONE, regex=True) & precise
    values = raw.where(precise).str.replace(r"\sCET$", "+01:00", regex=True)
    values = values.str.replace(r"\s(?:UTC|GMT)$", "+00:00", regex=True)
    parsed = pd.to_datetime(values, format="mixed", utc=True, errors="coerce")
    return parsed, explicit & parsed.notna()


def number_stats(values: pd.Series) -> dict:
    finite = values.replace([np.inf, -np.inf], np.nan).dropna()
    quantiles = finite.quantile([0, .01, .5, .99, 1]) if len(finite) else None
    return {
        "finite": int(len(finite)),
        "missing_or_nonfinite": int(len(values) - len(finite)),
        "quantiles_raw": ({k: float(v) for k, v in zip(
            ["min", "p01", "median", "p99", "max"], quantiles
        )} if quantiles is not None else None),
        "distinct_finite": int(finite.nunique()),
    }


def audit_file(path: Path, partial: bool = False) -> tuple[dict, pd.DataFrame]:
    df = pd.read_csv(path, dtype=str, index_col=False, low_memory=False,
                     encoding="utf-8-sig")
    cols = {}
    for key, pattern in SENSORS.items():
        candidates = [str(c) for c in df.columns if re.match(pattern, normalize(str(c)))]
        if len(candidates) > 1:
            raise ValueError(f"{path.name}: ambiguous {key} headers: {candidates}")
        if candidates:
            cols[key] = candidates[0]
    ts_col = timestamp_column(df)
    timestamp, explicit = parse_clock(df[ts_col])
    values = pd.DataFrame(index=df.index)
    for key in SENSORS:
        values[key] = (pd.to_numeric(df[cols[key]], errors="coerce")
                       if key in cols else np.nan)
    finite = values.replace([np.inf, -np.inf], np.nan)
    complete = finite[REQUIRED].notna().all(axis=1)
    t = finite["temperature"]
    p = finite["ph"]
    o = finite["oxygen"]
    v = finite["turbidity"]
    flags = {
        "temperature_outside_0_50_raw": (t < 0) | (t > 50),
        "ph_outside_0_14_raw": (p < 0) | (p > 14),
        "oxygen_negative_raw": o < 0,
        "oxygen_above_20_raw_unit_unverified": o > 20,
        "turbidity_negative_raw": v < 0,
    }
    broad_ok = complete.copy()
    for key, flag in flags.items():
        if key != "oxygen_above_20_raw_unit_unverified":
            broad_ok &= ~flag
    usable_time = timestamp.notna()
    unique_ts = timestamp.dropna().drop_duplicates().sort_values()
    dt = unique_ts.diff().dt.total_seconds().dropna()
    median = float(dt.median()) if len(dt) else None
    valid = pd.DataFrame({"timestamp": timestamp, **{k: finite[k] for k in REQUIRED}})
    valid["pond"] = path.stem.lower()
    # Full timestamp + exact four raw sensor values; not an inference of independence.
    cross = valid.loc[explicit & complete].drop_duplicates()
    row = {
        "file": path.name,
        "scope": "sample_only" if partial else "full_file",
        "sha256_read_bytes": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": int(len(df)),
        "timestamp_header": ts_col,
        "headers": cols,
        "missing_core_columns": sorted(set(REQUIRED) - set(cols)),
        "precise_timestamp_rows": int(usable_time.sum()),
        "unusable_timestamp_rows": int((~usable_time).sum()),
        "explicit_timezone_rows": int(explicit.sum()),
        "duplicate_precise_timestamp_rows_beyond_first": int(usable_time.sum() - len(unique_ts)),
        "timestamp_min": unique_ts.iloc[0].isoformat() if len(unique_ts) else None,
        "timestamp_max": unique_ts.iloc[-1].isoformat() if len(unique_ts) else None,
        "median_interval_s": median,
        "p90_interval_s": float(dt.quantile(.9)) if len(dt) else None,
        "max_interval_s": float(dt.max()) if len(dt) else None,
        "gaps_over_three_median_intervals": int((dt > 3 * median).sum()) if median else None,
        "complete_core_sensor_rows": int(complete.sum()),
        "precise_complete_core_rows": int((complete & usable_time).sum()),
        "precise_broad_plausible_core_rows": int((broad_ok & usable_time).sum()),
        "raw_flags": {k: int(v.sum()) for k, v in flags.items()},
        "sensor_stats": {k: number_stats(values[k]) for k in SENSORS},
    }
    return row, cross


def cross_pond_matches(frames: list[pd.DataFrame]) -> list[dict]:
    if not frames:
        return []
    combined = pd.concat(frames, ignore_index=True)
    keys = ["timestamp", *REQUIRED]
    dup = combined[combined.duplicated(keys, keep=False)]
    counts: Counter = Counter()
    for _, group in dup.groupby(keys, sort=False):
        for pair in itertools.combinations(sorted(group["pond"].unique()), 2):
            counts[pair] += 1
    return [{"pond_a": a, "pond_b": b, "exact_shared_timestamp_sensor_tuples": n}
            for (a, b), n in counts.most_common()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sampled-subdir", default=None,
                        help="Mark files under this relative subdirectory as partial samples.")
    args = parser.parse_args()
    files = sorted(p for p in args.input_dir.rglob("*.csv")
                   if re.fullmatch(r"iotpond\d+", p.stem, re.I))
    if not files:
        parser.error("No IoTPond*.csv files found.")
    rows, frames = [], []
    for path in files:
        partial = (args.sampled_subdir is not None and
                   args.sampled_subdir in path.relative_to(args.input_dir).parts[:-1])
        row, frame = audit_file(path, partial)
        rows.append(row)
        frames.append(frame)
        print(f"{path.name:16} {row['scope']:11} {row['rows']:8,d} rows; "
              f"{row['precise_timestamp_rows']:8,d} precise timestamps; "
              f"median interval {row['median_interval_s']} s")
    result = {
        "interpretation": (
            "Raw-data diagnostics, not biological urgency labels. Numeric units are preserved "
            "as written; broad plausibility flags are not clinical or aquaculture thresholds. "
            "Partial samples cannot establish whole-pond quality. Cross-pond matches use only "
            "explicit time zones and identical four-sensor tuples."
        ),
        "files": rows,
        "cross_pond_exact_matches": cross_pond_matches(frames),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
