"""Audit external aquaculture traces without inventing sub-minute timestamps.

V2 operating ranges are fixed as reference excursion proxies only. This
script does not claim biological risk, create training labels, or fit models.
Minute summaries become available at the minute END. No interpolation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

BOUNDS = {"ph": (6.5, 8.2), "temperature": (25.5, 30.5)}
BROAD = {"ph": (0, 14), "temperature": (0, 50)}
LOOKBACK = HORIZON = 300
MAX_GAP = 60


def read_source(path, source):
    if source == "ku_mwq":
        d = pd.read_excel(path)
        d.columns = d.columns.str.strip()
        d = d.rename(columns={"Date and Time":"time","Temperature (°C)":"temperature","pH":"ph"})
        fmt = "%Y-%m-%d %H:%M:%S"
    elif source == "indonesia_2023":
        d = pd.read_csv(path)
        d = d.rename(columns={"created_date":"time","water_temp":"temperature","water_pH":"ph"})
        fmt = "%m/%d/%Y %H:%M"
        if d.id.duplicated().any():
            raise ValueError("Duplicate measurement IDs: source must be reviewed")
    else:
        raise ValueError(source)
    frame = d[["time","ph","temperature"]].copy()
    frame.time = pd.to_datetime(frame.time, format=fmt, errors="coerce")
    for s in BOUNDS:
        frame[s] = pd.to_numeric(frame[s], errors="coerce").replace([np.inf,-np.inf],np.nan)
    # Preserve local recorded clock; no cross-source absolute time alignment.
    return frame


def qstats(x):
    s = pd.Series(x).dropna()
    return {str(k):float(v) for k,v in s.quantile([0,.01,.5,.9,.95,.99,1]).items()} if len(s) else {}


def range_state(x, bounds):
    lo,hi=bounds
    return np.where(x<lo,-1,np.where(x>hi,1,0))


def minute_bins(frame):
    f=frame.dropna(subset=["time"]).copy()
    f["minute_end"]=f.time.dt.floor("min")+pd.Timedelta(minutes=1)
    g=f.groupby("minute_end",sort=True)
    b=g.size().rename("readings").to_frame()
    diagnostics={}
    for s in BOUNDS:
        g_s=g[s]
        b[s]=g_s.median()
        lo,hi=BROAD[s]
        valid_raw=f[s].between(lo,hi)
        strict_valid=valid_raw.groupby(f.minute_end).all().reindex(b.index)
        b[s+"_valid"]=strict_valid
        # Consensus status, not a numerical pH noise filter: all valid
        # readings in the recorded minute must agree about the reference range.
        state=pd.Series(range_state(f[s].to_numpy(),BOUNDS[s]),index=f.index)
        states=state.groupby(f.minute_end).agg(["min","max"]).reindex(b.index)
        consensus=strict_valid & (states["min"]==states["max"])
        b[s+"_consensus"]=consensus
        spread=g_s.max()-g_s.min()
        diagnostics[s]={"invalid_broad_rows":int((~valid_raw).sum()),
                        "minutes_with_invalid_reading":int((~strict_valid).sum()),
                        "minutes_with_conflicting_reference_states":int((strict_valid&~consensus).sum()),
                        "within_minute_range":qstats(spread),
                        "raw_value_quantiles":qstats(f[s]),
                        "minute_median_quantiles":qstats(b[s])}
    return b,diagnostics


def event_audit(t, values, valid, eligible, bounds):
    """Sensor-specific future onsets with 2 same-direction readings.

    Count witnessed onset only after normal state. Require coverage from
    t-300s to at least t+300s in a valid contiguous segment. Only future
    confirmations within the 300s horizon enter positive window counts.
    """
    n=len(t)
    state=range_state(values,bounds)
    start=np.ones(n,dtype=bool)
    start[1:]=(np.diff(t)>MAX_GAP)|~valid[1:]|~valid[:-1]
    edges=np.r_[np.flatnonzero(start),n]
    count={"valid_rows":int(valid.sum()),
           "eligible_normal_rows":int((valid&eligible&(state==0)).sum()),
           "observed_confirmed_onsets":0,"eligible_windows":0,
           "positive_windows":0,"predictable_distinct_onsets":0}
    for a,b in zip(edges[:-1],edges[1:]):
        if not valid[a] or b-a<3: continue
        tt,d=t[a:b],state[a:b]; nr=len(tt)
        on=np.flatnonzero((d[1:-1]!=0)&(d[:-2]==0)&(d[1:-1]==d[2:]))+1
        count["observed_confirmed_onsets"]+=int(len(on))
        idx=np.arange(nr)
        l=np.searchsorted(tt,tt-LOOKBACK,side="left")
        c=np.searchsorted(tt,tt+HORIZON,side="left")
        e=np.searchsorted(tt,tt+HORIZON,side="right")-1
        ok=(tt>=tt[0]+LOOKBACK)&(c<nr)&(idx-l+1>=3)&(tt[l]-(tt-LOOKBACK)<=MAX_GAP)&(e>idx)&(d==0)&eligible[a:b]
        aidx=idx[ok];count["eligible_windows"]+=int(len(aidx))
        if len(on) and len(aidx):
            ip=np.searchsorted(on,aidx,side="right")
            near=np.minimum(ip,len(on)-1)
            hit=(ip<len(on))&(on[near]+1<=e[aidx])
            count["positive_windows"]+=int(hit.sum())
            count["predictable_distinct_onsets"]+=int(len(np.unique(on[near[hit]])))
    return count


def audit_view(frame, t, valid_masks):
    values={s:frame[s].to_numpy(dtype=float) for s in BOUNDS}
    valid={s:np.asarray(valid_masks[s],dtype=bool) for s in BOUNDS}
    joint=valid["ph"]&valid["temperature"]
    normal={s:range_state(values[s],BOUNDS[s])==0 for s in BOUNDS}
    joint_anchor=joint&normal["ph"]&normal["temperature"]
    return {"sensor_specific":{s:event_audit(t,values[s],valid[s],valid[s],BOUNDS[s]) for s in BOUNDS},
            "joint_v2_eligibility":{s:event_audit(t,values[s],joint,joint_anchor,BOUNDS[s]) for s in BOUNDS}}


def audit(path,source):
    df=read_source(path,source)
    f=df.dropna(subset=["time"]).sort_values("time",kind="stable")
    if not len(f):raise ValueError("No parseable timestamps")
    unique=f.time.drop_duplicates()
    intervals=unique.diff().dt.total_seconds().dropna()
    b,diagnostics=minute_bins(f)
    t=b.index.astype("datetime64[ns]").astype("int64").to_numpy()/1e9
    report={"source":source,"filename":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "raw_rows":len(df),"parsed_timestamps":len(f),"distinct_recorded_timestamps":len(unique),
            "additional_rows_at_same_recorded_timestamp":len(f)-len(unique),
            "first_local_time":str(f.time.min()),"last_local_time":str(f.time.max()),
            "native_timestamp_precision":"second" if source=="ku_mwq" else "minute",
            "native_distinct_timestamp_intervals_s":qstats(intervals),
            "minute_bins":len(b),"readings_per_minute":qstats(b.readings),
            "minute_intervals_s":qstats(np.diff(t)),
            "raw_joint_reference_normal_rows":int((f.ph.between(*BOUNDS["ph"])&f.temperature.between(*BOUNDS["temperature"])).sum()),
            "diagnostics":diagnostics,
            "minute_median":audit_view(b,t,{s:b[s+"_valid"] for s in BOUNDS}),
            "minute_consensus":audit_view(b,t,{s:b[s+"_consensus"] for s in BOUNDS})}
    if source=="ku_mwq":
        if f.time.duplicated().any(): raise ValueError("Unexpected KU duplicate timestamp")
        exact_t=f.time.astype("datetime64[ns]").astype("int64").to_numpy()/1e9
        report["native_seconds"]=audit_view(f,exact_t,{s:f[s].between(*BROAD[s]) for s in BOUNDS})
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ku",required=True,type=Path)
    p.add_argument("--indonesia",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    result={"purpose":"Exploratory source suitability audit, not a final dataset or evaluation",
            "reference_bounds":BOUNDS,"history_s":LOOKBACK,"horizon_s":HORIZON,"max_gap_s":MAX_GAP,
            "persistence":2,"sources":[audit(a.ku,"ku_mwq"),audit(a.indonesia,"indonesia_2023")],
            "notes":["Reference bounds are from AquaSmart V2; not universal species-specific operating limits.",
                     "Native local clocks are not aligned across sites; minute bins timestamped at their right boundary.",
                     "Additional rows per minute are not necessarily duplicate sensor readings. No sub-minute order or times reconstructed.",
                     "Median uses all readings; any broad-invalid reading invalidates its minute for that sensor.",
                     "Consensus rejects minutes where readings disagree on reference-range status; no calibration inferred.",
                     "Sensor-specific and joint-eligibility counts are separate; don't add positive counts as if disjoint."]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for s in result["sources"]:
        print(s["source"],s["raw_rows"],"rows",s["minute_bins"],"minute bins")
        for k in ("native_seconds","minute_median","minute_consensus"):
            if k in s:
                print(k,json.dumps(s[k]))

if __name__=="__main__":main()
