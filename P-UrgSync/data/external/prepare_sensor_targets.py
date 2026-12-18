"""P-UrgSync V3 candidate: independent pH and temperature predictive windows.

Reuses raw IoTPond data and V2's fixed temporal split cutoffs. This redesign
is exploratory: a fresh independent holdout is required for confirmation.
No source changes, noise injection, imputation or training.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_dataset import SENSORS, normalize, parse_clock, timestamp_column
from prepare_predictive_dataset import CORE, validate_inputs, sha256
from audit_external_sources import BOUNDS, BROAD, LOOKBACK, HORIZON, MAX_GAP, range_state
import re


def load(path):
    raw=pd.read_csv(path,dtype=str,encoding="utf-8-sig",index_col=False,low_memory=False)
    clock,explicit=parse_clock(raw[timestamp_column(raw)])
    f=pd.DataFrame({"timestamp":clock,"pond":path.stem.lower()})
    for s in CORE:
        cols=[c for c in raw.columns if re.match(SENSORS[s],normalize(str(c)))]
        if len(cols)>1 or (s in BOUNDS and not cols): raise ValueError(f"{path.name}: missing or ambiguous {s}")
        f[s]=pd.to_numeric(raw[cols[0]],errors="coerce") if cols else np.nan
    f=f.replace([np.inf,-np.inf],np.nan).loc[explicit].copy()
    # Invalidate conflicts separately for each sensor. Identical repeat readings
    # may collapse; conflicting values must never be averaged.
    grp=f.groupby("timestamp",sort=False)
    for s in BOUNDS:
        conflict=grp[s].transform("nunique",dropna=False)>1
        f[s+"_valid"]=f[s].between(*BROAD[s])&~conflict
    f=f.sort_values("timestamp",kind="stable").drop_duplicates("timestamp")
    return f


def dedup_cross(frame):
    # Conservative exact raw fingerprint across the four original sensors.
    # Mark copies invalid for both tasks, preserving their place as gap breaks.
    keys=["timestamp",*CORE]
    complete=frame[list(CORE)].notna().all(axis=1)
    idx=frame.loc[complete].sort_values("pond",kind="stable").index
    dup=idx[frame.loc[idx].duplicated(keys,keep="first")]
    frame.loc[dup,[s+"_valid" for s in BOUNDS]]=False
    return frame.loc[dup].groupby("pond").size().to_dict()


def build_segment(t, x, bounds):
    """Seconds from UTC epoch; return anchor, history start, coverage, onset."""
    n=len(t)
    if n<3 or t[-1]-t[0]<LOOKBACK+HORIZON:
        return tuple(np.array([],dtype=int) for _ in range(4))
    d=range_state(x,bounds)
    on=np.flatnonzero((d[1:-1]!=0)&(d[:-2]==0)&(d[1:-1]==d[2:]))+1
    i=np.arange(n)
    l=np.searchsorted(t,t-LOOKBACK,side="left")
    c=np.searchsorted(t,t+HORIZON,side="left")
    e=np.searchsorted(t,t+HORIZON,side="right")-1
    ok=(t>=t[0]+LOOKBACK)&(c<n)&(i-l+1>=3)&(t[l]-(t-LOOKBACK)<=MAX_GAP)&(e>i)&(d==0)
    a=i[ok]
    onset=np.full(len(a),-1,dtype=int)
    if len(on) and len(a):
        j=np.searchsorted(on,a,side="right"); safe=np.minimum(j,len(on)-1)
        hit=(j<len(on))&(on[safe]+1<=e[a]);onset[hit]=on[safe[hit]]
    return a,l[a],c[a],onset


def features(x,t,a,l):
    ps=np.r_[0.,np.cumsum(x)]; ps2=np.r_[0.,np.cumsum(x*x)]
    size=a-l+1; mean=(ps[a+1]-ps[l])/size
    std=np.sqrt(np.maximum(0.,(ps2[a+1]-ps2[l])/size-mean*mean))
    return x[a],mean,std,(x[a]-x[l])*60/(t[a]-t[l])


def prepare(frame,sensor,cutoffs):
    f=frame.sort_values(["pond","timestamp"],kind="stable").copy()
    c1,c2=cutoffs
    f["split"]=np.select([f.timestamp<c1,f.timestamp<c2],["train","validation"],default="test")
    v=f[sensor+"_valid"]
    start=(f.pond.ne(f.pond.shift())|f["split"].ne(f["split"].shift())|
           (f.timestamp.diff().dt.total_seconds()>MAX_GAP)|~v|~v.shift(fill_value=False))
    f["segment"]=start.cumsum()
    f=f.loc[v]
    rows=[]
    for seg,g in f.groupby("segment",sort=False):
        if len(g)<3:continue
        t=g.timestamp.astype("int64").to_numpy()/1e9
        x=g[sensor].to_numpy(dtype=float)
        a,l,c,onset=build_segment(t,x,BOUNDS[sensor])
        if not len(a):continue
        pos=onset>=0
        stamps=g.timestamp.reset_index(drop=True)
        event=np.full(len(a),"",dtype=object); lead=np.full(len(a),np.nan)
        event[pos]=[f"{g.pond.iloc[0]}:{stamps.iloc[j].isoformat()}:{sensor}" for j in onset[pos]]
        lead[pos]=t[onset[pos]]-t[a[pos]]
        vals=features(x,t,a,l)
        rows.append(pd.DataFrame({"pond":g.pond.iloc[0],"segment":int(seg),"split":g["split"].iloc[0],
                      "timestamp_utc":stamps.iloc[a].array,"history_start_utc":stamps.iloc[l].array,
                      "horizon_end_utc":(stamps.iloc[a]+pd.Timedelta(seconds=HORIZON)).array,
                      "coverage_end_utc":stamps.iloc[c].array,"label":pos.astype(int),
                      "future_event_id":event,"lead_time_s":lead,
                      **{f"{sensor}_{name}":val for name,val in zip(("last","mean","std","delta_per_min"),vals)}}))
    columns=["pond","segment","split","timestamp_utc","history_start_utc","horizon_end_utc","coverage_end_utc",
             "label","future_event_id","lead_time_s",*[f"{sensor}_{n}" for n in ("last","mean","std","delta_per_min")]]
    out=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=columns)
    # Cut points are frozen, and *nominal* history and actual coverage must
    # be wholly inside their split even if measurements are irregular.
    for name,left,right in (("train",None,c1),("validation",c1,c2),("test",c2,None)):
        d=out[out["split"]==name]
        if len(d) and left is not None and (d.timestamp_utc-pd.Timedelta(seconds=LOOKBACK)<left).any():
            raise AssertionError("history overlap")
        if len(d) and right is not None and (d.coverage_end_utc>=right).any():
            raise AssertionError("coverage overlap")
    if not out.empty and (out[out.label.eq(1)].groupby("future_event_id")["split"].nunique()>1).any():
        raise AssertionError("event overlap")
    return out


def counts(d):
    return {"rows":len(d),"positive":int(d.label.eq(1).sum()),"negative":int(d.label.eq(0).sum()),
            "distinct_positive_events":int(d.loc[d.label.eq(1),"future_event_id"].nunique())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir",type=Path,required=True)
    p.add_argument("--audit-report",type=Path)
    p.add_argument("--v2-manifest",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    files=sorted(f for f in a.input_dir.rglob("*.csv") if re.fullmatch(r"iotpond\d+",f.stem,re.I))
    if not files:raise ValueError("No IoTPond files")
    validate_inputs(files,a.audit_report,a.pilot)
    report=json.loads(a.v2_manifest.read_text(encoding="utf-8"))
    cuts=[pd.Timestamp(s) for s in report["split_cutoffs_utc"]]
    if len(cuts)!=2 or not cuts[0]<cuts[1]:raise ValueError("Invalid frozen V2 cutoffs")
    f=pd.concat([load(p) for p in files],ignore_index=True)
    duplicates=dedup_cross(f)
    result={"scope":"pilot_only" if a.pilot else "full_source_exploratory",
            "source":{p.name:sha256(p) for p in files},"v2_cutoffs_utc":[t.isoformat() for t in cuts],
            "bounds":BOUNDS,"lookback_s":LOOKBACK,"horizon_s":HORIZON,"max_gap_s":MAX_GAP,
            "duplicate_fingerprints_invalidated":duplicates,
            "targets":{},"notes":["Independent sensor targets, no requirement for other sensor to be in range.",
                                 "Labels are two consecutive same-direction future threshold violations, witnessed after normal state.",
                                 "No test optimization. V2 test already reviewed; separate untouched data required for confirmation.",
                                 "No synthetic data. Unknown measurement calibration is not resolved by this method."]}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for sensor in BOUNDS:
        d=prepare(f,sensor,cuts)
        path=a.output_dir/f"{sensor}_predictive_candidate_v3.csv"
        d.to_csv(path,index=False,lineterminator="\n")
        result["targets"][sensor]={"sha256":sha256(path),"partitions":{s:counts(d[d["split"]==s]) for s in ("train","validation","test")},
                 "per_pond_split":[{"pond":pond,"split":s,**counts(g)} for (pond,s),g in d.groupby(["pond","split"])]}
    (a.output_dir/"sensor_target_audit_v3.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result["targets"],indent=2))

if __name__=="__main__":main()
