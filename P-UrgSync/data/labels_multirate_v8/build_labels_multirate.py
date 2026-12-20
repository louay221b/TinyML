"""Build compact time-aware V8 counterfactual synchronization labels.
Only documented model features may enter X. No fitting or interpolation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

PROTOCOL=Path(__file__).with_name("protocol.json")
P=json.loads(PROTOCOL.read_text(encoding="utf-8"))
BUDGETS=P["budgets"]
L=P["lookback_s"];H=P["forecast_s"];HB=P["heartbeat_s"];EPS=P["epsilon"]
BASE=["current","mean","std","change_per_min"]
FEATURES=P["model_features"]
META=["source","site_group","series_id","source_partition","segment_id","timestamp_utc"]

def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def require(cond,message):
    if not cond: raise ValueError(message)

def max_prior_lag(t):
    return int((np.arange(len(t))-np.searchsorted(t,t-HB,side="right")).max()) if len(t) else 0

def label_run(t,x,budget,max_lag=None):
    """Single segment, seconds and one observed channel. Compact actual-lag slots."""
    t=np.asarray(t,dtype=np.int64);x=np.asarray(x,dtype=float)
    require(len(t)==len(x) and np.isfinite(x).all(),"Invalid run")
    require(len(t)==0 or (np.diff(t)>0).all(),"Non-increasing time")
    if max_lag is None: max_lag=max_prior_lag(t)
    require(max_lag>=max_prior_lag(t),"Would truncate actual ages")
    if not len(t):
        return np.array([],dtype=int),pd.DataFrame()
    i=np.flatnonzero((t-t[0]>=L)&(t[-1]-t>=H))
    a=np.searchsorted(t,t[i]-L,side="left")
    b=np.searchsorted(t,t[i]+H,side="right")
    good=(i-a>=1)&(b-i>=2)
    i,a,b=i[good],a[good],b[good]
    if not len(i): return i,pd.DataFrame()
    hist_n=i-a+1; future_n=b-i-1
    hidx=i[:,None]-np.arange(int(hist_n.max())-1,-1,-1)
    hist=np.where(hidx>=a[:,None],x[np.clip(hidx,0,len(x)-1)],np.nan)
    fidx=i[:,None]+np.arange(1,int(future_n.max())+1)
    valid=fidx<b[:,None]
    future=x[np.clip(fidx,0,len(x)-1)]
    cur=x[i]; refresh=((np.abs(future-cur[:,None])>budget+EPS)&valid).sum(axis=1)
    result={"current":cur,"mean":np.nanmean(hist,axis=1),"std":np.nanstd(hist,axis=1),
            "change_per_min":(cur-x[a])/((t[i]-t[a])/60.),
            "history_count":hist_n,"history_span_s":t[i]-t[a],
            "future_count":future_n,"refresh_violations":refresh}
    eligible=np.zeros(len(i),dtype=int); positive=eligible.copy()
    for lag in range(1,max_lag+1):
        ids=np.flatnonzero(i>=lag)
        end=i[ids];ref=end-lag
        actual_age=t[end]-t[ref]
        keep=actual_age<HB
        ids,end,ref,actual_age=ids[keep],end[keep],ref[keep],actual_age[keep]
        old=x[ref]
        path=x[end[:,None]-np.arange(lag-1,-1,-1)]
        keep=(np.abs(path-old[:,None])<=budget+EPS).all(axis=1)
        ids,old,actual_age=ids[keep],old[keep],actual_age[keep]
        age=np.full(len(i),np.nan);error=age.copy();benefit=age.copy()
        age[ids]=actual_age
        error[ids]=cur[ids]-old
        hold=((np.abs(future[ids]-old[:,None])>budget+EPS)&valid[ids]).sum(axis=1)
        benefit[ids]=hold-refresh[ids]
        eligible[ids]+=1;positive[ids]+=(benefit[ids]>0)
        result[f"age_lag_{lag:02d}_s"]=age
        result[f"error_lag_{lag:02d}"]=error
        result[f"benefit_lag_{lag:02d}"]=benefit
    result["eligible_context_count"]=eligible;result["positive_context_count"]=positive
    return i,pd.DataFrame(result)

def expand_contexts(frame):
    """Yield actual context rows. Fit only X=rows[FEATURES] and y=rows.label."""
    for col in frame.columns:
        if not col.startswith("benefit_lag_"):continue
        idx=col.split("_")[-1]
        age=f"age_lag_{idx}_s"; error=f"error_lag_{idx}"
        eligible=frame[col].notna()
        require(eligible.equals(frame[age].notna()) and eligible.equals(frame[error].notna()),"Context mask mismatch")
        out=frame.loc[eligible,META+BASE+["future_count"]].copy()
        out["signed_dt_error"]=frame.loc[eligible,error].to_numpy()
        out["age_min"]=frame.loc[eligible,age].to_numpy()/60
        out["benefit"]=frame.loc[eligible,col].to_numpy(dtype=int)
        out["benefit_fraction"]=out.benefit/out.future_count
        out["label"]=(out.benefit>0).astype("int8")
        yield out[META+FEATURES+["future_count","benefit","benefit_fraction","label"]]

def load_measurements(measurements):
    require(sha256(measurements)==P["input_measurement_sha256"],"Frozen measurement checksum mismatch")
    d=pd.read_csv(measurements)
    require(d.source_partition.value_counts().to_dict()==P["partitions"],"Partition counts changed")
    for part,source in P["sources"].items():
        require(d.loc[d.source_partition.eq(part),"source"].eq(source).all(),"Source allocation changed")
    d["_t"]=pd.to_datetime(d.timestamp_utc,format="%Y-%m-%dT%H:%M:%SZ",utc=True).dt.as_unit("s").astype("int64")
    require(not d.duplicated(["source","series_id","timestamp_utc"]).any(),"Duplicate measurement")
    require(np.isfinite(d[list(BUDGETS)]).all().all(),"Invalid measurements")
    for _,g in d.groupby("segment_id",sort=False):
        require(g.source.nunique()==g.series_id.nunique()==g.source_partition.nunique()==1,"Cross-boundary segment")
        require(g.reset_required.iloc[0] and not g.reset_required.iloc[1:].any(),"Reset mismatch")
        dt=np.diff(g._t)
        require(np.all(dt>0) and (np.all(dt==60) if g.source.iloc[0]=="oman" else np.all(dt<=186)),"Gap mismatch")
    return d

def positive_runs(f):
    p=f.positive_context_count.gt(0)
    prior=p.groupby(f.segment_id).shift(fill_value=False)
    return int((p&~prior).sum())

def build(measurements,out):
    require(not out.exists(),"Output directory exists")
    d=load_measurements(measurements)
    maxlag=max(max_prior_lag(g._t.to_numpy()) for _,g in d.groupby("segment_id",sort=False))
    out.mkdir(parents=True)
    report={"version":P["version"],"measurement_sha256":sha256(measurements),"protocol_sha256":sha256(PROTOCOL),
            "model_features":FEATURES,"slot_count":maxlag,"files":{},"input_rows":len(d)}
    for part in P["partitions"]:
        ds=d[d.source_partition.eq(part)]
        groups=list(ds.groupby("segment_id",sort=False))
        for sensor,budget in BUDGETS.items():
            pieces=[]
            for _,g in groups:
                i,f=label_run(g._t.to_numpy(),g[sensor].to_numpy(float),budget,maxlag)
                if len(i):
                    pieces.append(pd.concat([g.iloc[i][META].reset_index(drop=True),f],axis=1))
            require(bool(pieces),"No anchors for "+part)
            f=pd.concat(pieces,ignore_index=True)
            file=out/f"{sensor}_{part}.csv"
            f.to_csv(file,index=False)
            n=int(f.eligible_context_count.sum());pos=int(f.positive_context_count.sum())
            r={"sensor":sensor,"partition":part,"source":P["sources"][part],"anchors":len(f),
              "eligible_anchors":int(f.eligible_context_count.gt(0).sum()),
              "positive_anchors":int(f.positive_context_count.gt(0).sum()),
              "positive_anchor_runs":positive_runs(f),"contexts":n,"positive_contexts":pos,
              "negative_contexts":n-pos,"prevalence":pos/n if n else None,
              "segments_with_positive_anchor":int(f.loc[f.positive_context_count.gt(0),"segment_id"].nunique()),
              "history_count_min":int(f.history_count.min()),"history_count_max":int(f.history_count.max()),
              "future_count_min":int(f.future_count.min()),"future_count_max":int(f.future_count.max()),
              "sha256":sha256(file)}
            report["files"][file.name]=r
            print(part,sensor,"anchors",len(f),"contexts",n,"positive",pos,"positive anchors",r["positive_anchors"],flush=True)
    (out/"label_manifest.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurements",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();build(a.measurements,a.output_dir)
