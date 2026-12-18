"""Three-sensor P-UrgSync V3 counterfactual learning and temporal replay."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import argparse
import hashlib
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"data"/"external"), str(ROOT/"models")]
from audit_tilapia_sources import read_oman, clean_timestamps, minute_view, SENSORS, OFFLINE_END
from train_compare import quantize_mlp, q_predict, clipped

BUDGET = np.array([.5,.2,.75])
LOOKBACK = HORIZON = 5
MAX_AGE = 15
CUTOFF = pd.Timestamp("2026-04-05 00:00")
THRESHOLDS = (.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,1.01)
PERIODS = (2,5,10,15)
OVERHEAD = .10
FEATURES = ("current","mean","std","change_per_min","signed_dt_error","age_min")
EPS = 1e-10

@dataclass
class Trace:
    time: pd.DatetimeIndex
    x: np.ndarray
    start: np.ndarray

def as_trace(d):
    x = d[list(SENSORS)].to_numpy(float)
    t = pd.DatetimeIndex(d.index)
    start = np.ones(len(d), bool)
    if len(d)>1:
        start[1:] = np.diff(t.asi8) != 60*10**9
    return Trace(t,x,start)

def load_traces(archive, manifest):
    m = json.loads(manifest.read_text(encoding="utf-8"))["oman"]
    with zipfile.ZipFile(archive) as z:
        offline, om = read_oman(z,"/data/raw/offline/raw_readings.csv")
        live, lm = read_oman(z,"/data/raw/live/raw_readings_new.csv")
    for label, meta in (("offline",om),("live",lm)):
        if meta["sha256"] != m[label+"_file"]["sha256"]:
            raise ValueError(f"Unexpected {label} SHA-256")
    def minute(d):
        b,_ = minute_view(clean_timestamps(d))
        return b.loc[b[[s+"_valid" for s in SENSORS]].all(axis=1)]
    train = minute(offline[offline.time<OFFLINE_END])
    live = minute(live)
    parts = {"train": train,"validation":live.loc[live.index<=CUTOFF],
             "test":live.loc[live.index>CUTOFF]}
    result = {k:as_trace(v) for k,v in parts.items()}
    if any(not len(t.x) for t in result.values()):
        raise ValueError("Empty split")
    return result, {"offline":om,"live":lm}

def segment_edges(tr):
    return np.r_[np.flatnonzero(tr.start),len(tr.x)]

def exceeded(x, ref):
    return np.abs(x-ref) > BUDGET+EPS

def benefit(future,old,new):
    """Number of future error violations avoided by one refresh vs no refresh."""
    return exceeded(future,old).sum(axis=-2)-exceeded(future,new).sum(axis=-2)

def contexts(tr, labels=True):
    """Causal features for feasible last-send states, independent of future.
    Incomplete future is labelled -1; no features cross gaps or split.
    """
    rr,aa,ff,yy = [],[],[],[]
    for start,end in zip(segment_edges(tr)[:-1],segment_edges(tr)[1:]):
        x = tr.x[start:end]
        n=len(x)
        if n<=LOOKBACK: continue
        t=np.arange(LOOKBACK,n)
        hist=x[t[:,None]-np.arange(LOOKBACK,-1,-1)]
        mean=hist.mean(axis=1); std=hist.std(axis=1)
        slope=(hist[:,-1]-hist[:,0])/LOOKBACK
        for age in range(1,MAX_AGE):
            possible=t>=age
            tt=t[possible]
            if not len(tt):continue
            cur=x[tt]; old=x[tt-age]
            safe=~exceeded(cur,old).any(axis=1)
            k=np.flatnonzero(possible)[safe];tt=tt[safe]
            if not len(tt):continue
            cur=x[tt];old=x[tt-age]
            f=np.stack([cur,mean[k],std[k],slope[k],cur-old,np.full_like(cur,age)],axis=-1)
            y=np.full((len(tt),len(SENSORS)),-1,dtype=np.int8)
            complete=tt+HORIZON<n
            if labels and complete.any():
                future=x[tt[complete,None]+np.arange(1,HORIZON+1)]
                y[complete]=(benefit(future,old[complete,None],cur[complete,None])>0).astype(np.int8)
            rr.append(tt+start);aa.append(np.full(len(tt),age));ff.append(f);yy.append(y)
    if not rr: raise ValueError("No causal contexts")
    return np.concatenate(rr),np.concatenate(aa),np.concatenate(ff),np.concatenate(yy)

def metrics_context(y,score):
    m=y>=0
    out={}
    for j,s in enumerate(SENSORS):
        a=y[m[:,j],j]; b=score[m[:,j],j]
        out[s]={"rows":len(a),"positive":int(a.sum()),
                "average_precision":float(average_precision_score(a,b)) if a.sum()>0 else None}
    return out

def fit_models(f,y):
    """No validation/test input. Independently fitted sensor models."""
    out={k:[] for k in ("lr","dt","nn","nn_int8")}
    meta={}
    for j,s in enumerate(SENSORS):
        valid=y[:,j]>=0; x=f[valid,j]; a=y[valid,j]
        if len(np.unique(a))!=2: raise ValueError(f"Only one class for {s}")
        scaler=StandardScaler().fit(x); xs=clipped(scaler,x)
        lr=LogisticRegression(max_iter=300,random_state=42).fit(xs,a)
        dt=DecisionTreeClassifier(max_depth=5,min_samples_leaf=40,random_state=42).fit(x,a)
        nn=MLPClassifier(hidden_layer_sizes=(8,),activation="relu",max_iter=100,
                         batch_size=256,alpha=.001,random_state=42)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always",ConvergenceWarning)
            nn.fit(xs,a)
        q=quantize_mlp(nn,xs)
        out["lr"].append((scaler,lr))
        out["dt"].append((None,dt))
        out["nn"].append((scaler,nn))
        out["nn_int8"].append((scaler,q))
        meta[s]={"training_contexts":len(a),"positive":int(a.sum()),"tree_nodes":int(dt.tree_.node_count),
                 "nn_weights":int(sum(w.size for w in nn.coefs_)),
                 "nn_biases":int(sum(b.size for b in nn.intercepts_)),
                 "nn_iterations":int(nn.n_iter_),
                 "nn_convergence_warning":any(issubclass(v.category,ConvergenceWarning) for v in w)}
    return out,meta

def score_models(f,models):
    result={}
    cur=f[:,:,0];old=cur-f[:,:,4];slope=f[:,:,3]
    pred=cur[:,None,:]+np.arange(1,HORIZON+1)[None,:,None]*slope[:,None,:]
    result["linear"]=benefit(pred,old[:,None,:],cur[:,None,:])/HORIZON
    for kind, entries in models.items():
        scores=[]
        for j,(scaler,obj) in enumerate(entries):
            x=f[:,j]
            if scaler is not None:x=clipped(scaler,x)
            z=q_predict(x,obj) if kind=="nn_int8" else obj.predict_proba(x)[:,1]
            scores.append(z)
        result[kind]=np.column_stack(scores)
    return result

def score_table(n,r,a,scores):
    # -inf means no eligible predictor (warmup / already violates guard).
    table={}
    for name,z in scores.items():
        arr=np.full((n,MAX_AGE+1),-np.inf)
        arr[r,a]=np.max(z,axis=1)
        table[name]=arr
    return table

def replay(tr,policy,scores=None,detail=False):
    n=len(tr.x)
    sent=np.zeros(n,bool);pre=np.zeros_like(tr.x);post=np.zeros_like(tr.x)
    reason=np.full(n,"hold",dtype=object)
    last=0
    for t,cur in enumerate(tr.x):
        if tr.start[t]:
            last=t;sent[t]=True;reason[t]="reset"
            continue
        age=t-last
        pre[t]=np.abs(cur-tr.x[last])
        guard=policy["guard"] and (np.any(pre[t]>BUDGET+EPS) or age>=MAX_AGE)
        periodic=policy.get("period") is not None and age>=policy["period"]
        predictive=False
        if not guard and not periodic and scores is not None and age<MAX_AGE:
            predictive=scores[t,age]>=policy["threshold"]
        if guard or periodic or predictive:
            last=t;sent[t]=True
            reason[t]="guard" if guard else "periodic" if periodic else "predictive"
        post[t]=np.abs(cur-tr.x[last])
    mask=~tr.start; p=pre[mask];q=post[mask]
    v=p>BUDGET+EPS;w=q>BUDGET+EPS
    assert mask.any()
    result={"minutes":n,"nonreset_decisions":int(mask.sum()),"reset_packets":int(tr.start.sum()),
            "packets":int(sent.sum()),"packet_rate":float(sent.mean()),
            "packet_reduction_vs_full":float(1-sent.mean()),
            "pre_any_violation_count":int(v.any(axis=1).sum()),
            "pre_any_violation_rate":float(v.any(axis=1).mean()),
            "post_any_violation_count":int(w.any(axis=1).sum()),
            "post_any_violation_rate":float(w.any(axis=1).mean()),
            "predictive_packets":int((reason=="predictive").sum()),
            "per_sensor":{s:{"pre_mae":float(p[:,j].mean()),"post_mae":float(q[:,j].mean()),
                "pre_violation_rate":float(v[:,j].mean()),"post_violation_rate":float(w[:,j].mean()),
                "pre_p95":float(np.quantile(p[:,j],.95)),"pre_max":float(p[:,j].max())}
                for j,s in enumerate(SENSORS)}}
    if detail:
        df=pd.DataFrame({"minute_end":tr.time,"reset":tr.start,"sent":sent,"reason":reason,
                         **{s+"_pre_abs_error":pre[:,j] for j,s in enumerate(SENSORS)},
                         **{s+"_post_abs_error":post[:,j] for j,s in enumerate(SENSORS)}})
        return result,df
    return result

def policies():
    # No guard for periodic baselines, guard+heartbeat for predictive methods.
    guard={"guard":True,"period":None,"predictor":None}
    full={"guard":False,"period":1,"predictor":None}
    result={"full": [full], "reactive_guard": [guard]}
    result.update({f"periodic_{p}":[{"guard":False,"period":p,"predictor":None}] for p in PERIODS})
    result["guarded_periodic"]=[{**guard,"period":p} for p in PERIODS]+[guard]
    for name in ("linear","lr","dt","nn","nn_int8"):
        thresholds=tuple(v/HORIZON for v in range(1,HORIZON+1))+(1.01,) if name=="linear" else THRESHOLDS
        result[name]=[{**guard,"predictor":name,"threshold":t} for t in thresholds]
    return result

def select(tr,tables):
    chosen={}; candidates={}
    base=replay(tr,{"guard":True,"period":None,"predictor":None})
    cap=min(1.,base["packet_rate"]*(1+OVERHEAD))
    for family,opts in policies().items():
        records=[]
        for pol in opts:
            r=replay(tr,pol,tables.get(pol["predictor"]))
            records.append({"policy":pol,"metrics":r,"within_cap":r["packet_rate"]<=cap+EPS})
        eligible=[r for r in records if r["within_cap"]]
        # Fixed baselines do not need to satisfy cap; conditional models always
        # have an explicit no-prediction fallback.
        if len(opts)>1 and not eligible:raise AssertionError("No feasible fallback")
        v=min(eligible if len(opts)>1 else records,
              key=lambda r:(r["metrics"]["pre_any_violation_count"],r["metrics"]["packets"],
                            -r["policy"].get("threshold",0.)))
        chosen[family]=v
        candidates[family]=records
    return chosen,candidates,cap

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oman",required=True,type=Path)
    p.add_argument("--audit",type=Path,default=ROOT/"data"/"external"/"tilapia_audit_summary.json")
    p.add_argument("--output-dir",required=True,type=Path)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    tr,source=load_traces(a.oman,a.audit)
    r,age,f,y=contexts(tr["train"])
    models,meta=fit_models(f,y)
    print("Training contexts",len(f),"model metadata",meta,flush=True)
    rv,av,fv,yv=contexts(tr["validation"])
    scores=score_models(fv,models)
    val_tables=score_table(len(tr["validation"].x),rv,av,scores)
    chosen,candidates,cap=select(tr["validation"],val_tables)
    selection={"cap":cap,"selected":chosen,"validation_candidates":candidates,
               "validation_context_ap":{k:metrics_context(yv,v) for k,v in scores.items()}}
    write_json(a.output_dir/"selection_manifest.json",selection)
    joblib.dump(models,a.output_dir/"models.joblib")
    write_json(a.output_dir/"nn_int8_reference.json",{s:{"scaler_mean":sc.mean_.tolist(),
                 "scaler_scale":sc.scale_.tolist(),"layers":q} for s,(sc,q) in zip(SENSORS,models["nn_int8"])})
    print("Validation cap",cap, "selected", {k:v["policy"] for k,v in chosen.items()},flush=True)
    # Selection fixed and persisted before evaluating test.
    rt,at,ft,yt=contexts(tr["test"])
    ts=score_models(ft,models); tables=score_table(len(tr["test"].x),rt,at,ts)
    test={}
    for k,v in chosen.items():
        pol=v["policy"]
        m,d=replay(tr["test"],pol,tables.get(pol["predictor"]),detail=True)
        test[k]={"policy":pol,"validation":v["metrics"],"test":m}
        d.to_csv(a.output_dir/f"test_replay_{k}.csv",index=False)
    segments={k:{"from":str(t.time[0]),"to":str(t.time[-1]),"minutes":len(t.x),
                 "segments":int(t.start.sum())} for k,t in tr.items()}
    for k,(r0,a0,f0,y0) in {"train":(r,age,f,y),"validation":(rv,av,fv,yv),"test":(rt,at,ft,yt)}.items():
        # Operational trace and labelled counterfactual contexts have separate files.
        d=pd.DataFrame({"minute_end":tr[k].time[r0],"age_min":a0,
            **{s+"_"+n:f0[:,j,l] for j,s in enumerate(SENSORS) for l,n in enumerate(FEATURES)},
            **{s+"_refresh_benefit":y0[:,j] for j,s in enumerate(SENSORS)}})
        d=d.loc[(y0>=0).all(axis=1)]
        path=a.output_dir/f"{k}_benefit_contexts.csv";d.to_csv(path,index=False)
        segments[k]["labeled_contexts"]=len(d)
        segments[k]["context_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        segments[k]["positive_contexts"]={s:int((d[s+"_refresh_benefit"]==1).sum()) for s in SENSORS}
    report={"scope":"exploratory temporal replay on previously audited Oman data; not biological prediction",
            "sources":source,"versions":{"python":sys.version.split()[0],"pandas":pd.__version__,
               "numpy":np.__version__,"scikit_learn":sklearn.__version__},
            "budgets":dict(zip(SENSORS,BUDGET.tolist())),"history_min":LOOKBACK,"horizon_min":HORIZON,
            "max_age_min":MAX_AGE,"validation_end_local":str(CUTOFF),"relative_validation_packet_overhead_cap":OVERHEAD,
            "validation_packet_rate_cap":cap,"splits":segments,"model_metadata":meta,
            "test_context_ap":{k:metrics_context(yt,v) for k,v in ts.items()},"policies":test,
            "limitations":["Application error budgets chosen provisionally, not physiological ranges or calibration guarantees.",
               "Previously audited same-site data; no independent-site test, no tuning on test replay.",
               "Causal minute medians, missing/invalid rows split replay; gap duration not evaluated.",
               "Instant lossless full-vector messages, no energy/latency measurement; INT8 Python reference not TFLM.",
               "Counterfactual contexts overlap; their AP is not incident recall or policy performance.",
               "Reactive post-update constraint is guaranteed by simulation construction; pre-update error is sampled, not continuous."]}
    write_json(a.output_dir/"replay_report.json",report)
    print("Splits",segments,flush=True)
    for k,v in test.items():
        z=v["test"];print(k,"packets",z["packets"],"pre",z["pre_any_violation_count"],"post",z["post_any_violation_count"],flush=True)

if __name__=="__main__":
    main()
