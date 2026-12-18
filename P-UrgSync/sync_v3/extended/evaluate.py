"""V3.1: matched validation traffic ceilings, quality features, ablation,
tolerance sensitivity and separate test-only measurement perturbations."""
from __future__ import annotations
import sys
import argparse
import hashlib
import json
import zipfile
import warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import replay as r
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from audit_tilapia_sources import read_oman,clean_timestamps,minute_view
from train_compare import clipped,quantize_mlp,q_predict

BASE=np.array([.5,.2,.75])
CEILINGS=(0.,.05,.10,.20)
THRESHOLDS=tuple(np.arange(1,20)/20)+(1.01,)
LINEAR=tuple(np.arange(1,6)/5)+(1.01,)
RATIOS=(.5,.6,.7,.8,.85,.9,.95,1.,1.01)
SCALES=(.5,1.,2.)
SEEDS=(11,22,33)
GUARD={"guard":True,"period":None,"predictor":None}
QUALITY_FEATURES=("readings","mad","range")

def summarize_minutes(d):
    b,rows=minute_view(clean_timestamps(d))
    g=rows.groupby("end",sort=True)
    for s in r.SENSORS:
        med=rows["end"].map(b[s])
        b[s+"_mad"]=(rows[s]-med).abs().groupby(rows.end).median()
        b[s+"_range"]=g[s].max()-g[s].min()
    valid=b[[s+"_valid" for s in r.SENSORS]].all(axis=1)
    return b.loc[valid].copy()

def load(archive,audit):
    original,source=r.load_traces(archive,audit)
    with zipfile.ZipFile(archive) as z:
        a,_=read_oman(z,"/data/raw/offline/raw_readings.csv")
        b,_=read_oman(z,"/data/raw/live/raw_readings_new.csv")
    a=summarize_minutes(a[a.time<r.OFFLINE_END]);b=summarize_minutes(b)
    frames={"train":a,"validation":b.loc[b.index<=r.CUTOFF],"test":b.loc[b.index>r.CUTOFF]}
    quality={}
    for k,d in frames.items():
        tr=original[k]
        if not d.index.equals(tr.time) or not np.array_equal(d[list(r.SENSORS)].to_numpy(),tr.x):
            raise AssertionError("Quality sidecar must match V3 exactly")
        quality[k]=np.stack([np.column_stack([d.readings,d[s+"_mad"],d[s+"_range"]])
                             for s in r.SENSORS],axis=1)
        if not np.isfinite(quality[k]).all() or (quality[k]<0).any():
            raise AssertionError("Bad quality features")
    return original,quality,frames,source

def augment(f,rows,q):
    return np.concatenate([f,q[rows]],axis=2)

def fit_q(f,y):
    entries=[];meta={}
    for j,s in enumerate(r.SENSORS):
        m=y[:,j]>=0;x=f[m,j];a=y[m,j]
        if not len(a):raise ValueError("No training contexts")
        if np.unique(a).size==1:
            entries.append((None,float(a[0])))
            meta[s]={"rows":len(a),"positive":int(a.sum()),"constant":float(a[0])}
            continue
        sc=StandardScaler().fit(x);xs=clipped(sc,x)
        nn=MLPClassifier(hidden_layer_sizes=(8,),activation="relu",max_iter=100,
                         batch_size=256,alpha=.001,random_state=42)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always",ConvergenceWarning)
            nn.fit(xs,a)
        entries.append((sc,quantize_mlp(nn,xs)))
        meta[s]={"rows":len(a),"positive":int(a.sum()),"weights":int(sum(p.size for p in nn.coefs_)),
                "biases":int(sum(p.size for p in nn.intercepts_)),
                "iterations":int(nn.n_iter_),
                "convergence_warning":any(issubclass(v.category,ConvergenceWarning) for v in w)}
    return entries,meta

def qscore(f,entries):
    return np.column_stack([np.full(len(f),float(q)) if sc is None else q_predict(clipped(sc,f[:,j]),q)
                            for j,(sc,q) in enumerate(entries)])

def score_contexts(tr,quality,models,qmodel=None,abl=False):
    rr,aa,f,_=r.contexts(tr,labels=False)
    scores=r.score_models(f,models)
    if qmodel is not None:
        scores["quality_int8"]=qscore(augment(f,rr,quality),qmodel)
    if abl and "nn_int8" in scores:
        z=scores["nn_int8"]
        for j,s in enumerate(r.SENSORS):
            scores["without_"+s]=z[:,[i for i in range(3) if i!=j]]
        scores["only_do"]=z[:,[2]]
    # Soft deadband uses normalized current deviation, no weights, at
    # every valid minute including warmup. Unlike predictor it needs no history.
    tables=r.score_table(len(tr.x),rr,aa,scores)
    soft=np.full((len(tr.x),r.MAX_AGE+1),-np.inf)
    for age in range(1,r.MAX_AGE):
        t=np.arange(age,len(tr.x))
        seg=np.cumsum(tr.start)
        t=t[seg[t]==seg[t-age]]
        soft[t,age]=np.max(np.abs(tr.x[t]-tr.x[t-age])/r.BUDGET,axis=1)
    tables["soft_deadband"]=soft
    return tables

def trial_policies(names):
    opts={"guard":[GUARD], "guarded_periodic":[{**GUARD,"period":p} for p in r.PERIODS]+[GUARD]}
    for name in names:
        ts=LINEAR if name=="linear" else RATIOS if name=="soft_deadband" else THRESHOLDS
        opts[name]=[{**GUARD,"predictor":name,"threshold":float(t)} for t in ts]
    return opts

def evaluate_candidates(tr,tables):
    rows={}
    for k,opts in trial_policies(tables.keys()).items():
        records=[]
        for pol in opts:
            # 1.01 means hard guard only for every predictive method,
            # including soft-deadband (which otherwise has unbounded score).
            table=None if pol.get("threshold")==1.01 else tables.get(pol["predictor"])
            m=r.replay(tr,pol,table)
            records.append({"policy":pol,"packets":m["packets"],"packet_rate":m["packet_rate"],
                            "pre_count":m["pre_any_violation_count"],"pre_rate":m["pre_any_violation_rate"],
                            "post_count":m["post_any_violation_count"]})
        rows[k]=records
    return rows

def select_at(rows, overhead):
    cap=min(1.,rows["guard"][0]["packet_rate"]*(1+overhead))
    chosen={}
    for k,records in rows.items():
        feasible=[v for v in records if v["packet_rate"]<=cap+r.EPS]
        if not feasible:raise AssertionError("No feasible fall back "+k)
        chosen[k]=min(feasible,key=lambda v:(v["pre_count"],v["packets"],-v["policy"].get("threshold",0.)))
    return {"cap":cap,"selected":chosen}

def replay_choice(tr,table,choice):
    p=choice["policy"]
    return r.replay(tr,p,None if p.get("threshold")==1.01 else table.get(p["predictor"]))

def bias_observed(tr,scenario,seed):
    rng=np.random.default_rng(seed)
    x=tr.x.copy()
    if scenario.startswith("gaussian"):
        sigma=.1 if scenario=="gaussian_0.1" else .25
        x+=rng.normal(0,1,x.shape)*r.BUDGET*sigma
    elif scenario=="step_bias_0.25":
        sign=rng.choice([-1,1],size=3)
        edges=r.segment_edges(tr)
        for a,b in zip(edges[:-1],edges[1:]):
            t=np.arange(b-a); active=(t%240)<60
            orient=np.where((t//240)%2==0,1,-1)
            x[a:b]+=active[:,None]*orient[:,None]*sign*r.BUDGET*.25
    else:raise ValueError(scenario)
    return r.Trace(tr.time,x,tr.start)

def noisy_eval(reference,observed,choice,table):
    assert reference.time.equals(observed.time) and np.array_equal(reference.start,observed.start)
    p=choice["policy"]
    score=None if p.get("threshold")==1.01 else table.get(p["predictor"])
    # Reuse V3 policy decisions on observed values. Reference not supplied to
    # the policy. Reconstruct what the receiver holds from actual noisy sends.
    m,log=r.replay(observed,p,score,detail=True)
    v=observed.x;truth=reference.x;pre=[];post=[];last=0
    for i in range(len(v)):
        if reference.start[i]:
            last=i
            continue
        pre.append(np.abs(truth[i]-v[last]))
        if log.sent.iloc[i]:last=i
        post.append(np.abs(truth[i]-v[last]))
    a=np.asarray(pre);b=np.asarray(post)
    return {"packets":m["packets"],"packet_rate":m["packet_rate"],
            "observed_pre_rate":m["pre_any_violation_rate"],
            "observed_post_rate":m["post_any_violation_rate"],
            "reference_pre_rate":float((a>r.BUDGET+r.EPS).any(axis=1).mean()),
            "reference_post_rate":float((b>r.BUDGET+r.EPS).any(axis=1).mean()),
            "reference_pre_mae":dict(zip(r.SENSORS,a.mean(axis=0).tolist())),
            "reference_post_mae":dict(zip(r.SENSORS,b.mean(axis=0).tolist()))}

def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oman",type=Path,required=True)
    p.add_argument("--audit",type=Path,default=r.ROOT/"data/external/tilapia_audit_summary.json")
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    traces,quality,frames,source=load(a.oman,a.audit)
    side={}
    for k,d in frames.items():
        cols=["readings",*r.SENSORS,*[s+"_"+f for s in r.SENSORS for f in ("mad","range")]]
        out=a.output_dir/f"{k}_quality_minutes.csv";d[cols].to_csv(out,index_label="minute_end")
        side[k]={"minutes":len(d),"sha256":hashlib.sha256(out.read_bytes()).hexdigest(),
                 "median_readings":float(d.readings.median()),
                 "median_mad":{s:float(d[s+"_mad"].median()) for s in r.SENSORS},
                 "median_range":{s:float(d[s+"_range"].median()) for s in r.SENSORS}}
    # Training and validation only. Freeze every choice before test scoring.
    selections={}; fitted={}; val_candidates={}; meta={}
    for scale in SCALES:
        r.BUDGET=BASE*scale
        rr,aa,f,y=r.contexts(traces["train"])
        qmeta=None;qmodel=None
        if scale==1:
            models,m=r.fit_models(f,y)
            qmodel,qmeta=fit_q(augment(f,rr,quality["train"]),y)
        else:
            nn,m=fit_q(f,y)
            models={"nn_int8":nn}
            # r.score_models expects fitted scaler for NN. Handle degenerate
            # target separately using qscore in alternative-tolerance helper.
        if scale==1:
            tab=score_contexts(traces["validation"],quality["validation"],models,qmodel,abl=True)
        else:
            tab=alternate_tables(traces["validation"],quality["validation"],models["nn_int8"])
        rows=evaluate_candidates(traces["validation"],tab)
        wanted=CEILINGS if scale==1 else (.10,)
        key=str(scale)
        selections[key]={str(c):select_at(rows,c) for c in wanted}
        val_candidates[key]=rows;fitted[key]=(models,qmodel)
        meta[key]={"original":m,"quality":qmeta,"labeled_contexts":int((y>=0).all(axis=1).sum()),
                   "positive_contexts":dict(zip(r.SENSORS,(y==1).sum(axis=0).tolist()))}
        print("Frozen candidate selections",key,"train context counts",meta[key]["positive_contexts"],flush=True)
    save(a.output_dir/"selection_manifest.json",{"selections":selections,"validation_candidates":val_candidates})
    clean={}
    for scale in SCALES:
        key=str(scale);r.BUDGET=BASE*scale;models,qmodel=fitted[key]
        tab=score_contexts(traces["test"],quality["test"],models,qmodel,abl=True) if scale==1 else alternate_tables(traces["test"],quality["test"],models["nn_int8"])
        clean[key]={}
        for c,selected in selections[key].items():
            clean[key][c]={"cap":selected["cap"],"methods":{k:{"validation":choice,"test":replay_choice(traces["test"],tab,choice)}
                    for k,choice in selected["selected"].items()}}
        print("Test scale",key,[(k,v["test"]["packets"],v["test"]["pre_any_violation_count"]) for k,v in clean[key]["0.1"]["methods"].items()],flush=True)
    r.BUDGET=BASE.copy()
    models,qmodel=fitted["1.0"];frozen=selections["1.0"]["0.1"]["selected"]
    names=("guard","soft_deadband","linear","nn_int8","quality_int8")
    noise={}
    for scenario in ("gaussian_0.1","gaussian_0.25","step_bias_0.25"):
        trials=[]
        for seed in SEEDS:
            observed=bias_observed(traces["test"],scenario,seed)
            tab=score_contexts(observed,quality["test"],models,qmodel)
            trials.append({"seed":seed,"methods":{k:noisy_eval(traces["test"],observed,frozen[k],tab) for k in names}})
        fields=("packet_rate","reference_pre_rate","reference_post_rate")
        noise[scenario]={"trials":trials,"mean":{k:{f:float(np.mean([v["methods"][k][f] for v in trials])) for f in fields}
                         for k in names}}
        print("Noise",scenario,noise[scenario]["mean"],flush=True)
    report={"scope":"exploratory on previously reviewed same-site test, no independent-site confirmation",
            "source":source,"base_budgets":dict(zip(r.SENSORS,BASE.tolist())),"quality_sidecar":side,
            "model_metadata":meta,"clean":clean,"noise":noise,
            "limitations":["Common validation traffic ceilings, not identical realized test packet counts.",
             "Quality features describe raw within-minute dispersion, not certified uncertainty.",
             "Ablation removes predictive channels only; hard guard and transmitted fields unchanged.",
             "New tolerance labels and violation meanings differ between scales.",
             "Stress perturbations are artificial and separate, clean observed medians are a proxy reference, not physical truth.",
             "Same-site temporal results already used for V3 exploration; no claim of independent confirmation or ESP32 measurements."]}
    save(a.output_dir/"extended_report.json",report)

def alternate_tables(tr,q,nn):
    # Use the same feature/protocol functions. Constant targets are valid
    # probabilities; only qscore handles one-class fits.
    tab=score_contexts(tr,q,{})
    rr,aa,f,_=r.contexts(tr,labels=False)
    tab.update(r.score_table(len(tr.x),rr,aa,{"nn_int8":qscore(f,nn)}))
    return tab

if __name__=="__main__":main()
