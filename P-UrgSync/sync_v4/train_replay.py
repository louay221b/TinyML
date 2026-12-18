"""P-UrgSync V4 fixed-model training, validation selection and full causal packet replay."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import argparse
import hashlib
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"data/labeled"),str(ROOT/"models")]
from build_labels import BUDGETS, FEATURES, BASE, AGES, EPS, sha256
from train_compare import clipped, quantize_mlp, q_predict
PROTOCOL=Path(__file__).with_name("protocol.json")
SEED=42
LEARNED=("lr","dt","rf","nn","nn_int8")
FAMILIES=("linear",*LEARNED)
HEARTBEAT=15
HISTORY=5
SENSORS=tuple(BUDGETS)
PARTS=("train","validation","test","external_candidate")

def write_json(path,v):
    path.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def context_arrays(frame):
    """Expand only whitelisted causal features, no metadata/future leakage."""
    f=frame[BASE].to_numpy(float)
    xs=[];ys=[]
    for age in AGES:
        b=frame[f"benefit_age_{age:02d}"].to_numpy(float)
        e=frame[f"error_age_{age:02d}"].to_numpy(float)
        m=np.isfinite(b)
        if not np.array_equal(m,np.isfinite(e)):raise ValueError("bad eligibility mask")
        xs.append(np.column_stack([f[m],e[m],np.full(m.sum(),age)]))
        ys.append(b[m]>0)
    return np.concatenate(xs),np.concatenate(ys)

def input_frame(folder,manifest,sensor,part):
    name=f"{sensor}_{part}.csv"
    if name not in manifest["files"]:return None
    p=folder/name
    if sha256(p)!=manifest["files"][name]["sha256"]:raise ValueError("Label hash mismatch "+name)
    d=pd.read_csv(p)
    if len(d)!=manifest["files"][name]["anchors"] or not d.partition.eq(part).all():
        raise ValueError("Unexpected split")
    return d

def sample_train(x,y):
    pos=np.flatnonzero(y); neg=np.flatnonzero(~y)
    if not len(pos) or not len(neg):raise ValueError("Both classes required")
    n=min(len(neg),100000,max(20000,40*len(pos)))
    rng=np.random.default_rng(SEED)
    ids=np.r_[pos,rng.choice(neg,n,replace=False)];rng.shuffle(ids)
    yy=y[ids]; w=np.where(yy,len(yy)/(2*len(pos)),len(yy)/(2*n))
    return x[ids],yy,w

def fit_all(folder,manifest):
    models={};meta={}
    for sensor in SENSORS:
        d=input_frame(folder,manifest,sensor,"train")
        x,y=context_arrays(d)
        xtr,ytr,w=sample_train(x,y)
        scaler=StandardScaler().fit(xtr);z=clipped(scaler,xtr)
        lr=LogisticRegression(C=1.,max_iter=300,random_state=SEED).fit(z,ytr,sample_weight=w)
        dt=DecisionTreeClassifier(max_depth=5,min_samples_leaf=5,random_state=SEED).fit(xtr,ytr,sample_weight=w)
        rf=RandomForestClassifier(n_estimators=8,max_depth=5,min_samples_leaf=5,n_jobs=1,random_state=SEED).fit(xtr,ytr,sample_weight=w)
        nn=MLPClassifier(hidden_layer_sizes=(8,),activation="relu",solver="adam",
                         max_iter=100,early_stopping=False,tol=1e-5,n_iter_no_change=12,random_state=SEED)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            nn.fit(z,ytr,sample_weight=w)
        q=quantize_mlp(nn,z)
        models[sensor]={"scaler":scaler,"lr":lr,"dt":dt,"rf":rf,"nn":nn,"nn_int8":q}
        meta[sensor]={"available_contexts":len(y),"available_positive":int(y.sum()),
                      "sampled_contexts":len(ytr),"sampled_positive":int(ytr.sum()),
                      "dt_nodes":int(dt.tree_.node_count),"rf_total_nodes":int(sum(t.tree_.node_count for t in rf.estimators_)),
                      "nn_parameters":int(sum(v.size for v in nn.coefs_+nn.intercepts_)),
                      "nn_int8_weight_bytes":int(sum(v.size for v in nn.coefs_)),
                      "nn_int32_bias_bytes":int(4*sum(v.size for v in nn.intercepts_)),
                      "nn_iterations":int(nn.n_iter_),"nn_convergence_warning":any(issubclass(v.category,ConvergenceWarning) for v in caught)}
        print("fitted",sensor,meta[sensor],flush=True)
    return models,meta

def scores(x,model,budget):
    cur=x[:,0];old=cur-x[:,4]
    future=cur[:,None]+np.arange(1,6)[None,:]*x[:,3,None]
    linear=((np.abs(future-old[:,None])>budget+EPS).sum(1)-
            (np.abs(future-cur[:,None])>budget+EPS).sum(1))/5
    z=clipped(model["scaler"],x)
    return {"linear":linear,"lr":model["lr"].predict_proba(z)[:,1],
            "dt":model["dt"].predict_proba(x)[:,1],"rf":model["rf"].predict_proba(x)[:,1],
            "nn":model["nn"].predict_proba(z)[:,1],"nn_int8":q_predict(z,model["nn_int8"])}

def context_metrics(folder,manifest,models,part,thresholds):
    out={}
    for s,model in models.items():
        d=input_frame(folder,manifest,s,part)
        if d is None:continue
        x,y=context_arrays(d);n=len(y);p=int(y.sum())
        vals={k:[] for k in FAMILIES}
        for start in range(0,n,100000):
            z=scores(x[start:start+100000],model,BUDGETS[s])
            for k,v in z.items():vals[k].append(v)
        record={"contexts":n,"positive":p,"prevalence":p/n,"models":{}}
        for k,v in vals.items():
            v=np.concatenate(v);pred=v>=thresholds[k]
            tp=int((pred&y).sum());fp=int((pred&~y).sum())
            record["models"][k]={"average_precision":float(average_precision_score(y,v)) if p else None,
                "precision":tp/(tp+fp) if tp+fp else None,"recall":tp/p if p else None,
                "false_positive_rate":fp/(n-p) if n>p else None}
        out[s]=record
    return out

@dataclass
class Trace:
    source:str
    series:str
    site:str
    sensors:tuple
    time:np.ndarray
    x:np.ndarray
    reset:np.ndarray

def config(source,series):
    if source=="aquasmart":return SENSORS[:2]
    if source=="oman":return SENSORS
    if source=="ku_mwq":return SENSORS[:1] if series=="ku_60cm" else SENSORS[:2]
    raise ValueError("Unknown source")

def load_traces(master,manifest):
    if sha256(master)!=manifest["master_sha256"]:raise ValueError("Master hash mismatch with V4 labels")
    cols=["source","series_id","site_group","timestamp","partition","periodic_1min_candidate","cadence_s",*SENSORS,*[s+"_status" for s in SENSORS]]
    d=pd.read_csv(master,usecols=cols,parse_dates=["timestamp"])
    d=d.loc[d.periodic_1min_candidate.eq(True)&d.cadence_s.eq(60)&d.partition.isin(PARTS)]
    result={p:[] for p in PARTS};coverage=[]
    for (part,source,series,site),g in d.groupby(["partition","source","series_id","site_group"]):
        sensors=config(source,series)
        valid=g[list(sensors)].notna().all(axis=1)
        for s in sensors:valid &= g[s+"_status"].eq("valid")
        a=g.loc[valid].sort_values("timestamp")
        coverage.append({"partition":part,"source":source,"series":series,"available_candidate_rows":len(g),
                         "complete_configuration_rows":len(a),"channels":list(sensors)})
        if not len(a):continue
        assert not a.timestamp.duplicated().any()
        time=a.timestamp.to_numpy(dtype="datetime64[ns]")
        reset=np.r_[True,np.diff(time)!=np.timedelta64(60,"s")]
        result[part].append(Trace(source,series,site,sensors,time,a[list(sensors)].to_numpy(float),reset))
    return result,coverage

def prepare(tr,models):
    """Score causal states, including end-of-run rows excluded from supervised labels."""
    n=len(tr.x);x=tr.x
    budget=np.array([BUDGETS[s] for s in tr.sensors])
    idx=np.arange(n);start=np.maximum.accumulate(np.where(tr.reset,idx,0));length=idx-start
    guard=np.zeros((n,HEARTBEAT+1),bool)
    tables={k:np.full((n,HEARTBEAT+1),-np.inf,dtype=np.float32) for k in FAMILIES}
    histidx=idx[length>=HISTORY]
    base=np.zeros((n,len(tr.sensors),4))
    if len(histidx):
        h=x[histidx[:,None]-np.arange(HISTORY,-1,-1)]
        base[histidx]=np.stack([h[:,-1,:],h.mean(axis=1),h.std(axis=1),(h[:,-1,:]-h[:,0,:])/HISTORY],axis=-1)
    for age in range(1,HEARTBEAT+1):
        t=idx[length>=age]
        err=x[t]-x[t-age]
        violation=(np.abs(err)>budget+EPS).any(axis=1)
        guard[t,age]=violation
        if age==HEARTBEAT:continue
        keep=(length[t]>=HISTORY)&~violation
        t=t[keep];err=err[keep]
        if not len(t):continue
        for j,s in enumerate(tr.sensors):
            f=np.column_stack([base[t,j],err[:,j],np.full(len(t),age)])
            v=scores(f,models[s],BUDGETS[s])
            for k,z in v.items():tables[k][t,age]=np.maximum(tables[k][t,age],z)
    return guard,tables

def policy(kind,threshold=None,period=None):
    return {"kind":kind,"threshold":threshold,"period":period}

def replay_one(tr,guard,tables,pol,detail=False):
    """One joint packet refreshes this trace's available configured channels."""
    n=len(tr.x);last=0
    ages=np.zeros(n,dtype=np.int16);actions=np.zeros(n,dtype=np.int8)
    code=pol["kind"];predictor=tables.get(code);period=pol["period"];threshold=pol["threshold"]
    # 1 reset,2 guard,3 heartbeat,4 periodic,5 prediction
    for t in range(n):
        if tr.reset[t]:
            last=t;actions[t]=1;continue
        age=t-last;ages[t]=age
        if code=="periodic":
            if age>=period:actions[t]=4;last=t
        else:
            if guard[t,age]:actions[t]=2;last=t
            elif age>=HEARTBEAT:actions[t]=3;last=t
            elif period is not None and age>=period:actions[t]=4;last=t
            elif predictor is not None and predictor[t,age]>=threshold:actions[t]=5;last=t
    t=np.arange(n);pre=np.abs(tr.x-tr.x[t-ages])
    post=pre.copy();post[actions>0]=0.
    m=~tr.reset
    budget=np.array([BUDGETS[s] for s in tr.sensors])
    pre=pre[m];post=post[m]
    v=pre>budget+EPS;w=post>budget+EPS
    out={"rows":n,"decisions":int(m.sum()),"packets":int((actions>0).sum()),"reset_packets":int(tr.reset.sum()),
         "guard_packets":int((actions==2).sum()),"heartbeat_packets":int((actions==3).sum()),
         "periodic_packets":int((actions==4).sum()),"predictive_packets":int((actions==5).sum()),
         "pre_violations":int(v.any(1).sum()),"post_violations":int(w.any(1).sum()),
         "sensors":{s:{"decisions":int(m.sum()),"pre_violations":int(v[:,j].sum()),"post_violations":int(w[:,j].sum()),
                       "pre_abs_sum":float(pre[:,j].sum()),"post_abs_sum":float(post[:,j].sum())} for j,s in enumerate(tr.sensors)}}
    if code!="periodic" and out["post_violations"]:raise AssertionError("Hard guard failed")
    return out

def aggregate(records):
    if not records:raise ValueError("Empty trace group")
    keys=[k for k in records[0] if k!="sensors"]
    out={k:sum(r[k] for r in records) for k in keys}
    out["packet_rate"]=out["packets"]/out["rows"]
    out["reduction_vs_full"]=1-out["packet_rate"]
    out["pre_violation_rate"]=out["pre_violations"]/out["decisions"] if out["decisions"] else None
    out["post_violation_rate"]=out["post_violations"]/out["decisions"] if out["decisions"] else None
    out["sensors"]={}
    for s in SENSORS:
        r=[a["sensors"][s] for a in records if s in a["sensors"]]
        if not r:continue
        k={v:sum(x[v] for x in r) for v in r[0]}
        for v in ("pre","post"):
            k[v+"_mae"]=k[v+"_abs_sum"]/k["decisions"] if k["decisions"] else None
            k[v+"_violation_rate"]=k[v+"_violations"]/k["decisions"] if k["decisions"] else None
        out["sensors"][s]=k
    return out

def prepared_traces(traces,models):
    arr=[]
    for t in traces:
        g,p=prepare(t,models);arr.append((t,g,p))
    return arr

def replay_all(prepared,pol,detail=False):
    records=[]
    for t,g,p in prepared:
        r=replay_one(t,g,p,pol);records.append((t,r))
    result={"all":aggregate([r for t,r in records]),
            "sources":{s:aggregate([r for t,r in records if t.source==s]) for s in sorted({t.source for t,r in records})}}
    if detail:result["series"]={t.series:{**r,"source":t.source,"site":t.site} for t,r in records}
    return result

def selection(prepared,protocol):
    base=replay_all(prepared,policy("reactive"))
    caps={s:r["packets"]*1.10 for s,r in base["sources"].items()}
    options={"reactive":[policy("reactive")],
             "guarded_periodic":[policy("guarded_periodic",period=p) for p in protocol["periodic_baselines_min"]]+[policy("guarded_periodic")]}
    for k in FAMILIES:
        opts=protocol["linear_thresholds"] if k=="linear" else protocol["thresholds"]
        options[k]=[policy(k,threshold=t) for t in opts]
    search={};chosen={}
    for name,opts in options.items():
        results=[]
        for p in opts:
            m=replay_all(prepared,p)
            feasible=all(r["packets"]<=caps[s]+EPS for s,r in m["sources"].items())
            results.append({"policy":p,"metrics":m,"within_cap_each_source":feasible})
        feasible=[r for r in results if r["within_cap_each_source"]]
        assert feasible
        chosen[name]=min(feasible,key=lambda r:(r["metrics"]["all"]["pre_violations"],r["metrics"]["all"]["packets"],
                                               -(r["policy"]["threshold"] or 0),-(r["policy"]["period"] or 99)))
        search[name]=results
        x=chosen[name];print("selected",name,x["policy"],x["metrics"]["all"]["packets"],x["metrics"]["all"]["pre_violations"],flush=True)
    key=lambda k:(chosen[k]["metrics"]["all"]["pre_violations"],chosen[k]["metrics"]["all"]["packets"],list(options).index(k))
    best_learned=min(LEARNED,key=key);best_overall=min(chosen,key=key)
    return {"per_source_validation_packet_caps":caps,"selected":chosen,"candidates":search,
            "best_learned_validation":best_learned,"best_overall_validation":best_overall}

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("master","labels","output-dir"):a.add_argument("--"+n,type=Path,required=True)
    a=a.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    proto=json.loads(PROTOCOL.read_text());manifest=json.loads((a.labels/"label_manifest.json").read_text())
    assert proto["budgets"]==BUDGETS and manifest["budgets"]==BUDGETS and manifest["model_features"]==list(FEATURES)
    traces,coverage=load_traces(a.master,manifest)
    models,meta=fit_all(a.labels,manifest)
    # Persist the fitted estimators and frozen validation selection before test scoring.
    joblib.dump(models,a.output_dir/"models.joblib",compress=3)
    int8={s:{"feature_order":list(FEATURES),"scaler_mean":m["scaler"].mean_.tolist(),"scaler_scale":m["scaler"].scale_.tolist(),
             "layers":m["nn_int8"]} for s,m in models.items()}
    write_json(a.output_dir/"nn_int8_reference.json",int8)
    print("Preparing validation",flush=True)
    val=prepared_traces(traces["validation"],models)
    chosen=selection(val,proto)
    write_json(a.output_dir/"validation_selection.json",chosen)
    thresholds={k:chosen["selected"][k]["policy"]["threshold"] for k in FAMILIES}
    policies={k:v["policy"] for k,v in chosen["selected"].items()}
    policies["full"]=policy("periodic",period=1)
    policies.update({f"periodic_{p}":policy("periodic",period=p) for p in proto["periodic_baselines_min"]})
    report={"protocol_sha256":sha256(PROTOCOL),"master_sha256":manifest["master_sha256"],
            "label_manifest_sha256":sha256(a.labels/"label_manifest.json"),"software":{"sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__},
            "training":meta,"coverage":coverage,"best_learned_validation":chosen["best_learned_validation"],
            "best_overall_validation":chosen["best_overall_validation"],"policies":policies,"replays":{},"context_metrics":{}}
    for part in ("validation","test","external_candidate"):
        print("Replay",part,flush=True)
        prepared=val if part=="validation" else prepared_traces(traces[part],models)
        report["replays"][part]={k:replay_all(prepared,p,detail=True) for k,p in policies.items()}
        if part=="validation":del val
        del prepared
        print("Context metrics",part,flush=True)
        report["context_metrics"][part]=context_metrics(a.labels,manifest,models,part,thresholds)
        write_json(a.output_dir/"replay_report.json",report)
        for k,r in report["replays"][part].items():
            print(part,k,r["all"]["packets"],r["all"]["pre_violations"],flush=True)
    print("complete",flush=True)

if __name__=="__main__":main()
