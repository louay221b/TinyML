"""V5 signed-utility residual TinyML with causal shadow budget gate."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import argparse,json,sys,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"sync_v4"))
import train_replay as v4
from train_compare import clipped,quantize_mlp,q_predict
from build_labels import BUDGETS,BASE,AGES,EPS,sha256
SENSORS=v4.SENSORS
PROTOCOL=Path(__file__).with_name("protocol.json")
RES=("hybrid_float","hybrid_ptq","hybrid_qat")
CLASSIFIERS=("lr","dt","rf","nn","nn_int8")
FAMILIES=("linear",*CLASSIFIERS,*RES)
HEARTBEAT=15

def linear_score(x,budget):
    cur=x[:,0];old=cur-x[:,4]
    future=cur[:,None]+np.arange(1,6)[None,:]*x[:,3,None]
    return ((np.abs(future-old[:,None])>budget+EPS).sum(1)-(np.abs(future-cur[:,None])>budget+EPS).sum(1))/5.

def signed_contexts(d):
    f=d[BASE].to_numpy(float);xs=[];ys=[]
    for a in AGES:
        b=d[f"benefit_age_{a:02d}"].to_numpy(float);e=d[f"error_age_{a:02d}"].to_numpy(float)
        m=np.isfinite(b);assert np.array_equal(m,np.isfinite(e))
        xs.append(np.column_stack([f[m],e[m],np.full(m.sum(),a)]));ys.append(b[m]/5.)
    return np.concatenate(xs),np.concatenate(ys)

def sample_residual(x,target):
    info=np.flatnonzero(np.abs(target)>1e-9);zero=np.flatnonzero(np.abs(target)<=1e-9)
    rng=np.random.default_rng(42)
    nz=min(len(zero),100000,max(20000,40*len(info)))
    ids=np.r_[info,rng.choice(zero,nz,replace=False)];rng.shuffle(ids)
    yy=target[ids]
    if len(info) and nz:w=np.where(np.abs(yy)>1e-9,len(ids)/(2*len(info)),len(ids)/(2*nz))
    else:w=np.ones(len(ids))
    return x[ids],yy,w,len(info)

def export_fixed(weights,bias,layers):
    out=[]
    for w,b,l in zip(weights,bias,layers):
        a,bscale=l["input_scale"],l["weight_scale"]
        qw=np.rint(w/bscale).clip(-127,127).astype(np.int8)
        qb64=np.rint(b/(a*bscale)).astype(np.int64)
        if np.max(127*np.abs(qw.astype(np.int64)).sum(0)+np.abs(qb64))>=np.iinfo(np.int32).max:raise ValueError("int32 overflow")
        out.append({**l,"weights_int8":qw.tolist(),"bias_int32":qb64.astype(np.int32).tolist()})
    return out

def q_linear(z,layers):
    q=np.rint(z/layers[0]["input_scale"]).clip(-127,127).astype(np.int8)
    for l in layers:
        acc=q.astype(np.int32)@np.asarray(l["weights_int8"],np.int32)+np.asarray(l["bias_int32"],np.int32)
        h=acc.astype(float)*l["input_scale"]*l["weight_scale"]
        if l["output_scale"] is None:return h.ravel()
        q=np.rint(np.maximum(h,0)/l["output_scale"]).clip(0,127).astype(np.int8)
    raise AssertionError("Missing linear output")

def qat(model,z,target,weights,ptq,epochs=10):
    """Train-only STE. Freeze scales from PTQ; fake quantize forward, integer
    forward used for reporting. Simple Adam on float shadow parameters."""
    params=[model.coefs_[0].copy(),model.intercepts_[0].copy(),model.coefs_[1].copy(),model.intercepts_[1].copy()]
    m=[np.zeros_like(p) for p in params];v=[np.zeros_like(p) for p in params]
    rng=np.random.default_rng(42);step=0;hist=[]
    s0,s1=ptq[0]["input_scale"],ptq[0]["output_scale"]
    w0,w1=ptq[0]["weight_scale"],ptq[1]["weight_scale"]
    for _ in range(epochs):
        for ids in np.array_split(rng.permutation(len(z)),max(1,int(np.ceil(len(z)/512)))):
            if not len(ids):continue
            a=np.rint(z[ids]/s0).clip(-127,127)*s0
            w0q=np.rint(params[0]/w0).clip(-127,127)*w0
            b0q=np.rint(params[1]/(s0*w0))*(s0*w0)
            w1q=np.rint(params[2]/w1).clip(-127,127)*w1
            b1q=np.rint(params[3]/(s1*w1))*(s1*w1)
            h=a@w0q+b0q
            aq=np.rint(np.maximum(h,0)/s1).clip(0,127)*s1
            pred=(aq@w1q+b1q).ravel()
            delta=(2*(pred-target[ids])*weights[ids]/weights[ids].sum())[:,None]
            dh=(delta@w1q.T)*((h>0)&(h<127*s1))
            grads=[a.T@dh,dh.sum(0),aq.T@delta,delta.sum(0)]
            step+=1
            for i,g in enumerate(grads):
                g=np.clip(g,-5,5);m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g
                params[i]-=.001*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
            params[0]=np.clip(params[0],-127*w0,127*w0);params[2]=np.clip(params[2],-127*w1,127*w1)
        layers=export_fixed([params[0],params[2]],[params[1],params[3]],ptq)
        hist.append(float(np.average((q_linear(z,layers)-target)**2,weights=weights)))
    return layers,hist

def train_residual(labels,manifest):
    models={};meta={}
    for s in SENSORS:
        x,y=signed_contexts(v4.input_frame(labels,manifest,s,"train"))
        lin=linear_score(x,BUDGETS[s]);res=y-lin
        f=np.column_stack([x,lin])
        a,b,w,ni=sample_residual(f,res)
        scaler=StandardScaler().fit(a);z=clipped(scaler,a)
        nn=MLPRegressor(hidden_layer_sizes=(8,),activation="relu",solver="adam",random_state=42,
                        max_iter=100,early_stopping=False,tol=1e-5,n_iter_no_change=12)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always");nn.fit(z,b,sample_weight=w)
        ptq=quantize_mlp(nn,z)
        q,history=qat(nn,z,b,w,ptq)
        models[s]={"scaler":scaler,"nn":nn,"ptq":ptq,"qat":q}
        meta[s]={"contexts":len(y),"informative_residuals":ni,"sampled":len(b),
                 "sampled_nonzero":int((np.abs(b)>1e-9).sum()),"nn_iterations":nn.n_iter_,
                 "convergence_warning":any(issubclass(a.category,ConvergenceWarning) for a in caught),
                 "float_train_weighted_mse":float(np.average((nn.predict(z)-b)**2,weights=w)),
                 "ptq_train_weighted_mse":float(np.average((q_linear(z,ptq)-b)**2,weights=w)),
                 "qat_train_weighted_mse":history[-1],"qat_epoch_losses":history,
                 "parameters":73,"int8_weight_bytes":64,"int32_bias_bytes":36}
        print("residual",s,meta[s],flush=True)
    return models,meta

def all_scores(x,s,old,new):
    lin=linear_score(x,BUDGETS[s])
    z=clipped(old[s]["scaler"],x)
    m=old[s];n=new[s]
    zz=clipped(n["scaler"],np.column_stack([x,lin]))
    return {"linear":lin,"lr":m["lr"].predict_proba(z)[:,1],"dt":m["dt"].predict_proba(x)[:,1],
            "rf":m["rf"].predict_proba(x)[:,1],"nn":m["nn"].predict_proba(z)[:,1],"nn_int8":q_predict(z,m["nn_int8"]),
            "hybrid_float":np.clip(lin+n["nn"].predict(zz),-1,1),
            "hybrid_ptq":np.clip(lin+q_linear(zz,n["ptq"]),-1,1),
            "hybrid_qat":np.clip(lin+q_linear(zz,n["qat"]),-1,1)}

def shadow_prefix(reset,guard):
    """Causal no-prediction reference, reset state at gaps but keep counts."""
    out=np.zeros(len(reset),np.int32);c=0;last=0
    for t in range(len(reset)):
        a=t-last
        if reset[t] or a>=HEARTBEAT or guard[t,a]:
            c+=1;last=t
        out[t]=c
    return out

def prepare(tr,old,new):
    n=len(tr.x);x=tr.x;budget=np.array([BUDGETS[s] for s in tr.sensors])
    idx=np.arange(n);start=np.maximum.accumulate(np.where(tr.reset,idx,0));length=idx-start
    guard=np.zeros((n,16),bool)
    # Store per-channel scores, not pooled maximum.
    tables={k:np.full((len(tr.sensors),n,16),-np.inf,dtype=np.float32) for k in FAMILIES}
    base=np.zeros((n,len(tr.sensors),4));tt=idx[length>=5]
    if len(tt):
        h=x[tt[:,None]-np.arange(5,-1,-1)]
        base[tt]=np.stack([h[:,-1,:],h.mean(1),h.std(1),(h[:,-1,:]-h[:,0,:])/5],axis=-1)
    for age in range(1,16):
        t=idx[length>=age];err=x[t]-x[t-age]
        bad=(np.abs(err)>budget+EPS).any(1);guard[t,age]=bad
        if age==15:continue
        keep=(length[t]>=5)&~bad;t=t[keep];err=err[keep]
        if not len(t):continue
        for j,s in enumerate(tr.sensors):
            f=np.column_stack([base[t,j],err[:,j],np.full(len(t),age)])
            for k,z in all_scores(f,s,old,new).items():tables[k][j,t,age]=z
    return tr,guard,tables,shadow_prefix(tr.reset,guard)

def trigger(tables,sensors,kind,thresholds):
    # Mapping means one independently selected expert per observed sensor.
    if kind=="reactive":return np.zeros(tables["linear"].shape[1:],bool)
    result=np.zeros(tables["linear"].shape[1:],bool)
    for j,s in enumerate(sensors):
        expert=kind[s] if isinstance(kind,dict) else kind
        result|=tables[expert][j]>=thresholds[s]
    return result

def actions(reset,guard,request,shadow,percent=10,gated=True):
    """Reference admission policy. Optional budget is exact at every prefix;
    total cap may only be exceeded by mandatory transmissions."""
    extra=shadow*percent//100;cap=shadow+extra
    n=len(reset);age_log=np.zeros(n,np.int16);action=np.zeros(n,np.int8)
    last=0;sent=0;opt=0;suppressed=0;breaches=0;max_excess=0;optional_breaches=0
    for t in range(n):
        a=t-last;kind=0
        if reset[t]:kind=1
        else:
            age_log[t]=a
            if guard[t,a]:kind=2
            elif a>=HEARTBEAT:kind=3
            elif request[t,a]:
                if not gated or (opt+1<=extra[t] and sent+1<=cap[t]):kind=4
                else:suppressed+=1
        if kind:
            sent+=1;last=t;action[t]=kind
            if kind==4:opt+=1
        excess=sent-cap[t]
        if excess>0:breaches+=1;max_excess=max(max_excess,int(excess))
        if opt>extra[t]:optional_breaches+=1
    if gated:assert optional_breaches==0
    return age_log,action,{"shadow_packets":int(shadow[-1]),"optional_limit":int(extra[-1]),
         "suppressed_requests":suppressed,"prefix_overrun_minutes":breaches,"max_prefix_overrun":max_excess,
         "optional_cap_breach_minutes":optional_breaches,"total_final_cap":int(cap[-1])}

def replay_one(prepared,kind,thresholds,percent=10,gated=True,detail=False):
    tr,guard,tables,shadow=prepared
    req=trigger(tables,tr.sensors,kind,thresholds)
    age,act,b=actions(tr.reset,guard,req,shadow,percent,gated)
    m=~tr.reset;idx=np.arange(len(tr.x));v=guard[idx,age]&m
    out={"rows":len(idx),"decisions":int(m.sum()),"packets":int((act>0).sum()),"pre_violations":int(v.sum()),
         "predictive_packets":int((act==4).sum()),"reset_packets":int(tr.reset.sum()),
         "guard_packets":int((act==2).sum()),"heartbeat_packets":int((act==3).sum()),**b}
    if detail:
        pre=np.abs(tr.x-tr.x[idx-age]);post=pre.copy();post[act>0]=0.
        budget=np.array([BUDGETS[s] for s in tr.sensors])
        postbad=(post>budget+EPS)&m[:,None];prebad=(pre>budget+EPS)&m[:,None]
        assert int(prebad.any(1).sum())==out["pre_violations"]
        assert not postbad.any()
        out["post_violations"]=0
        out["sensors"]={s:{"pre_violations":int(prebad[:,j].sum()),"decisions":int(m.sum()),
                           "pre_mae":float(pre[m,j].mean()) if m.any() else None} for j,s in enumerate(tr.sensors)}
    return out

def summarize(records):
    sums={k:sum(r[k] for _,r in records) for k in records[0][1] if k not in ("max_prefix_overrun","sensors")}
    sums["max_prefix_overrun"]=max(r["max_prefix_overrun"] for _,r in records)
    return sums

def replay(prepared,kind,thresholds,percent=10,gated=True,detail=False):
    records=[(p[0],replay_one(p,kind,thresholds,percent,gated,detail)) for p in prepared]
    out={"all":summarize(records),"sources":{s:summarize([(t,r) for t,r in records if t.source==s]) for s in sorted({t.source for t,r in records})}}
    out["within_final_cap_each_series"]=all(r["packets"]<=r["total_final_cap"] for _,r in records)
    if detail:out["series"]={t.series:{**r,"source":t.source} for t,r in records}
    return out

def key(r,t):
    return (not r["within_final_cap_each_series"],r["all"]["pre_violations"],r["all"]["packets"],tuple(-t[s] for s in SENSORS))

def select(prepared,proto):
    chosen={};search={}
    disabled={s:1.01 for s in SENSORS}
    chosen["reactive"]={"thresholds":disabled,"metrics":replay(prepared,"reactive",disabled)}
    for k in FAMILIES:
        cur=disabled.copy();curm=replay(prepared,k,cur);history=[]
        grid=proto["thresholds"]["linear" if k=="linear" else "classifier" if k in CLASSIFIERS else "residual"]
        for sweep in range(2):
            previous=cur.copy()
            for s in SENSORS:
                candidates=[]
                for t in sorted(set(grid+[cur[s]])):
                    p={**cur,s:t};m=replay(prepared,k,p)
                    candidates.append((p,m))
                    history.append({"sweep":sweep,"channel":s,"thresholds":p,"packets":m["all"]["packets"],"violations":m["all"]["pre_violations"],"feasible":m["within_final_cap_each_series"]})
                cur,curm=min(candidates,key=lambda v:key(v[1],v[0]))
            if cur==previous:break
        assert curm["within_final_cap_each_series"]
        chosen[k]={"thresholds":cur,"metrics":curm};search[k]=history
        print("selected",k,cur,curm["all"]["packets"],curm["all"]["pre_violations"],flush=True)
    best=min(chosen,key=lambda k:(chosen[k]["metrics"]["all"]["pre_violations"],chosen[k]["metrics"]["all"]["packets"],list(chosen).index(k)))
    return {"selected":chosen,"coordinate_search":search,"best_validation_family":best}

def quant_metrics(labels,manifest,old,new,part):
    out={}
    for s in SENSORS:
        d=v4.input_frame(labels,manifest,s,part)
        if d is None:continue
        x,y=signed_contexts(d);values={k:[] for k in ("linear",*RES)}
        for start in range(0,len(x),100000):
            f=x[start:start+100000];lin=linear_score(f,BUDGETS[s]);m=new[s]
            z=clipped(m["scaler"],np.column_stack([f,lin]))
            values["linear"].append(lin)
            values["hybrid_float"].append(np.clip(lin+m["nn"].predict(z),-1,1))
            values["hybrid_ptq"].append(np.clip(lin+q_linear(z,m["ptq"]),-1,1))
            values["hybrid_qat"].append(np.clip(lin+q_linear(z,m["qat"]),-1,1))
        values={k:np.concatenate(v) for k,v in values.items()}
        p=int((y>0).sum())
        out[s]={"contexts":len(y),"positive":p,"metrics":{k:{"signed_mae":float(np.abs(v-y).mean()),
                       "AP":float(average_precision_score(y>0,v)) if p else None,
                       "mean_abs_gap_to_float":float(np.abs(v-values["hybrid_float"]).mean())}
                       for k,v in values.items()}}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for s in ("master","labels","v4-models","output-dir"):p.add_argument("--"+s,type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    proto=json.loads(PROTOCOL.read_text());manifest=json.loads((a.labels/"label_manifest.json").read_text())
    # Only load the trusted locally produced V4 artifact and verify its recorded hash.
    expected=json.loads((a.v4_models.parent/"verification.json").read_text())["source_hashes"]["models.joblib"]
    if sha256(a.v4_models)!=expected:raise ValueError("V4 model hash mismatch")
    old=joblib.load(a.v4_models)
    new,meta=train_residual(a.labels,manifest)
    joblib.dump(new,a.output_dir/"hybrid_models.joblib",compress=3)
    export={s:{"features":[*v4.FEATURES,"linear_projected_benefit"],"scaler_mean":n["scaler"].mean_.tolist(),
               "scaler_scale":n["scaler"].scale_.tolist(),"ptq":n["ptq"],"qat":n["qat"]} for s,n in new.items()}
    v4.write_json(a.output_dir/"hybrid_int8_reference.json",export)
    traces,coverage=v4.load_traces(a.master,manifest)
    print("prepare validation",flush=True)
    val=[prepare(t,old,new) for t in traces["validation"]]
    selected=select(val,proto)
    v4.write_json(a.output_dir/"validation_selection.json",selected)
    report={"protocol_sha256":sha256(PROTOCOL),"master_sha256":manifest["master_sha256"],"v4_models_sha256":expected,
            "label_manifest_sha256":sha256(a.labels/"label_manifest.json"),"status":proto["status"],
            "training":meta,"coverage":coverage,"best_validation_family":selected["best_validation_family"],
            "thresholds":{k:v["thresholds"] for k,v in selected["selected"].items()},"replays":{},"quantization":{}}
    for part in ("validation","test","external_candidate"):
        print("replay",part,flush=True)
        prep=val if part=="validation" else [prepare(t,old,new) for t in traces[part]]
        replays={k:replay(prep,k,v["thresholds"],detail=True) for k,v in selected["selected"].items()}
        replays["hybrid_qat_no_gate"]=replay(prep,"hybrid_qat",selected["selected"]["hybrid_qat"]["thresholds"],gated=False,detail=True)
        report["replays"][part]=replays
        if part=="validation":del val
        del prep
        report["quantization"][part]=quant_metrics(a.labels,manifest,old,new,part)
        v4.write_json(a.output_dir/"replay_report.json",report)
        for k,v in replays.items():
            r=v["all"];print(part,k,r["packets"],r["pre_violations"],r["predictive_packets"],r["suppressed_requests"],r["prefix_overrun_minutes"],flush=True)
    print("complete",flush=True)

if __name__=="__main__":main()
