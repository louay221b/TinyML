"""P-UrgSync V8: frozen actual-time model fit, validation-only selection, replay.
Native C is an offline candidate search; Python direct replay invokes NN on admitted branches.
"""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import argparse,ctypes,csv,hashlib,itertools,json,math,subprocess,sys,tempfile,warnings
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.exceptions import ConvergenceWarning
HERE=Path(__file__).resolve().parent
PROTO=HERE/"protocol.json";P=json.loads(PROTO.read_text())
B=np.array(P["budgets"]);EPS=P["epsilon"]
FEATURES=["current","mean","std","change_per_min","signed_dt_error","age_min"]
SENSORS=["temperature_c","ph","do_mg_l"]
KEYS=["packets","pre_violations","reset_packets","guard_packets","heartbeat_packets","optional_packets","proximity_packets","linear_packets","nn_packets","periodic_packets","opportunities","nn_calls","risk_skips","credit_skips","disabled_skips","budget_blocked","total_overrun_rows","max_overrun","optional_cap_breaches","inference_cap_breaches","final_cap"]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def req(c,msg):
    if not c:raise ValueError(msg)

def expand(f):
    xs=[];ys=[]
    for col in f.columns:
        if not col.startswith("benefit_lag_"):continue
        lag=col.split("_")[-1];m=f[col].notna()
        age=f[f"age_lag_{lag}_s"];er=f[f"error_lag_{lag}"]
        req(m.equals(age.notna()) and m.equals(er.notna()),"Invalid context masks")
        xs.append(np.column_stack([f.loc[m,FEATURES[:4]],er[m],age[m]/60.]))
        ys.append(f.loc[m,col].gt(0).to_numpy())
    return np.concatenate(xs),np.concatenate(ys)

def read_contexts(folder,manifest,part):
    p=folder/f"do_mg_l_{part}.csv";info=manifest["files"][p.name]
    req(sha(p)==info["sha256"],"Label file mismatch")
    f=pd.read_csv(p);req(f.source_partition.eq(part).all() and f.source.eq(info["source"]).all(),"Context source mismatch")
    x,y=expand(f)
    req(len(x)==info["contexts"] and int(y.sum())==info["positive_contexts"] and np.isfinite(x).all(),"Context count mismatch")
    return x,y

def normalize(x,model):
    return np.clip((x-np.array(model["scaler_mean"]))/np.array(model["scaler_scale"]),-6,6)

def quantize(nn,z):
    scale=6/127.;layers=[];a=z.copy()
    for i,(w,b) in enumerate(zip(nn.coefs_,nn.intercepts_)):
        ws=max(float(np.abs(w).max())/127,1e-12)
        qw=np.rint(w/ws).clip(-127,127).astype(np.int8);qb=np.rint(b/(scale*ws)).astype(np.int64)
        worst=127*np.abs(qw.astype(np.int64)).sum(axis=0)+np.abs(qb)
        req(worst.max()<np.iinfo(np.int32).max,"Possible MAC overflow")
        last=i==len(nn.coefs_)-1;v=a@w+b
        if last:out=None
        else:
            a=np.maximum(v,0);out=max(float(np.quantile(a,.999))/127,1e-12)
        layers.append({"weights_int8":qw.tolist(),"bias_int32":qb.astype(np.int32).tolist(),"input_scale":scale,"weight_scale":ws,"output_scale":out})
        scale=out
    return layers

def q_predict(x,model):
    z=normalize(x,model);layers=model["layers"]
    q=np.rint(z/layers[0]["input_scale"]).clip(-127,127).astype(np.int8)
    for layer in layers:
        a=q.astype(np.int32)@np.asarray(layer["weights_int8"],np.int32)+np.asarray(layer["bias_int32"],np.int32)
        z=a.astype(np.float64)*layer["input_scale"]*layer["weight_scale"]
        if layer["output_scale"] is None:return expit(z.ravel())
        q=np.rint(np.maximum(z,0)/layer["output_scale"]).clip(0,127).astype(np.int8)
    raise AssertionError("Missing output layer")

def float_predict(x,model):
    z=normalize(x,model)
    for i,(w,b) in enumerate(zip(model["float_weights"],model["float_bias"])):
        z=z@np.asarray(w)+np.asarray(b)
        if i==0:z=np.maximum(z,0)
    return expit(z.ravel())

def train(folder,manifest):
    x,y=read_contexts(folder,manifest,"train")
    req(len(x)==10858 and y.sum()==2674,"Unexpected train corpus")
    scaler=StandardScaler().fit(x);z=np.clip(scaler.transform(x),-6,6)
    w=np.where(y,len(y)/(2*y.sum()),len(y)/(2*(~y).sum()))
    nn=MLPClassifier(hidden_layer_sizes=(8,),activation="relu",solver="adam",max_iter=100,early_stopping=False,tol=1e-5,n_iter_no_change=12,random_state=42)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always");nn.fit(z,y,sample_weight=w)
    model={"features":FEATURES,"scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist(),"clip":6,
           "float_weights":[v.tolist() for v in nn.coefs_],"float_bias":[v.tolist() for v in nn.intercepts_],"layers":quantize(nn,z),
           "train_contexts":len(y),"train_positive":int(y.sum()),"iterations":int(nn.n_iter_),"convergence_warning":any(issubclass(v.category,ConvergenceWarning) for v in ws),
           "parameter_count":int(sum(v.size for v in nn.coefs_+nn.intercepts_)),"raw_int8_weights_bytes":int(sum(v.size for v in nn.coefs_)),
           "raw_int32_bias_bytes":int(4*sum(v.size for v in nn.intercepts_)),"sklearn":sklearn.__version__}
    np.testing.assert_allclose(float_predict(x,model),nn.predict_proba(z)[:,1],atol=1e-12,rtol=1e-12)
    return model

@dataclass
class Trace:
    source:str;series:str;part:str;ts:np.ndarray;x:np.ndarray;reset:np.ndarray;stamp:np.ndarray
@dataclass
class Prep:
    tr:Trace;start:np.ndarray;left:np.ndarray;history:np.ndarray;shadow:np.ndarray;risk:np.ndarray;scores:np.ndarray;linear:np.ndarray
    @property
    def stride(self):return self.risk.shape[1]

def load_traces(path):
    req(sha(path)==P["measurement_sha256"],"Measurement hash mismatch")
    d=pd.read_csv(path)
    req(d.source_partition.value_counts().to_dict()=={"external":81234,"test":7666,"train":3756,"validation":3719},"Unexpected split")
    out={p:[] for p in ("train","validation","test","external")}
    for (part,source,series),g in d.groupby(["source_partition","source","series_id"],sort=False):
        req(source==("gain_poland" if part=="external" else "oman"),"Unexpected source")
        t=pd.to_datetime(g.timestamp_utc,format="%Y-%m-%dT%H:%M:%SZ",utc=True).dt.as_unit("s").astype("int64").to_numpy()
        reset=g.reset_required.to_numpy(bool)
        req(reset[0] and np.all(np.diff(t)>0),"Invalid reset/time")
        dt=np.diff(t);req(np.all((dt==60 if source=="oman" else dt<=186)|reset[1:]),"Gap crossed")
        x=g[SENSORS].to_numpy(float);req(np.isfinite(x).all(),"Invalid sensor")
        out[part].append(Trace(source,series,part,np.ascontiguousarray(t,np.int64),np.ascontiguousarray(x,np.float64),np.ascontiguousarray(reset,np.uint8),g.timestamp_utc.to_numpy()))
    return out

def shadow(tr):
    last=0;count=0;v=np.empty(len(tr.ts),np.int64)
    for i in range(len(v)):
        if tr.reset[i] or np.any(np.abs(tr.x[i]-tr.x[last])>B+EPS) or tr.ts[i]-tr.ts[last]>=900:
            count+=1;last=i
        v[i]=count
    return v

def linear_score(f):
    cur=f[:,0];old=cur-f[:,4];project=cur[:,None]+np.arange(1,6)[None,:]*f[:,3,None]
    return (((abs(project-old[:,None])>B[2]+EPS).sum(1)-(abs(project-cur[:,None])>B[2]+EPS).sum(1))/5).astype(np.float32)

def prepare(tr,model):
    n=len(tr.ts);idx=np.arange(n);t=tr.ts;start=np.maximum.accumulate(np.where(tr.reset,idx,0))
    left=np.maximum(start,np.searchsorted(t,t-300,side="left"))
    history=(t-t[start]>=300)&(idx>left)
    prior=np.maximum(start,np.searchsorted(t,t-900,side="right"))
    stride=int((idx-prior).max())+1
    risk=np.full((n,stride),-np.inf,np.float32);sc=risk.copy();lin=risk.copy()
    anchor=idx[history];base=np.zeros((n,4))
    # Preserve the exact same observed-value features as labels, including tail rows.
    for i in anchor:
        h=tr.x[left[i]:i+1,2];span=(t[i]-t[left[i]])/60
        base[i]=[h[-1],h.mean(),h.std(),(h[-1]-h[0])/span]
    for lag in range(1,stride):
        ii=anchor[(anchor-lag)>=prior[anchor]]
        if not len(ii):continue
        err=tr.x[ii,2]-tr.x[ii-lag,2];age=(t[ii]-t[ii-lag])/60
        f=np.column_stack([base[ii],err,age])
        risk[ii,lag]=(np.maximum(abs(err),abs(tr.x[ii,2]-tr.x[left[ii],2]))/B[2]).astype(np.float32)
        sc[ii,lag]=q_predict(f,model).astype(np.float32)
        lin[ii,lag]=linear_score(f)
    return Prep(tr,start,left,np.ascontiguousarray(history,np.uint8),shadow(tr),risk,sc,lin)

def spec(mode,gate=0,quota=0,prox=1.01,risk=0.,threshold=1.01,period=0):
    return {"mode":mode,"gate":gate,"quota":quota,"prox":prox,"risk":risk,"threshold":threshold,"period":period}

def load_c(folder):
    lib=Path(folder)/("native.dll" if os.name=="nt" else "native.so")
    subprocess.run([os.environ.get("CC","gcc"),"-O3","-shared","-fPIC",str(HERE/"native_replay.c"),"-o",str(lib)],check=True)
    fn=ctypes.CDLL(str(lib)).native_replay
    fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*8+[ctypes.c_int]*4+[ctypes.c_double]*3+[ctypes.c_void_p]*2
    fn.restype=None
    return fn

def native(fn,p,s,actions=False):
    tr=p.tr;out=np.zeros(len(KEYS),np.int64);act=np.zeros(len(tr.ts),np.uint8) if actions else None
    arr=[tr.ts,tr.x,tr.reset,p.history,p.shadow,p.risk,p.scores,p.linear]
    fn(len(tr.ts),p.stride,*(a.ctypes.data for a in arr),s["mode"],s["period"],s["gate"],s["quota"],s["prox"],s["risk"],s["threshold"],out.ctypes.data,act.ctypes.data if actions else None)
    return dict(zip(KEYS,map(int,out))),act

def actual_feature(p,i,last):
    t=p.tr.ts;x=p.tr.x[:,2];h=x[p.left[i]:i+1]
    return np.array([[h[-1],h.mean(),h.std(),(h[-1]-h[0])/((t[i]-t[p.left[i]])/60),x[i]-x[last],(t[i]-t[last])/60]])

def direct(p,s,model,*,verify=True):
    tr=p.tr;out=dict.fromkeys(KEYS,0);act=np.zeros(len(tr.ts),np.uint8);last=0;checks=0
    m=s["mode"];age_log=np.zeros(len(act),np.int64);pre=np.zeros((len(act),3))
    for i in range(len(act)):
        code=0;extra=int(p.shadow[i])*s["gate"]//100;cap=int(p.shadow[i])+extra
        if tr.reset[i]:code=1;out["reset_packets"]+=1
        else:
            age=int(tr.ts[i]-tr.ts[last]);age_log[i]=age
            er=np.abs(tr.x[i]-tr.x[last]);pre[i]=er;bad=bool((er>B+EPS).any());out["pre_violations"]+=int(bad)
            if m==1:
                if age>=s["period"]:code=7;out["periodic_packets"]+=1
            elif bad:code=2;out["guard_packets"]+=1
            elif age>=900:code=3;out["heartbeat_packets"]+=1
            elif m>=2 and (age>=s["period"] if m==2 else p.history[i]):
                if out["optional_packets"]+1>extra or out["packets"]+1>cap:out["budget_blocked"]+=1
                elif m==2:code=7;out["periodic_packets"]+=1;out["optional_packets"]+=1
                elif (er/B).max()>=s["prox"]:code=4;out["proximity_packets"]+=1;out["optional_packets"]+=1
                elif m==4:
                    val=linear_score(actual_feature(p,i,last))[0]
                    if verify:assert val==p.linear[i,i-last]
                    if val>=np.float32(s["threshold"]):code=5;out["linear_packets"]+=1;out["optional_packets"]+=1
                elif m==5:
                    out["opportunities"]+=1
                    risk=np.float32(max(er[2],abs(tr.x[i,2]-tr.x[p.left[i],2]))/B[2])
                    if verify:assert risk==p.risk[i,i-last]
                    if s["quota"]==0:out["disabled_skips"]+=1
                    elif risk<np.float32(s["risk"]):out["risk_skips"]+=1
                    elif out["nn_calls"]+1>out["opportunities"]*s["quota"]//100:out["credit_skips"]+=1
                    else:
                        score=np.float32(q_predict(actual_feature(p,i,last),model)[0]);out["nn_calls"]+=1;checks+=1
                        if verify:assert score==p.scores[i,i-last],(i,last,score,p.scores[i,i-last])
                        if score>=np.float32(s["threshold"]):code=6;out["nn_packets"]+=1;out["optional_packets"]+=1
        if code:act[i]=code;last=i;out["packets"]+=1
        if m!=1:
            excess=out["packets"]-cap
            if excess>0:out["total_overrun_rows"]+=1;out["max_overrun"]=max(out["max_overrun"],excess)
            out["optional_cap_breaches"]+=out["optional_packets"]>extra
            out["inference_cap_breaches"]+=out["nn_calls"]>out["opportunities"]*s["quota"]//100
            out["final_cap"]=cap
    return out,act,age_log,pre,checks

def detail(fn,p,s,model):
    r,act,ages,pre,checks=direct(p,s,model)
    rr,aa=native(fn,p,s,actions=True);assert r==rr;np.testing.assert_array_equal(act,aa)
    tr=p.tr;valid=~tr.reset.astype(bool);post=pre.copy();post[act>0]=0
    bad=(pre>B+EPS)&valid[:,None];postbad=(post>B+EPS)&valid[:,None]
    assert bad.any(1).sum()==r["pre_violations"]
    if s["mode"]!=1:assert not postbad.any() and r["optional_cap_breaches"]==r["inference_cap_breaches"]==0
    covered=int(np.diff(tr.ts)[valid[1:]].sum());n=len(act);d=int(valid.sum())
    r.update(rows=n,decisions=d,shadow_packets=int(p.shadow[-1]),covered_seconds=covered,post_violations=int(postbad.any(1).sum()),
             actual_direct_score_checks=checks,packet_rate=r["packets"]/n,packets_per_covered_hour=r["packets"]*3600/covered if covered else None,
             pre_violation_rate=r["pre_violations"]/d if d else None,inference_fraction=r["nn_calls"]/r["opportunities"] if r["opportunities"] else None,
             sensors={c:{"pre_violations":int(bad[:,j].sum()),"post_violations":int(postbad[:,j].sum()),
                        "pre_mae":float(pre[valid,j].mean()) if d else None,"pre_rmse":float(np.sqrt((pre[valid,j]**2).mean())) if d else None} for j,c in enumerate(SENSORS)})
    return r,act,ages,pre

def aggregate(rs):
    # One series per partition in this frozen corpus, fail if changed.
    req(len(rs)==1,"Unexpected series count for frozen experiment")
    return rs[0]

def candidates(fam):
    for gate in P["gate_percent"]:
        if fam=="guarded_periodic":
            for sec in P["periodic_baselines_s"]:yield spec(2,gate=gate,period=sec)
        elif fam=="proximity_only":
            for pro in P["proximity_thresholds"]:yield spec(3,gate=gate,prox=pro)
        elif fam=="linear_do":
            for pro,th in itertools.product(P["proximity_thresholds"],P["linear_thresholds"]):yield spec(4,gate=gate,prox=pro,threshold=th)
        else:
            risks=[0] if fam=="always_do" else [v for v in P["risk_thresholds"] if v>0] if fam=="risk_only" else P["risk_thresholds"]
            for pro,risk,th in itertools.product(P["proximity_thresholds"],risks,P["nn_thresholds"]):
                yield spec(5,gate=gate,quota=P["families"][fam],prox=pro,risk=risk,threshold=th)

def select(fn,preps,out):
    R=sum(int(p.shadow[-1]) for p in preps);selection={};count=0
    with open(out/"validation_candidates.csv","w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["family","id","spec","packets","pre_violations","nn_calls","opportunities","final_ok"]);writer.writeheader()
        for fam in P["families"]:
            records=[]
            for i,s in enumerate(candidates(fam)):
                m=[native(fn,p,s)[0] for p in preps]
                assert all(z["optional_cap_breaches"]==z["inference_cap_breaches"]==0 for z in m)
                row={"family":fam,"id":i,"spec":s,**{k:sum(z[k] for z in m) for k in ["packets","pre_violations","nn_calls","opportunities"]},"final_ok":all(z["packets"]<=z["final_cap"] for z in m)}
                writer.writerow({**row,"spec":json.dumps(s,separators=(",",":"))});records.append(row);count+=1
            selection[fam]={}
            for target in P["target_overhead_percent"]:
                high=R+math.floor(target*R/100);low=R+math.ceil((target-P["match_tolerance_pp"])*R/100)
                key=lambda r:(r["pre_violations"],r["packets"],r["nn_calls"],r["spec"]["gate"],r["id"])
                eligible=[z for z in records if z["final_ok"] and z["packets"]<=high]
                band=[z for z in eligible if z["packets"]>=low]
                selection[fam][str(target)]={"bounds":[low,high],"under_cap":min(eligible,key=key) if eligible else None,"matched_band":min(band,key=key) if band else None}
            print("selected",fam,selection[fam]["1"]["under_cap"],flush=True)
    return {"validation_reactive_packets":R,"candidate_count":count,"methods":selection,"primary":selection["selective_25"]["1"]["under_cap"]}

def context_report(folder,m,model,part,threshold):
    x,y=read_contexts(folder,m,part);f=float_predict(x,model);q=q_predict(x,model)
    r={"contexts":len(y),"positives":int(y.sum()),"prevalence":float(y.mean()),"mean_abs_quant_score_error":float(np.abs(f-q).mean()),"max_abs_quant_score_error":float(np.abs(f-q).max())}
    for name,scores in [("float",f),("int8",q)]:
        pred=scores>=threshold;tp=int((pred&y).sum());fp=int((pred&~y).sum())
        r[name]={"average_precision":float(average_precision_score(y,scores)),"roc_auc":float(roc_auc_score(y,scores)),"tp":tp,"fp":fp,"fn":int(y.sum())-tp,
                 "precision":tp/(tp+fp) if tp+fp else None,"recall":tp/int(y.sum())}
    return r

def main():
    p=argparse.ArgumentParser();p.add_argument("--measurements",type=Path,required=True);p.add_argument("--labels",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    out=a.output_dir;req(not out.exists(),"Output exists");out.mkdir(parents=True)
    mf=a.labels/"label_manifest.json";req(sha(mf)==P["label_manifest_sha256"],"Label manifest mismatch")
    m=json.loads(mf.read_text());req(m["protocol_sha256"]==P["label_protocol_sha256"],"Label protocol mismatch")
    model=train(a.labels,m);js(out/"do_model.json",model);print("fit",model["train_contexts"],model["iterations"],model["convergence_warning"],flush=True)
    traces=load_traces(a.measurements)
    # No test/external score generation or evaluation until selection is written.
    with tempfile.TemporaryDirectory() as tmp:
        fn=load_c(tmp);prep=[prepare(t,model) for t in traces["validation"]]
        frozen=select(fn,prep,out)
        req(frozen["primary"] is not None,"No primary operating point")
        frozen.update(protocol_sha256=sha(PROTO),model_sha256=sha(out/"do_model.json"),candidate_sha256=sha(out/"validation_candidates.csv"))
        js(out/"frozen_selection.json",frozen);fhash=sha(out/"frozen_selection.json")
        primary=frozen["primary"]["spec"];report={"protocol_sha256":sha(PROTO),"frozen_selection_sha256":fhash,"model_sha256":sha(out/"do_model.json"),"replays":{},"context_metrics":{}}
        for part in ("validation","test","external"):
            pp=prep if part=="validation" else [prepare(t,model) for t in traces[part]]
            req(len(pp)==1,"Frozen corpus expects 1 series per partition")
            p0=pp[0];cache={};R=int(p0.shadow[-1]);tol=math.floor(R*P["match_tolerance_pp"]/100)
            def get(s):
                k=tuple(s.items())
                if k not in cache:cache[k]=detail(fn,p0,s,model)[0]
                return cache[k]
            mainm=get(primary)
            r={"reactive":get(spec(0)),"full":get(spec(1,period=0)),"periodic":{str(sec):get(spec(1,period=sec)) for sec in P["periodic_baselines_s"]},"methods":{},"primary_ablation":{},"traffic_match_tolerance_packets":tol}
            for fam,target in frozen["methods"].items():
                r["methods"][fam]={}
                for k,choices in target.items():
                    r["methods"][fam][k]={}
                    for typ,c in choices.items():
                        if typ=="bounds":continue
                        if c is None:r["methods"][fam][k][typ]=None;continue
                        z=get(c["spec"])
                        if part=="validation":
                            assert all(c[b]==z[b] for b in ("packets","pre_violations","nn_calls","opportunities"))
                        r["methods"][fam][k][typ]=z
            for key,s in [("selective_25",primary),("no_nn_same_parameters",{**primary,"quota":0}),("risk_only_same_parameters",{**primary,"quota":100}),("always_same_parameters",{**primary,"quota":100,"risk":0.})]:
                z=get(s);r["primary_ablation"][key]={"metrics":z,"traffic_difference_from_primary":z["packets"]-mainm["packets"],"matched_to_primary":abs(z["packets"]-mainm["packets"])<=tol}
            r["primary_matched_to_reactive"]=abs(mainm["packets"]-R)<=tol
            report["replays"][part]=r
            report["context_metrics"][part]=context_report(a.labels,m,model,part,primary["threshold"])
            # Private direct path trace for future hardware export.
            _,act,ages,pre=detail(fn,p0,primary,model)
            pd.DataFrame({"timestamp_utc":p0.tr.stamp,"reset":p0.tr.reset,"age_s":ages,"action":act,
                          "pre_temperature":pre[:,0],"pre_ph":pre[:,1],"pre_do":pre[:,2]}).to_csv(out/f"primary_trace_{part}.csv",index=False)
            assert sha(out/"frozen_selection.json")==fhash
            js(out/"replay_report.json",report)
            print(part,[(k,(v["metrics"]["packets"],v["metrics"]["pre_violations"],v["metrics"]["nn_calls"],v["metrics"]["opportunities"])) for k,v in r["primary_ablation"].items()],"reactive",R,r["reactive"]["pre_violations"],flush=True)
        report["context_metrics"]["train"]=context_report(a.labels,m,model,"train",primary["threshold"]);js(out/"replay_report.json",report)
if __name__=="__main__":main()
