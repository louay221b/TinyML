"""V7 proximity-first, inference-credit-bounded DO TinyML."""
from __future__ import annotations
import argparse,csv,ctypes,itertools,json,os,subprocess,sys,tempfile
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import joblib
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"sync_v6"),str(HERE.parent/"sync_v5")]
import matched_traffic as v6
import budget_hybrid as b
import train_replay as v4
from build_labels import sha256
from train_compare import clipped,q_predict
KEYS=("packets","pre_violations","predictive_packets","proximity_packets","nn_packets","opportunities","nn_calls",
      "risk_skips","credit_skips","disabled_skips","gate_blocked_eligible","no_do_skips","prefix_overrun_minutes",
      "max_prefix_overrun","optional_cap_breach_minutes","inference_cap_breach_minutes","total_final_cap","reset_packets","heartbeat_packets")

@dataclass
class Prepared:
    trace:object
    guard:np.ndarray
    eligible:np.ndarray
    proximity:np.ndarray
    risk:np.ndarray
    scores:np.ndarray
    shadow:np.ndarray
    do_index:int|None

def prepare(tr,model):
    n=len(tr.x);idx=np.arange(n);start=np.maximum.accumulate(np.where(tr.reset,idx,0));length=idx-start
    budget=np.array([b.BUDGETS[s] for s in tr.sensors]);guard=np.zeros((n,16),bool);eligible=guard.copy()
    proximity=np.full((n,16),-np.inf,np.float32);risk=proximity.copy();scores=proximity.copy()
    j=tr.sensors.index("do_mg_l") if "do_mg_l" in tr.sensors else None
    base=np.zeros((n,4));tt=idx[length>=5]
    if j is not None and len(tt):
        h=tr.x[tt[:,None]-np.arange(5,-1,-1),j]
        base[tt]=np.stack([h[:,-1],h.mean(1),h.std(1),(h[:,-1]-h[:,0])/5.],axis=1)
    for age in range(1,16):
        t=idx[length>=age];err=tr.x[t]-tr.x[t-age]
        bad=(np.abs(err)>budget+b.EPS).any(1);guard[t,age]=bad
        if age==15:continue
        mask=(length[t]>=5)&~bad;t=t[mask];err=err[mask]
        eligible[t,age]=True
        if len(t):proximity[t,age]=(np.abs(err)/budget).max(1)
        if j is not None and len(t):
            risk[t,age]=np.maximum(np.abs(err[:,j]),np.abs(tr.x[t,j]-tr.x[t-5,j]))/budget[j]
            features=np.column_stack([base[t],err[:,j],np.full(len(t),age)])
            scores[t,age]=q_predict(clipped(model["scaler"],features),model["nn_int8"])
    return Prepared(tr,guard,eligible,proximity,risk,scores,b.shadow_prefix(tr.reset,guard),j)

def load_native(tmp):
    path=Path(tmp)/("selective_search.dll" if os.name=="nt" else "selective_search.so")
    subprocess.run([os.environ.get("CC","gcc"),"-O3","-shared","-fPIC",str(HERE/"selective_search.c"),"-o",str(path)],check=True)
    fn=ctypes.CDLL(str(path)).selective_search
    fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*7+[ctypes.c_int]*3+[ctypes.c_void_p]
    fn.restype=None
    return fn

def masks(p,spec):
    return p.proximity>=np.float32(spec["proximity"]),p.risk>=np.float32(spec["risk"]),p.scores>=np.float32(spec["threshold"])

def native(fn,p,m,gate,quota):
    arr=[np.ascontiguousarray(a,dtype=np.uint8) for a in [p.trace.reset,p.guard,p.eligible,*m]]
    arr.append(np.ascontiguousarray(p.shadow,dtype=np.int32))
    out=np.empty(len(KEYS),np.int32)
    fn(len(p.trace.reset),*(a.ctypes.data for a in arr),int(p.do_index is not None),gate,quota,out.ctypes.data)
    return dict(zip(KEYS,map(int,out)))

def replay(p,spec,gate,quota,model=None,*,detail=False,m=None):
    """Exact path reference. If model supplied, invokes INT8 only inside admitted branch."""
    if m is None:m=masks(p,spec)
    prox,risk,nn=m;tr=p.trace;idx=np.arange(len(tr.x))
    age_log=np.zeros(len(idx),np.int16);act=np.zeros(len(idx),np.int8)
    out=dict.fromkeys(KEYS,0);last=0
    j=p.do_index
    for t in idx:
        age=int(t-last);kind=0;extra=int(p.shadow[t])*gate//100;cap=int(p.shadow[t])+extra
        if tr.reset[t]:kind=1;out["reset_packets"]+=1
        else:
            age_log[t]=age
            if p.guard[t,age]:kind=2;out["pre_violations"]+=1
            elif age>=15:kind=3;out["heartbeat_packets"]+=1
            elif p.eligible[t,age]:
                if out["predictive_packets"]+1>extra or out["packets"]+1>cap:out["gate_blocked_eligible"]+=1
                elif prox[t,age]:kind=4;out["proximity_packets"]+=1
                elif j is None:out["no_do_skips"]+=1
                else:
                    out["opportunities"]+=1
                    if quota==0:out["disabled_skips"]+=1
                    elif not risk[t,age]:out["risk_skips"]+=1
                    elif out["nn_calls"]+1>out["opportunities"]*quota//100:out["credit_skips"]+=1
                    else:
                        out["nn_calls"]+=1
                        if model is None:hit=nn[t,age]
                        else:
                            h=tr.x[t-5:t+1,j]
                            f=np.array([[h[-1],h.mean(),h.std(),(h[-1]-h[0])/5.,tr.x[t,j]-tr.x[t-age,j],age]])
                            score=np.float32(q_predict(clipped(model["scaler"],f),model["nn_int8"])[0])
                            assert score==p.scores[t,age],(tr.series,int(t),float(score),float(p.scores[t,age]))
                            hit=score>=np.float32(spec["threshold"])
                        if hit:kind=4;out["nn_packets"]+=1
        if kind:
            act[t]=kind;last=int(t);out["packets"]+=1
            if kind==4:out["predictive_packets"]+=1
        excess=out["packets"]-cap
        if excess>0:
            out["prefix_overrun_minutes"]+=1;out["max_prefix_overrun"]=max(out["max_prefix_overrun"],excess)
        out["optional_cap_breach_minutes"]+=int(out["predictive_packets"]>extra)
        out["inference_cap_breach_minutes"]+=int(out["nn_calls"]>out["opportunities"]*quota//100)
        out["total_final_cap"]=cap
    if detail:
        valid=~tr.reset;pre=np.abs(tr.x-tr.x[idx-age_log]);post=pre.copy();post[act>0]=0
        bounds=np.array([b.BUDGETS[s] for s in tr.sensors]);bad=(pre>bounds+b.EPS)&valid[:,None]
        assert int(bad.any(1).sum())==out["pre_violations"]
        assert not ((post>bounds+b.EPS)&valid[:,None]).any()
        out.update(rows=len(idx),decisions=int(valid.sum()),shadow_packets=int(p.shadow[-1]),optional_limit=int(p.shadow[-1])*gate//100,
                   inference_limit=out["opportunities"]*quota//100,post_violations=0,
                   sensors={s:{"pre_violations":int(bad[:,k].sum()),"decisions":int(valid.sum()),
                               "pre_mae":float(pre[valid,k].mean()) if valid.any() else None} for k,s in enumerate(tr.sensors)})
    return out

def verify_native(fn):
    rng=np.random.default_rng(20261218);checks=0
    for n in (1,2,17,99,1000):
        for prob in (0.,.03,.2,.9):
            reset=rng.random(n)<.03;reset[0]=True;guard=rng.random((n,16))<prob;guard[:,0]=False
            eligible=rng.random((n,16))>.25
            arr=rng.random((3,n,16))
            for has_do in (False,True):
                from types import SimpleNamespace
                p=Prepared(SimpleNamespace(reset=reset,x=np.zeros((n,1))),guard,eligible,*arr,b.shadow_prefix(reset,guard),0 if has_do else None)
                spec={"proximity":.5,"risk":.5,"threshold":.5};m=masks(p,spec)
                for gate,quota in itertools.product((0,1,10),(0,10,25,100)):
                    assert native(fn,p,m,gate,quota)==replay(p,spec,gate,quota,m=m)
                    checks+=1
    return checks

def aggregate(records):
    result={k:(max(r[k] for _,r in records) if k=="max_prefix_overrun" else sum(r[k] for _,r in records)) for k in records[0][1] if k!="sensors"}
    return result

def all_metrics(fn,prep,ms,gate,quota):
    r=[native(fn,p,m,gate,quota) for p,m in zip(prep,ms)]
    assert all(x["optional_cap_breach_minutes"]==x["inference_cap_breach_minutes"]==0 for x in r)
    return {"packets":sum(x["packets"] for x in r),"pre_violations":sum(x["pre_violations"] for x in r),"nn_calls":sum(x["nn_calls"] for x in r),
            "opportunities":sum(x["opportunities"] for x in r),"within_final_cap_each_series":all(x["packets"]<=x["total_final_cap"] for x in r)}

def detailed(fn,prep,spec,gate,quota,model=None):
    records=[]
    for p in prep:
        m=masks(p,spec)
        r=replay(p,spec,gate,quota,model,detail=True,m=m)
        assert {k:r[k] for k in KEYS}==native(fn,p,m,gate,quota)
        records.append((p.trace,r))
    return {"all":aggregate(records),"sources":{s:aggregate([(t,r) for t,r in records if t.source==s]) for s in sorted({t.source for t,r in records})},
            "series":{t.series:{**r,"source":t.source} for t,r in records},
            "within_final_cap_each_series":all(r["packets"]<=r["total_final_cap"] for _,r in records)}

def specs(fam,proto):
    if fam=="proximity_only":
        return [{"proximity":q,"risk":0,"threshold":1.01} for q in proto["proximity_thresholds"]]
    risks=[0] if fam=="always_do" else [r for r in proto["risk_thresholds"] if r>0] if fam=="risk_only" else proto["risk_thresholds"]
    return [dict(zip(("proximity","risk","threshold"),x)) for x in itertools.product(proto["proximity_thresholds"],risks,proto["nn_thresholds"])]

def key(r):return (r["pre_violations"],r["packets"],r["nn_calls"],r["gate"],r["id"])

def select(rows,R,proto):
    out={}
    for t in proto["target_validation_overhead_percent"]:
        lo,hi=v6.bounds(R,t,proto["traffic_tolerance_percentage_points"])
        eligible=[r for r in rows if r["within_final_cap_each_series"] and r["packets"]<=hi]
        band=[r for r in eligible if r["packets"]>=lo]
        out[str(t)]={"bounds":[lo,hi],"under_cap":min(eligible,key=key) if eligible else None,"matched_band":min(band,key=key) if band else None}
    return out

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    for name in ("master","labels","v4-models","v6-directory","output-dir"):pa.add_argument("--"+name,type=Path,required=True)
    a=pa.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    proto=json.loads((HERE/"protocol.json").read_text())
    v6report=json.loads((a.v6_directory/"replay_report.json").read_text())
    assert sha256(a.master)==v6report["master_sha256"] and sha256(a.v4_models)==v6report["v4_models_sha256"]
    manifest=json.loads((a.labels/"label_manifest.json").read_text())
    model=joblib.load(a.v4_models)["do_mg_l"]
    traces,coverage=v4.load_traces(a.master,manifest)
    with tempfile.TemporaryDirectory() as tmp:
        fn=load_native(tmp);nchecks=verify_native(fn);print("randomized C/Python parity",nchecks,flush=True)
        prep=[prepare(t,model) for t in traces["validation"]]
        R=sum(int(p.shadow[-1]) for p in prep);selected={};count=0
        with (a.output_dir/"validation_candidates.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["family","id","gate","quota","spec","packets","pre_violations","nn_calls","opportunities","within_final_cap_each_series"]);w.writeheader()
            for fam,quota in proto["families"].items():
                rows=[]
                for i,spec in enumerate(specs(fam,proto)):
                    ms=[masks(p,spec) for p in prep]
                    for gate in proto["candidate_transmission_gates_percent"]:
                        row={"family":fam,"id":i,"gate":gate,"quota":quota,"spec":spec,**all_metrics(fn,prep,ms,gate,quota)}
                        rows.append(row);w.writerow({**row,"spec":json.dumps(spec,separators=(",",":"))});count+=1
                selected[fam]=select(rows,R,proto)
                print("selected",fam,len(rows),[(t,None if u["under_cap"] is None else tuple(u["under_cap"][k] for k in ("packets","pre_violations","nn_calls","opportunities"))) for t,u in selected[fam].items()],flush=True)
        primary=selected["selective_25"]["1"]["under_cap"];assert primary
        sel={"status":proto["status"],"protocol_sha256":sha256(HERE/"protocol.json"),"validation_candidates_sha256":sha256(a.output_dir/"validation_candidates.csv"),"validation_reactive_packets":R,
             "candidate_count":count,"primary":primary,"methods":selected}
        v4.write_json(a.output_dir/"frozen_selection.json",sel)
        frozen=sha256(a.output_dir/"frozen_selection.json")
        report={"status":proto["status"],"protocol_sha256":sel["protocol_sha256"],"frozen_selection_sha256":frozen,"master_sha256":sha256(a.master),"v4_models_sha256":sha256(a.v4_models),
                "v6_replay_sha256":sha256(a.v6_directory/"replay_report.json"),"coverage":coverage,"randomized_parity_checks":nchecks,"replays":{}}
        for part in ("validation","test","external_candidate"):
            if part!="validation":prep=[prepare(t,model) for t in traces[part]]
            r={"reactive":detailed(fn,prep,{"proximity":1.01,"risk":0,"threshold":1.01},0,0),"methods":{}}
            for fam,points in selected.items():
                cache={};r["methods"][fam]={}
                for target,choices in points.items():
                    r["methods"][fam][target]={}
                    for typ in ("under_cap","matched_band"):
                        c=choices[typ]
                        if c is None:r["methods"][fam][target][typ]=None;continue
                        k=(c["id"],c["gate"])
                        if k not in cache:cache[k]=detailed(fn,prep,c["spec"],c["gate"],c["quota"])
                        m=cache[k]
                        if part=="validation":
                            for key in ("packets","pre_violations","nn_calls","opportunities"):assert c[key]==m["all"][key]
                            assert c["within_final_cap_each_series"]==m["within_final_cap_each_series"]
                        r["methods"][fam][target][typ]=m
            # Prospective primary same-parameter ablation; direct actual INT8 calls
            sp=primary["spec"];g=primary["gate"]
            r["primary_ablation"]={name:detailed(fn,prep,q,g,quota,model if name=="selective_direct" else None) for name,q,quota in [
                ("selective_direct",sp,25),("proximity_disabled_nn",sp,0),("same_risk_no_inference_cap",sp,100),("always_do_same_thresholds",{**sp,"risk":0},100)]}
            assert r["primary_ablation"]["selective_direct"]==r["methods"]["selective_25"]["1"]["under_cap"]
            report["replays"][part]=r;v4.write_json(a.output_dir/"replay_report.json",report)
            print(part,"primary ablation",[(k,tuple(v["all"][a] for a in ("packets","pre_violations","nn_calls","opportunities"))) for k,v in r["primary_ablation"].items()],flush=True)
            print(part,"selected",[(f,[(t,None if k["under_cap"] is None else tuple(k["under_cap"]["all"][a] for a in ("packets","pre_violations","nn_calls","opportunities"))) for t,k in q.items()]) for f,q in r["methods"].items()],flush=True)
            del prep
        assert sha256(a.output_dir/"frozen_selection.json")==frozen
if __name__=="__main__":main()
