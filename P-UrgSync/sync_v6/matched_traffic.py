"""V6 exploratory validation-calibrated matched-traffic replay."""
from __future__ import annotations
import argparse, csv, ctypes, itertools, json, math, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import joblib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"sync_v5"))
import budget_hybrid as b
import train_replay as v4
from build_labels import sha256

def load_native(tmp):
    path=Path(tmp)/("replay_search.dll" if os.name=="nt" else "replay_search.so")
    subprocess.run([os.environ.get("CC","gcc"),"-O3","-shared","-fPIC",str(HERE/"replay_search.c"),"-o",str(path)],check=True)
    lib=ctypes.CDLL(str(path))
    fn=lib.replay_search
    fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*3+[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
    fn.restype=None
    return fn

def native(fn,reset,guard,req,shadow,percent):
    arrays=[np.ascontiguousarray(a,dtype=dt) for a,dt in zip((reset,guard,req,shadow),(np.uint8,np.uint8,np.uint8,np.int32))]
    out=np.empty(8,np.int32)
    fn(len(reset),*(a.ctypes.data for a in arrays),percent,out.ctypes.data)
    return tuple(int(v) for v in out)

def ref_counts(reset,guard,req,shadow,percent):
    age,act,m=b.actions(reset,guard,req,shadow,percent)
    return (int((act>0).sum()),int((guard[np.arange(len(age)),age]&~reset).sum()),int((act==4).sum()),
            m["prefix_overrun_minutes"],m["max_prefix_overrun"],m["optional_cap_breach_minutes"],
            m["suppressed_requests"],m["total_final_cap"])

def verify_native(fn):
    rng=np.random.default_rng(20261218);nchecks=0
    for n in [1,2,17,99,1000,10000]:
        for probability in [0.,.01,.2,.9]:
            reset=rng.random(n)<.03;reset[0]=True
            guard=rng.random((n,16))<probability
            guard[:,0]=False
            req=rng.random((n,16))<.4
            shadow=b.shadow_prefix(reset,guard)
            for percent in [0,1,2,5,10,20]:
                assert native(fn,reset,guard,req,shadow,percent)==ref_counts(reset,guard,req,shadow,percent)
                nchecks+=1
    return nchecks

def attach_baselines(p):
    tr,guard,tables,shadow=p
    # All optional policies require the same valid complete causal history.
    eligible=np.isfinite(tables["linear"]).any(0)
    ages=np.broadcast_to(np.arange(16),guard.shape)
    proximity=np.full(guard.shape,-np.inf,np.float32)
    for age in range(1,15):
        t=np.flatnonzero(eligible[:,age])
        if len(t):
            proximity[t,age]=(np.abs(tr.x[t]-tr.x[t-age])/np.array([b.BUDGETS[s] for s in tr.sensors])).max(1)
    return p,eligible,ages,proximity

def threshold_grid(k,grid):
    return grid["linear" if k=="linear" else "classifier" if k in b.CLASSIFIERS else "residual"]

def specs(family,proto,grid,experts):
    if family=="periodic_guard":
        return [{"age":a} for a in proto["periodic_ages_minutes"]]+[{"age":16}]
    if family=="proximity_guard":
        return [{"proximity":q} for q in proto["proximity_thresholds"]]
    kind=experts if family=="mixed" else {s:family for s in b.SENSORS}
    return [{"thresholds":dict(zip(b.SENSORS,ts))} for ts in itertools.product(*(threshold_grid(kind[s],grid) for s in b.SENSORS))]

def request(a,family,spec,experts):
    p,eligible,ages,prox=a
    if family=="periodic_guard":return eligible&(ages>=spec["age"])
    if family=="proximity_guard":return eligible&(prox>=spec["proximity"])
    return b.trigger(p[2],p[0].sensors,experts if family=="mixed" else family,spec["thresholds"])

def fast_metrics(fn,prep,reqs,percent):
    scores=[native(fn,a[0][0].reset,a[0][1],r,a[0][3],percent) for a,r in zip(prep,reqs)]
    assert not any(v[5] for v in scores)
    return {"packets":sum(v[0] for v in scores),"pre_violations":sum(v[1] for v in scores),
            "predictive_packets":sum(v[2] for v in scores),"within_final_cap_each_series":all(v[0]<=v[7] for v in scores)}

def full_replay(prep,family,spec,experts,percent):
    records=[]
    for a in prep:
        tr,guard,tables,shadow=a[0];r=request(a,family,spec,experts)
        age,act,stats=b.actions(tr.reset,guard,r,shadow,percent)
        idx=np.arange(len(tr.x));m=~tr.reset;pre=np.abs(tr.x-tr.x[idx-age]);post=pre.copy();post[act>0]=0
        bounds=np.array([b.BUDGETS[s] for s in tr.sensors]);bad=(pre>bounds+b.EPS)&m[:,None]
        postbad=(post>bounds+b.EPS)&m[:,None]
        assert not postbad.any()
        assert np.array_equal(bad.any(1),guard[idx,age]&m)
        rec={"rows":len(idx),"decisions":int(m.sum()),"packets":int((act>0).sum()),
             "pre_violations":int(bad.any(1).sum()),"post_violations":0,
             "predictive_packets":int((act==4).sum()),"reset_packets":int(tr.reset.sum()),
             "guard_packets":int((act==2).sum()),"heartbeat_packets":int((act==3).sum()),**stats,
             "sensors":{s:{"pre_violations":int(bad[:,j].sum()),"decisions":int(m.sum()),
                            "pre_mae":float(pre[m,j].mean()) if m.any() else None} for j,s in enumerate(tr.sensors)}}
        records.append((tr,rec))
    return {"all":b.summarize(records),"sources":{s:b.summarize([(t,r) for t,r in records if t.source==s])
            for s in sorted({t.source for t,r in records})},
            "series":{t.series:{**r,"source":t.source} for t,r in records},
            "within_final_cap_each_series":all(r["packets"]<=r["total_final_cap"] for _,r in records)}

def objective(c):
    return (c["pre_violations"],c["packets"],c["gate"],c["id"])

def bounds(reactive,target,band):
    # Decimal limited values are exact integer basis points here.
    upper=reactive+(reactive*round(target*100))//10000
    lower=reactive+(reactive*round((target-band)*100)+9999)//10000
    return lower,upper

def select(rows,reactive,proto):
    selected={}
    for target in proto["target_overhead_percent"]:
        lo,hi=bounds(reactive,target,proto["match_band_percentage_points"])
        under=[r for r in rows if r["within_final_cap_each_series"] and r["packets"]<=hi]
        near=[r for r in under if r["packets"]>=lo]
        selected[str(target)]={"bounds":[lo,hi],"under_cap":min(under,key=objective) if under else None,
                                "matched_band":min(near,key=objective) if near else None}
    return selected

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for s in ("master","labels","v4-models","v5-directory","v5-mixed-directory","output-dir"):p.add_argument("--"+s,type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    proto=json.loads((HERE/"protocol.json").read_text())
    grid=json.loads(b.PROTOCOL.read_text())["thresholds"]
    report5=json.loads((a.v5_directory/"replay_report.json").read_text())
    ver=json.loads((a.v5_directory/"verification.json").read_text())
    manifest=json.loads((a.labels/"label_manifest.json").read_text())
    mixed=a.v5_mixed_directory/"mixed_selection.json";newp=a.v5_directory/"hybrid_models.joblib"
    assert sha256(a.master)==report5["master_sha256"]
    assert sha256(a.v4_models)==report5["v4_models_sha256"]
    assert sha256(a.labels/"label_manifest.json")==report5["label_manifest_sha256"]
    assert sha256(newp)==ver["v5_artifact_sha256"]["hybrid_models.joblib"]
    assert sha256(mixed)==ver["mixed_artifact_sha256"]["mixed_selection.json"]
    experts=json.loads(mixed.read_text())["experts"]
    old=joblib.load(a.v4_models);new=joblib.load(newp)
    traces,coverage=v4.load_traces(a.master,manifest)
    with tempfile.TemporaryDirectory() as tmp:
        fn=load_native(tmp);nchecks=verify_native(fn);print("Native randomized parity:",nchecks,flush=True)
        prep=[attach_baselines(b.prepare(t,old,new)) for t in traces["validation"]]
        reactive=sum(int(a[0][3][-1]) for a in prep)
        selected={};n=0
        with (a.output_dir/"validation_candidates.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["family","id","gate","spec","packets","pre_violations","predictive_packets","within_final_cap_each_series"])
            w.writeheader()
            for fam in proto["families"]:
                rows=[]
                for i,spec in enumerate(specs(fam,proto,grid,experts)):
                    rs=[request(a,fam,spec,experts) for a in prep]
                    for gate in proto["candidate_gates_percent"]:
                        row={"family":fam,"id":i,"gate":gate,"spec":spec,**fast_metrics(fn,prep,rs,gate)}
                        rows.append(row);w.writerow({**row,"spec":json.dumps(spec,separators=(",",":"))});n+=1
                selected[fam]=select(rows,reactive,proto)
                print("selected",fam,len(rows),[(t,[(k, None if u is None else (u["packets"],u["pre_violations"])) for k,u in v.items() if k!="bounds"]) for t,v in selected[fam].items()],flush=True)
        selection={"status":proto["status"],"protocol_sha256":sha256(HERE/"protocol.json"),"validation_candidates_sha256":sha256(a.output_dir/"validation_candidates.csv"),
                   "validation_reactive_packets":reactive,"candidate_count":n,"mixed_experts":experts,"methods":selected}
        v4.write_json(a.output_dir/"frozen_selection.json",selection)
        # Freeze first, then replay validation and already-inspected test/external.
        frozen_sha=sha256(a.output_dir/"frozen_selection.json")
        report={"status":proto["status"],"protocol_sha256":selection["protocol_sha256"],"frozen_selection_sha256":frozen_sha,
                "master_sha256":sha256(a.master),"v4_models_sha256":sha256(a.v4_models),"v5_models_sha256":sha256(newp),
                "mixed_selection_sha256":sha256(mixed),"native_randomized_parity_checks":nchecks,"coverage":coverage,"replays":{}}
        checked=0
        for part in ("validation","test","external_candidate"):
            if part!="validation":prep=[attach_baselines(b.prepare(t,old,new)) for t in traces[part]]
            ref=full_replay(prep,"periodic_guard",{"age":16},experts,0)
            result={"reactive":ref,"methods":{}}
            for fam,fs in selected.items():
                cache={};out={}
                for target,v in fs.items():
                    out[target]={}
                    for typ in ("under_cap","matched_band"):
                        c=v[typ]
                        if c is None:out[target][typ]=None;continue
                        k=(c["id"],c["gate"])
                        if k not in cache:cache[k]=full_replay(prep,fam,c["spec"],experts,c["gate"])
                        m=cache[k]
                        if part=="validation":
                            for key in ("packets","pre_violations","predictive_packets"):assert c[key]==m["all"][key]
                            assert c["within_final_cap_each_series"]==m["within_final_cap_each_series"]
                            checked+=1
                        out[target][typ]=m
                result["methods"][fam]=out
            report["replays"][part]=result
            report["selected_validation_reference_checks"]=checked
            v4.write_json(a.output_dir/"replay_report.json",report)
            for fam,fs in result["methods"].items():
                print(part,fam,[(t,[(k,None if v is None else (v["all"]["packets"],v["all"]["pre_violations"])) for k,v in r.items()]) for t,r in fs.items()],flush=True)
            del prep
        assert sha256(a.output_dir/"frozen_selection.json")==frozen_sha
if __name__=="__main__":main()
