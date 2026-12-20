"""Independent primary path/accounting reconstruction, with private board seed export.
Does not alter trained model, validation selection or policies.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from run_v8 import load_traces,sha,q_predict,FEATURES,P,PROTO,B,EPS
def check(a):
    directory=a.directory
    freeze=json.loads((directory/"frozen_selection.json").read_text())
    report=json.loads((directory/"replay_report.json").read_text())
    model=json.loads((directory/"do_model.json").read_text())
    assert freeze["protocol_sha256"]==sha(PROTO)==report["protocol_sha256"]
    assert freeze["model_sha256"]==sha(directory/"do_model.json")==report["model_sha256"]
    assert freeze["candidate_sha256"]==sha(directory/"validation_candidates.csv")
    assert sha(directory/"frozen_selection.json")==report["frozen_selection_sha256"]
    cand=pd.read_csv(directory/"validation_candidates.csv");assert len(cand)==freeze["candidate_count"]
    R=freeze["validation_reactive_packets"]
    # Independently reconstruct each frozen validation selection from the candidate file.
    nselect=0
    for family,targets in freeze["methods"].items():
        d=cand[cand.family.eq(family)].copy()
        d["gate"]=d.spec.map(lambda s:json.loads(s)["gate"])
        d=d[d.final_ok].sort_values(["pre_violations","packets","nn_calls","gate","id"])
        for target,choices in targets.items():
            lo,hi=choices["bounds"]
            assert hi==R+math.floor(float(target)*R/100) and lo==R+math.ceil((float(target)-P["match_tolerance_pp"])*R/100)
            for name,subset in [("under_cap",d[d.packets.le(hi)]),("matched_band",d[d.packets.between(lo,hi)])]:
                c=choices[name]
                if subset.empty:assert c is None
                else:
                    z=subset.iloc[0];assert z.id==c["id"] and json.loads(z.spec)==c["spec"]
                    assert all(int(z[k])==c[k] for k in ["packets","pre_violations","nn_calls","opportunities"])
                nselect+=1
    assert freeze["primary"]==freeze["methods"]["selective_25"]["1"]["under_cap"]
    s=freeze["primary"]["spec"];assert s["mode"]==5 and s["quota"]==25
    traces=load_traces(a.measurements)
    verification={"status":"PASS","selection_checks":nselect,"partitions":{}}
    for part in ["validation","test","external"]:
        tr=traces[part][0];t=tr.ts;x=tr.x;r=tr.reset.astype(bool)
        saved=pd.read_csv(directory/f"primary_trace_{part}.csv")
        assert np.array_equal(saved.timestamp_utc,tr.stamp)
        # Separate replay implementation, local time-window slicing, baseline
        # and actual history maintained from the trace without lookup tables.
        last=ref=start=left=0;shadow=packets=optional=calls=opp=viol=overruns=maxover=0
        actions=[];called=[];scores=[];opps=[];shadows=[];ages=[];pres=[];optionals=[]
        for i in range(len(t)):
            call=op=act=0;score=-1.;age=0
            if r[i]:
                start=left=i;ref=i;shadow+=1;act=1;err=np.zeros(3)
            else:
                if (abs(x[i]-x[ref])>B+EPS).any() or t[i]-t[ref]>=900:
                    shadow+=1;ref=i
                age=int(t[i]-t[last]);err=abs(x[i]-x[last])
                bad=bool((err>B+EPS).any());viol+=int(bad)
                if bad:act=2
                elif age>=900:act=3
                else:
                    while left<i and t[left]<t[i]-300:left+=1
                    credit=shadow*s["gate"]//100
                    if t[i]-t[start]>=300 and left<i and optional+1<=credit and packets+1<=shadow+credit:
                        if float(max(err/B))>=s["prox"]:act=4
                        else:
                            op=1;opp+=1
                            risk=np.float32(max(err[2],abs(x[i,2]-x[left,2]))/B[2])
                            if risk>=np.float32(s["risk"]) and calls+1<=opp*s["quota"]//100:
                                h=x[left:i+1,2]
                                f=np.array([[x[i,2],h.mean(),h.std(),(x[i,2]-x[left,2])/((t[i]-t[left])/60),x[i,2]-x[last,2],age/60]])
                                score=float(np.float32(q_predict(f,model)[0]));call=1;calls+=1
                                if score>=np.float32(s["threshold"]):act=6
            if act:
                packets+=1;last=i
                if act in [4,6]:optional+=1
            credit=shadow*s["gate"]//100;excess=packets-shadow-credit
            assert optional<=credit and calls<=opp*s["quota"]//100
            if excess>0:overruns+=1;maxover=max(maxover,excess)
            actions.append(act);called.append(call);scores.append(score);opps.append(op);shadows.append(shadow);ages.append(age);pres.append(err);optionals.append(optional)
        np.testing.assert_array_equal(actions,saved.action)
        np.testing.assert_array_equal(ages,saved.age_s)
        np.testing.assert_allclose(np.asarray(pres),saved[["pre_temperature","pre_ph","pre_do"]],atol=1e-12,rtol=0)
        z=report["replays"][part]["primary_ablation"]["selective_25"]["metrics"]
        actual={"packets":packets,"pre_violations":viol,"nn_calls":calls,"opportunities":opp,"optional_packets":optional,"shadow_packets":shadow,"total_overrun_rows":overruns,"max_overrun":maxover}
        assert all(z[k]==v for k,v in actual.items()),(part,z,actual)
        dt=np.r_[0,np.diff(t)];dt[r]=0
        seed=pd.DataFrame({"timestamp_utc":tr.stamp,"segment_reset":r.astype(int),"elapsed_s":dt,
                           "temperature_c":x[:,0],"ph":x[:,1],"do_mg_l":x[:,2],"expected_action":actions,"expected_called":called,
                           "expected_score":scores,"expected_opportunity":opps,"shadow_packets":shadows,"optional_packets_prefix":optionals})
        p=directory/f"board_seed_{part}.csv";seed.to_csv(p,index=False)
        verification["partitions"][part]={"rows_independently_verified":len(t),**actual,"seed_sha256":sha(p)}
    return verification
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--measurements",type=Path,required=True);p.add_argument("--directory",type=Path,required=True);a=p.parse_args()
    o=check(a); print(json.dumps(o,indent=2))
