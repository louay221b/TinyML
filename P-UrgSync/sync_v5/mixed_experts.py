"""V5.1 validation-only heterogeneous experts, fixed-parameter budget sensitivity."""
import argparse,json
from pathlib import Path
import joblib
import budget_hybrid as b
import train_replay as v4
from build_labels import sha256
PROTOCOL=Path(__file__).with_name("mixed_protocol.json")

def choose(prep,prev,proto):
    experts=proto["experts"]
    def key(m,e,t):
        return (not m["within_final_cap_each_series"],m["all"]["pre_violations"],m["all"]["packets"],
                tuple(experts.index(e[s]) for s in b.SENSORS),tuple(-t[s] for s in b.SENSORS))
    seeds=[]
    for k in experts:
        e={s:k for s in b.SENSORS};t=prev["selected"][k]["thresholds"]
        seeds.append((e,t,b.replay(prep,e,t)))
    e,t,m=min(seeds,key=lambda z:key(z[2],z[0],z[1]))
    initial={"experts":e.copy(),"thresholds":t.copy(),"metrics":m}
    grid=json.loads(b.PROTOCOL.read_text())["thresholds"];history=[]
    for sweep in range(2):
        before=(e.copy(),t.copy())
        for s in b.SENSORS:
            candidates=[]
            for k in experts:
                g=grid["linear" if k=="linear" else "classifier" if k=="nn_int8" else "residual"]
                for threshold in sorted(set(g+([t[s]] if k==e[s] else []))):
                    ep={**e,s:k};tp={**t,s:threshold};rec=b.replay(prep,ep,tp)
                    candidates.append((ep,tp,rec))
                    history.append({"sweep":sweep,"sensor":s,"experts":ep,"thresholds":tp,"packets":rec["all"]["packets"],
                      "violations":rec["all"]["pre_violations"],"feasible":rec["within_final_cap_each_series"]})
            e,t,m=min(candidates,key=lambda z:key(z[2],z[0],z[1]))
        if (e,t)==before:break
    assert m["within_final_cap_each_series"] and key(m,e,t)<=key(initial["metrics"],initial["experts"],initial["thresholds"])
    return {"initial":initial,"experts":e,"thresholds":t,"metrics":m,"history":history}

def main():
    p=argparse.ArgumentParser()
    for s in ("master","labels","v4-models","v5-directory","output-dir"):p.add_argument("--"+s,type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    proto=json.loads(PROTOCOL.read_text());manifest=json.loads((a.labels/"label_manifest.json").read_text())
    prev=json.loads((a.v5_directory/"validation_selection.json").read_text())
    source_report=json.loads((a.v5_directory/"replay_report.json").read_text())
    assert sha256(a.v4_models)==source_report["v4_models_sha256"]
    assert sha256(a.labels/"label_manifest.json")==source_report["label_manifest_sha256"]
    assert sha256(a.master)==source_report["master_sha256"]
    old=joblib.load(a.v4_models);new=joblib.load(a.v5_directory/"hybrid_models.joblib")
    traces,coverage=v4.load_traces(a.master,manifest)
    val=[b.prepare(t,old,new) for t in traces["validation"]]
    sel=choose(val,prev,proto);v4.write_json(a.output_dir/"mixed_selection.json",sel)
    print("selected",sel["experts"],sel["thresholds"],sel["metrics"]["all"],flush=True)
    report={"status":proto["status"],"protocol_sha256":sha256(PROTOCOL),"v5_report_sha256":sha256(a.v5_directory/"replay_report.json"),
            "v5_models_sha256":sha256(a.v5_directory/"hybrid_models.joblib"),"experts":sel["experts"],"thresholds":sel["thresholds"],"replays":{}}
    for part in ("validation","test","external_candidate"):
        prep=val if part=="validation" else [b.prepare(t,old,new) for t in traces[part]]
        result={str(p):b.replay(prep,sel["experts"],sel["thresholds"],percent=p,detail=True) for p in proto["sensitivity"]}
        result["unlimited"]=b.replay(prep,sel["experts"],sel["thresholds"],gated=False,detail=True)
        report["replays"][part]=result
        if part=="validation":del val
        del prep
        v4.write_json(a.output_dir/"mixed_report.json",report)
        for k,r in result.items():
            v=r["all"];print(part,k,v["packets"],v["pre_violations"],v["predictive_packets"],v["prefix_overrun_minutes"],r["within_final_cap_each_series"],flush=True)

if __name__=="__main__":main()
