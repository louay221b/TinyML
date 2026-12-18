"""Recompute validation selection and check final replay invariants."""
import argparse,csv,json
from pathlib import Path
import selective_tinyml as v7
from build_labels import sha256
from train_replay import write_json

def verify(folder):
    protocol=json.loads((v7.HERE/"protocol.json").read_text())
    sel=json.loads((folder/"frozen_selection.json").read_text())
    rep=json.loads((folder/"replay_report.json").read_text())
    assert sel["protocol_sha256"]==rep["protocol_sha256"]==sha256(v7.HERE/"protocol.json")
    assert rep["frozen_selection_sha256"]==sha256(folder/"frozen_selection.json")
    assert sel["validation_candidates_sha256"]==sha256(folder/"validation_candidates.csv")
    rows={f:[] for f in protocol["families"]}
    with (folder/"validation_candidates.csv").open() as f:
        for r in csv.DictReader(f):
            for k in ("id","gate","quota","packets","pre_violations","nn_calls","opportunities"):r[k]=int(r[k])
            r["spec"]=json.loads(r["spec"]);r["within_final_cap_each_series"]=r["within_final_cap_each_series"]=="True"
            rows[r["family"]].append(r)
    assert sum(map(len,rows.values()))==sel["candidate_count"]
    for fam,rr in rows.items():assert v7.select(rr,sel["validation_reactive_packets"],protocol)==sel["methods"][fam]
    assert sel["primary"]==sel["methods"]["selective_25"]["1"]["under_cap"]
    out={"status":protocol["status"],"candidate_count":sel["candidate_count"],"primary":sel["primary"],
         "randomized_parity_checks":rep["randomized_parity_checks"],"partitions":{}}
    n=0;fail=0;calls=0
    def check(m,ref,gate,quota):
        nonlocal n,fail
        n+=1
        for sid,r in m["series"].items():
            assert r["rows"]==ref["series"][sid]["rows"] and r["decisions"]==ref["series"][sid]["decisions"]
            assert r["shadow_packets"]==ref["series"][sid]["packets"]
            assert r["packets"]==sum(r[k] for k in ("reset_packets","heartbeat_packets","pre_violations","predictive_packets"))
            assert r["predictive_packets"]==r["proximity_packets"]+r["nn_packets"]
            assert r["opportunities"]==sum(r[k] for k in ("nn_calls","risk_skips","credit_skips","disabled_skips"))
            assert r["nn_packets"]<=r["nn_calls"]<=r["inference_limit"]==r["opportunities"]*quota//100
            assert r["predictive_packets"]<=r["optional_limit"]==r["shadow_packets"]*gate//100
            assert r["total_final_cap"]==r["shadow_packets"]+r["optional_limit"]
            assert r["optional_cap_breach_minutes"]==r["inference_cap_breach_minutes"]==r["post_violations"]==0
            if "do_mg_l" not in r["sensors"]:assert r["nn_calls"]==r["opportunities"]==0
        assert m["within_final_cap_each_series"]==all(r["packets"]<=r["total_final_cap"] for r in m["series"].values())
        for k,v in m["all"].items():
            vals=[r[k] for r in m["series"].values()]
            assert v==(max(vals) if k=="max_prefix_overrun" else sum(vals))
        fail+=not m["within_final_cap_each_series"]
    def compact(m,ref):
        x=m["all"];r=ref["all"]
        return {"packets":x["packets"],"violations":x["pre_violations"],"nn_calls":x["nn_calls"],"opportunities":x["opportunities"],
                "overhead_pct":100*(x["packets"]-r["packets"])/r["packets"],
                "reduction_pct":100*(r["pre_violations"]-x["pre_violations"])/r["pre_violations"] if r["pre_violations"] else None,
                "within_final_cap_each_series":m["within_final_cap_each_series"]}
    for part,p in rep["replays"].items():
        ref=p["reactive"];check(ref,ref,0,0)
        q={"reactive":compact(ref,ref),"methods":{},"primary_ablation":{},"traffic_match_tolerance_packets":ref["all"]["packets"]*25//10000}
        for fam,vs in p["methods"].items():
            q["methods"][fam]={}
            for t,d in vs.items():
                q["methods"][fam][t]={}
                for typ,m in d.items():
                    c=sel["methods"][fam][t][typ]
                    assert (m is None)==(c is None)
                    if m is None:q["methods"][fam][t][typ]=None;continue
                    check(m,ref,c["gate"],c["quota"])
                    if part=="validation":
                        for k in ("packets","pre_violations","nn_calls","opportunities"):assert c[k]==m["all"][k]
                    q["methods"][fam][t][typ]=compact(m,ref)
        assert p["primary_ablation"]["selective_direct"]==p["methods"]["selective_25"]["1"]["under_cap"]
        calls+=p["primary_ablation"]["selective_direct"]["all"]["nn_calls"]
        for name,m in p["primary_ablation"].items():
            check(m,ref,sel["primary"]["gate"],25 if name=="selective_direct" else 0 if name=="proximity_disabled_nn" else 100)
            q["primary_ablation"][name]={**compact(m,ref),"sources":{s:{k:r[k] for k in ("packets","pre_violations","nn_calls","opportunities")} for s,r in m["sources"].items()}}
        out["partitions"][part]=q
    out["verification"]={"recomputed_selection":True,"replay_accounting_checks":n,"failed_final_caps":fail,
                         "actual_direct_int8_invocation_parity_checks":calls,"optional_prefix_breaches":0,"inference_prefix_breaches":0,
                         "sha256":{name:sha256(folder/name) for name in ["frozen_selection.json","replay_report.json","validation_candidates.csv"]}}
    return out

if __name__=="__main__":
    pa=argparse.ArgumentParser();pa.add_argument("--directory",type=Path,required=True);pa.add_argument("--summary",type=Path,required=True)
    a=pa.parse_args();r=verify(a.directory);write_json(a.summary,r);print(json.dumps(r["verification"],indent=2))
