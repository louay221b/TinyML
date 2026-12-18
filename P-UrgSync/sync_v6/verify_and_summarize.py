"""Check frozen selection and replay accounting; emit compact comparison."""
import argparse,csv,itertools,json,math
from pathlib import Path
import matched_traffic as v6
from build_labels import sha256
from train_replay import write_json

def compact(m,ref):
    a=m["all"];r=ref["all"]
    return {"packets":a["packets"],"violations":a["pre_violations"],"overhead_percent":100*(a["packets"]-r["packets"])/r["packets"],
            "violation_reduction_percent":100*(r["pre_violations"]-a["pre_violations"])/r["pre_violations"] if r["pre_violations"] else None,
            "within_final_cap_each_series":m["within_final_cap_each_series"],
            "optional_packets":a["predictive_packets"],"prefix_overrun_minutes":a["prefix_overrun_minutes"]}

def pair(a,b,tol):
    dp=a["packets"]-b["packets"];dv=a["violations"]-b["violations"]
    return {"packet_delta":dp,"violation_delta":dv,"comparable":abs(dp)<=tol,
            "first_dominates":dp<=0 and dv<=0 and (dp<0 or dv<0),
            "second_dominates":dp>=0 and dv>=0 and (dp>0 or dv>0)}

def verify(folder):
    proto=json.loads((v6.HERE/"protocol.json").read_text())
    selection=json.loads((folder/"frozen_selection.json").read_text())
    report=json.loads((folder/"replay_report.json").read_text())
    assert selection["protocol_sha256"]==report["protocol_sha256"]==sha256(v6.HERE/"protocol.json")
    assert report["frozen_selection_sha256"]==sha256(folder/"frozen_selection.json")
    assert selection["validation_candidates_sha256"]==sha256(folder/"validation_candidates.csv")
    rows={f:[] for f in proto["families"]}
    with (folder/"validation_candidates.csv").open() as f:
        for row in csv.DictReader(f):
            for k in ("id","gate","packets","pre_violations","predictive_packets"):row[k]=int(row[k])
            row["within_final_cap_each_series"]=row["within_final_cap_each_series"]=="True"
            row["spec"]=json.loads(row["spec"]);rows[row["family"]].append(row)
    assert sum(map(len,rows.values()))==selection["candidate_count"]
    for fam,data in rows.items():
        assert v6.select(data,selection["validation_reactive_packets"],proto)==selection["methods"][fam]
    out={"status":proto["status"],"candidate_count":selection["candidate_count"],"native_parity_checks":report["native_randomized_parity_checks"],
         "selected_validation_reference_checks":report["selected_validation_reference_checks"],"partitions":{}}
    checks=0;final_fails=0;optional_breaches=0
    for part,pr in report["replays"].items():
        ref=pr["reactive"];R=ref["all"]["packets"];tol=R*25//10000
        q={"reactive":compact(ref,ref),"match_tolerance_packets":tol,"methods":{},"mixed_vs":{}}
        assert ref["all"]["predictive_packets"]==0
        for fam,vs in pr["methods"].items():
            q["methods"][fam]={}
            for target,d in vs.items():
                q["methods"][fam][target]={}
                for typ,m in d.items():
                    c=selection["methods"][fam][target][typ]
                    assert (m is None)==(c is None)
                    if m is None:q["methods"][fam][target][typ]=None;continue
                    a=m["all"];checks+=1
                    assert a["rows"]==ref["all"]["rows"] and a["decisions"]==ref["all"]["decisions"]
                    for sid,s in m["series"].items():
                        assert s["shadow_packets"]==ref["series"][sid]["packets"]
                        assert s["packets"]==sum(s[x] for x in ("reset_packets","guard_packets","heartbeat_packets","predictive_packets"))
                        assert s["pre_violations"]==s["guard_packets"] and s["post_violations"]==0
                        assert s["optional_limit"]==s["shadow_packets"]*c["gate"]//100
                        assert s["predictive_packets"]<=s["optional_limit"] and s["optional_cap_breach_minutes"]==0
                        assert s["total_final_cap"]==s["shadow_packets"]+s["optional_limit"]
                    assert m["within_final_cap_each_series"]==all(s["packets"]<=s["total_final_cap"] for s in m["series"].values())
                    for key,value in a.items():
                        if key=="max_prefix_overrun":assert value==max(s[key] for s in m["series"].values())
                        else:assert value==sum(s[key] for s in m["series"].values())
                    final_fails+=not m["within_final_cap_each_series"];optional_breaches+=a["optional_cap_breach_minutes"]
                    if part=="validation":
                        assert c["packets"]==a["packets"] and c["pre_violations"]==a["pre_violations"]
                        lo,hi=selection["methods"][fam][target]["bounds"]
                        assert a["packets"]<=hi and (typ!="matched_band" or a["packets"]>=lo)
                    q["methods"][fam][target][typ]=compact(m,ref)
        for target,md in q["methods"]["mixed"].items():
            q["mixed_vs"][target]={}
            for typ,m in md.items():
                if m is None:continue
                q["mixed_vs"][target][typ]={fam:pair(m,v[target][typ],tol) for fam,v in q["methods"].items() if fam!="mixed" and v[target][typ] is not None}
        out["partitions"][part]=q
    out["verification"]={"selection_minima_recomputed":True,"method_partition_replay_checks":checks,"final_cap_failed_cases":final_fails,"optional_prefix_breach_minutes":optional_breaches,
                         "source_sha256":{name:sha256(folder/name) for name in ["frozen_selection.json","validation_candidates.csv","replay_report.json"]}}
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--directory",type=Path,required=True);p.add_argument("--summary",type=Path,required=True)
    a=p.parse_args();out=verify(a.directory);write_json(a.summary,out);print(json.dumps(out["verification"],indent=2))
