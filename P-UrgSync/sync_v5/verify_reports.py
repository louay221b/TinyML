"""Check accounting, optional credit invariant and validation-only choices."""
import argparse,json
from pathlib import Path
import budget_hybrid
from build_labels import sha256

def verify(d,dm):
    r=json.loads((d/"replay_report.json").read_text())
    sel=json.loads((d/"validation_selection.json").read_text())
    m=json.loads((dm/"mixed_report.json").read_text())
    ms=json.loads((dm/"mixed_selection.json").read_text())
    assert r["protocol_sha256"]==sha256(Path(__file__).with_name("protocol.json"))
    assert m["protocol_sha256"]==sha256(Path(__file__).with_name("mixed_protocol.json"))
    assert m["v5_report_sha256"]==sha256(d/"replay_report.json")
    assert m["v5_models_sha256"]==sha256(d/"hybrid_models.joblib")
    for name,x in sel["selected"].items():
        assert x["thresholds"]==r["thresholds"][name]
        for k in x["metrics"]["all"]:assert x["metrics"]["all"][k]==r["replays"]["validation"][name]["all"][k]
        assert x["metrics"]["within_final_cap_each_series"]
    assert m["experts"]==ms["experts"] and m["thresholds"]==ms["thresholds"]
    for k,v in ms["metrics"]["all"].items():assert m["replays"]["validation"]["10"]["all"][k]==v
    n=0;gated=0
    for report in (r,m):
        for part,methods in report["replays"].items():
            for name,v in methods.items():
                rec=v["all"];series=list(v["series"].values());sources=list(v["sources"].values())
                assert rec["packets"]==sum(rec[k] for k in ("reset_packets","guard_packets","heartbeat_packets","predictive_packets"))
                assert rec["rows"]==rec["decisions"]+rec["reset_packets"]
                assert rec["pre_violations"]==rec["guard_packets"]
                assert rec["post_violations"]==0
                for k in ("rows","packets","pre_violations","predictive_packets","shadow_packets","optional_limit","prefix_overrun_minutes","optional_cap_breach_minutes"):
                    assert rec[k]==sum(x[k] for x in series)==sum(x[k] for x in sources)
                assert v["within_final_cap_each_series"]==all(x["packets"]<=x["total_final_cap"] for x in series)
                if name not in ("hybrid_qat_no_gate","unlimited"):
                    assert all(x["predictive_packets"]<=x["optional_limit"] and x["optional_cap_breach_minutes"]==0 for x in series)
                    gated+=1
                n+=1
    for part,methods in m["replays"].items():
        reactive=r["replays"][part]["reactive"]["all"]
        for k in ("packets","pre_violations","reset_packets","guard_packets","heartbeat_packets"):
            assert methods["0"]["all"][k]==reactive[k]
    result={"method_partition_checks":n,"gated_cases":gated,"optional_prefix_invariant_verified":True,
            "mandatory_guard_not_blocked":True,"zero_budget_matches_reactive":True,"selection_matches_validation_replay":True,
            "v5_artifact_sha256":{f.name:sha256(f) for f in d.iterdir() if f.is_file() and f.name!="verification.json"},
            "mixed_artifact_sha256":{f.name:sha256(f) for f in dm.iterdir() if f.is_file()}}
    (d/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--directory",type=Path,required=True);p.add_argument("--mixed-directory",type=Path,required=True)
    a=p.parse_args();print(json.dumps(verify(a.directory,a.mixed_directory),indent=2))
