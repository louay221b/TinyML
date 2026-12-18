"""Verify locked selection and replay arithmetic from saved reports."""
import argparse
import json
from pathlib import Path
import hashlib

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(directory):
    r=json.loads((directory/"replay_report.json").read_text())
    s=json.loads((directory/"validation_selection.json").read_text())
    assert digest(Path(__file__).with_name("protocol.json"))==r["protocol_sha256"]
    for name,candidates in s["candidates"].items():
        eligible=[]
        for candidate in candidates:
            flag=all(m["packets"]<=s["per_source_validation_packet_caps"][src]+1e-10
                     for src,m in candidate["metrics"]["sources"].items())
            assert flag==candidate["within_cap_each_source"]
            if flag:eligible.append(candidate)
        expected=min(eligible,key=lambda x:(x["metrics"]["all"]["pre_violations"],x["metrics"]["all"]["packets"],
                           -(x["policy"]["threshold"] or 0),-(x["policy"]["period"] or 99)))
        assert expected==s["selected"][name]
        assert expected["policy"]==r["policies"][name]
        assert expected["metrics"]["all"]==r["replays"]["validation"][name]["all"]
    checks=0
    for part,methods in r["replays"].items():
        full=methods["full"]["all"]
        assert full["packets"]==full["rows"]
        assert full["post_violations"]==0
        for name,rec in methods.items():
            m=rec["all"];src=rec["sources"];series=rec["series"]
            assert m["rows"]==full["rows"] and m["decisions"]==full["decisions"]
            assert m["rows"]==m["decisions"]+m["reset_packets"]
            assert m["packets"]==sum(m[k] for k in ("reset_packets","guard_packets","heartbeat_packets","periodic_packets","predictive_packets"))
            for k in ("rows","decisions","packets","pre_violations","post_violations","reset_packets","predictive_packets"):
                assert m[k]==sum(v[k] for v in src.values())==sum(v[k] for v in series.values())
            if r["policies"][name]["kind"]!="periodic":
                assert m["post_violations"]==0
            assert 0<=m["pre_violations"]<=m["decisions"]
            assert 0<=m["packets"]<=m["rows"]
            checks+=1
    assert set(r["replays"]["external_candidate"]["reactive"]["sources"])=={"ku_mwq"}
    assert "do_mg_l" not in r["context_metrics"]["external_candidate"]
    result={"fixed_validation_selection_verified":True,"method_partition_checks":checks,
            "guard_post_violations_zero":True,"series_source_total_counts_verified":True,
            "external_ku_excluded_from_training_and_selection_by_scope":True,
            "source_hashes":{p.name:digest(p) for p in directory.iterdir() if p.is_file() and p.name!="verification.json"}}
    (directory/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--directory",type=Path,required=True)
    print(json.dumps(verify(p.parse_args().directory),indent=2))
