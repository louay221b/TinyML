"""Validate board CSV files against frozen evidence and consolidate timing.
Reproduce with Python 3, numpy, pandas, matplotlib. No sensor values or row
traces are exported. Run on the private benchmark and hardware archives.
"""
import argparse,hashlib,io,json,statistics
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

NAMES={0:"P-UrgSync V8",1:"No NN",2:"Risk only",3:"Always NN (same parameters)",4:"Reactive",5:"Always NN (calibrated)"}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(c,msg):
    if not c:raise ValueError(msg)
def main():
    a=argparse.ArgumentParser();a.add_argument("--evidence",type=Path,required=True);a.add_argument("--archives",type=Path,nargs=4,required=True);a.add_argument("--output",type=Path,required=True);a=a.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    m=json.loads((a.evidence/"manifest.json").read_text());runs=[];sources=[];board_list=[]
    for zp in a.archives:
        with ZipFile(zp) as z:
            check(z.testzip() is None,f"{zp}: corrupted ZIP")
            def read_suffix(s):
                names=[n for n in z.namelist() if n.endswith("/"+s)]
                check(len(names)==1,f"{zp}: ambiguous {s}")
                return z.read(names[0])
            sm=json.loads(read_suffix("board_summary.json"));bi=json.loads(read_suffix("board_info.json"))
            check(sm["status"]=="PASS" and sm["board"]==bi,"board summary failure/inconsistency")
            check(bi["model_sha256"]==m["model_sha256"] and bi["selection_sha256"]==m["selection_sha256"] and bi["cpu_mhz"]==240 and bi["idf_version"]=="v5.5.6" and bi["engine_bytes"]==664,"unexpected board / firmware")
            sources.append({"filename":zp.name,"sha256":sha(zp),"n_runs":len(sm["runs"])})
            board_list.append({"filename":zp.name,"board":bi,"kernel":sm["kernel"]})
            for r in sm["runs"]:
                mode,rep,split=r["mode"],r["run"],r["split"];d=m["splits"][split];expected=d["modes"][str(mode)]
                check(r==json.loads(read_suffix(f"{split}_mode{mode}_run{rep}.json")),"per-run summary mismatch")
                check(r["method"]==m["modes"][str(mode)] and r["model_sha256"]==m["model_sha256"] and r["selection_sha256"]==m["selection_sha256"],"unexpected run")
                ref=a.evidence/f"{split}_mode{mode}.csv"; inp=a.evidence/f"{split}_input.csv"
                check(sha(ref)==expected["sha256"]==r["evidence_sha256"] and sha(inp)==d["input_sha256"],"evidence hash mismatch")
                ex=pd.read_csv(ref);x=pd.read_csv(inp);raw=read_suffix(f"{split}_mode{mode}_run{rep}.csv");b=pd.read_csv(io.BytesIO(raw))
                check(len(b)==len(ex)==len(x)==d["rows"]==r["rows"],"wrong row count")
                check(b.timestamp_utc.equals(x.timestamp_utc) and np.array_equal(b.seq,np.arange(len(b))),"timestamp/sequence mismatch")
                for c in ["action","called","opportunity","violation","shadow","optional"]:
                    check(b[c].equals(ex[c]),f"{split} {mode} {rep} {c} mismatch")
                gap=float(np.abs(b.score-ex.score).max())
                check(np.isfinite(gap) and gap<=1e-6 and r["row_mismatches"]==r["score_mismatches_gt_1e_6"]==0,"parity error")
                check(all(r[k]==v for k,v in expected["metrics"].items()),"deterministic summary mismatch")
                # Recalculate counts and prefix-credit constraints directly from CSV.
                pol=m["policies"][str(mode)]
                packets=(b.action!=0).cumsum();calls=b.called.cumsum();opp=b.opportunity.cumsum()
                optional=b.action.isin([4,6]).cumsum()
                check(optional.equals(b.optional),"optional prefix mismatch")
                credit=(b.shadow*pol["gate"])//100;excess=(packets-b.shadow-credit).clip(lower=0)
                metrics=dict(packets=int(packets.iloc[-1]),nn_calls=int(calls.iloc[-1]),opportunities=int(opp.iloc[-1]),
                    pre_violations=int(b.violation.sum()),shadow_packets=int(b.shadow.iloc[-1]),optional_packets=int(optional.iloc[-1]),
                    optional_cap_breaches=int((optional>credit).sum()),inference_cap_breaches=int((calls>(opp*pol["quota"])//100).sum()),
                    total_overrun_rows=int((excess>0).sum()),max_overrun=int(excess.max()))
                check(all(r[k]==v for k,v in metrics.items()),"CSV counters mismatch")
                check((b.decision_us>=0).all(),"negative latency")
                for key,series in [("decision_us",b.decision_us),("with_inference_us",b.loc[b.called==1,"decision_us"]),("without_inference_us",b.loc[b.called==0,"decision_us"])]:
                    t=r[key];check(t["n"]==len(series),"timing count mismatch")
                    if len(series):check(t["median"]==series.median() and t["p95"]==np.quantile(series,.95,method="inverted_cdf") and t["max"]==series.max(),"timing summary mismatch")
                    else:check(t["median"] is None and t["p95"] is None and t["max"] is None,"empty timing stats")
                data=dict(dataset="Oman" if split=="test" else "GAIN",split=split,mode=mode,method=NAMES[mode],repeat=rep,rows=len(b),**metrics,
                          history_max=r["history_max"],min_free_heap=r["min_free_heap"],score_error_max=gap,
                          decision_median_us=r["decision_us"]["median"],decision_p95_us=r["decision_us"]["p95"],decision_max_us=r["decision_us"]["max"],
                          decision_sum_us=int(b.decision_us.sum()),decision_mean_us=float(b.decision_us.mean()),
                          inference_decision_median_us=r["with_inference_us"]["median"],inference_decision_p95_us=r["with_inference_us"]["p95"],
                          no_inference_decision_median_us=r["without_inference_us"]["median"],
                          board_row_csv_sha256=hashlib.sha256(raw).hexdigest())
                runs.append(data)
    rr=pd.DataFrame(runs).sort_values(["split","mode","repeat"])
    check(set(zip(rr.split,rr["mode"],rr.repeat))=={(s,mode,r) for s in ("test","external") for mode in range(6) for r in range(1,4)} and len(rr)==36,"missing/duplicate run")
    rr.to_csv(a.output/"verified_runs.csv",index=False)
    rows=[]
    for (split,mode),g in rr.groupby(["split","mode"]):
        row={k:g.iloc[0][k] for k in ["dataset","split","mode","method","rows","packets","pre_violations","nn_calls","opportunities","optional_packets","shadow_packets","optional_cap_breaches","inference_cap_breaches","total_overrun_rows","max_overrun"]}
        row.update(repetitions=len(g),verified_decisions=int(g.rows.sum()),score_error_max=float(g.score_error_max.max()),
                   decision_median_us=float(g.decision_median_us.median()),decision_p95_us=float(g.decision_p95_us.median()),worst_decision_us=int(g.decision_max_us.max()),
                   decision_sum_ms=float(g.decision_sum_us.median()/1000),decision_sum_min_ms=float(g.decision_sum_us.min()/1000),decision_sum_max_ms=float(g.decision_sum_us.max()/1000),
                   decision_mean_us=float(g.decision_mean_us.median()),inference_decision_median_us=float(g.inference_decision_median_us.median()) if g.inference_decision_median_us.notna().any() else None,
                   min_free_heap=int(g.min_free_heap.min()))
        rows.append(row)
    agg=pd.DataFrame(rows).sort_values(["split","mode"])
    agg.to_csv(a.output/"summary.csv",index=False)
    records={}
    for name,g in agg.groupby("dataset"):
        g=g.set_index("mode");p=g.loc[0];q=g.loc[5];r=g.loc[4]
        records[name]={"vs_always_calibrated":{
            "inference_reduction_percent":100*(1-p.nn_calls/q.nn_calls),
            "median_latency_reduction_percent":100*(1-p.decision_median_us/q.decision_median_us),
            "p95_latency_reduction_percent":100*(1-p.decision_p95_us/q.decision_p95_us),
            "cumulative_decision_time_reduction_percent":100*(1-p.decision_sum_ms/q.decision_sum_ms),
            "packet_difference":int(p.packets-q.packets),"exceedance_difference":int(p.pre_violations-q.pre_violations),
            "traffic_match_tolerance_packets":int(np.floor(r.packets*.0025)),
            "traffic_matched":bool(abs(p.packets-q.packets)<=np.floor(r.packets*.0025))},
            "vs_reactive":{"packet_difference":int(p.packets-r.packets),"packet_overhead_percent":100*(p.packets/r.packets-1),"exceedance_reduction_percent":100*(1-p.pre_violations/r.pre_violations)},
            "vs_no_nn":{"packet_difference":int(p.packets-g.loc[1].packets),"exceedance_difference":int(p.pre_violations-g.loc[1].pre_violations)},
            "vs_always_same":{"inference_reduction_percent":100*(1-p.nn_calls/g.loc[3].nn_calls),"packet_difference":int(p.packets-g.loc[3].packets),"exceedance_difference":int(p.pre_violations-g.loc[3].pre_violations)},
            "vs_all_observations_packet_reduction_percent":100*(1-p.packets/p.rows)}
    result={"status":"PASS","runs":len(rr),"rows_checked":int(rr.rows.sum()),"max_score_error":float(rr.score_error_max.max()),"model_sha256":m["model_sha256"],"selection_sha256":m["selection_sha256"],"input_archives":sources,"board_sessions":board_list,"comparisons":records,
            "notes":["Three technical repeats of identical observations per mode/split.","Reported medians are medians of three per-run summaries; total compute time is sum of measured decision latencies per run, then median across runs.","No physical energy or actual radio traffic measured."]}
    (a.output/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(agg[["dataset","mode","packets","pre_violations","nn_calls","decision_median_us","decision_p95_us","decision_sum_ms","decision_sum_min_ms","decision_sum_max_ms"]].to_string(index=False))
    print(json.dumps(records,indent=2));print("PASS",len(rr),int(rr.rows.sum()),rr.score_error_max.max())
if __name__=="__main__":main()
