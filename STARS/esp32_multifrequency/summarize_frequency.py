"""Strict independent parity and timing audit of physical ESP32 frequency runs.
Requires a completed folder for each 80/160/240 MHz and selected split.
Outputs aggregate CSV/JSON only; raw row logs remain private.
"""
import argparse,csv,hashlib,json,math,statistics
from pathlib import Path
from run_board import HERE,check,hash_,stats,save_json,EXPECTED_KEYS,ROW_KEYS,TRANSPORT,ROW_BATCH_SIZE,UART_BAUD
from run_frequency import FREQS,verify_config,expected_hashes

MODES=(0,5)
NAMES={0:"STARS",5:"Always NN (calibrated)"}
SPLITS={"test":"Oman","external":"GAIN"}

def read_json(path):return json.loads(path.read_text(encoding="utf-8"))
def check_board(b,m,freq):
    check(b["cpu_mhz"]==freq and b["idf_version"]!="DESKTOP","Unexpected board configuration")
    check(b["model_sha256"]==m["model_sha256"] and b["selection_sha256"]==m["selection_sha256"],"Model or selection mismatch")
def csv_write(path,rows):
    check(bool(rows),"Empty results")
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def same_stats(a,b):
    check(a.keys()==b.keys(),f"Different timing fields: {a.keys()} vs {b.keys()}")
    for k,v in a.items():
        if v is None:check(b[k] is None,"Timing null mismatch")
        elif isinstance(v,float):check(math.isclose(v,b[k],rel_tol=1e-12,abs_tol=1e-9),f"Timing {k} mismatch")
        else:check(v==b[k],f"Timing {k} mismatch")

def audit_run(path,split,freq,mode,rep,r,m,d):
    exp=d["modes"][str(mode)]
    refs=HERE/"evidence"/f"{split}_mode{mode}.csv"
    inputs=HERE/"evidence"/f"{split}_input.csv"
    check(hash_(refs)==exp["sha256"]==r["evidence_sha256"] and hash_(inputs)==d["input_sha256"],"Evidence hash mismatch")
    check(r["split"]==split and r["mode"]==mode and r["run"]==rep and r["cpu_mhz"]==freq,"Wrong run identity")
    check(r.get("transport")==TRANSPORT and r.get("row_batch_size")==ROW_BATCH_SIZE,"Wrong replay transport")
    check(r["model_sha256"]==m["model_sha256"] and r["selection_sha256"]==m["selection_sha256"],"Run identity hash mismatch")
    check_board(r["board_before"],m,freq);check_board(r["board_after"],m,freq)
    check(r["row_mismatches"]==r["score_mismatches_gt_1e_6"]==0,"Runner reported parity failure")
    check(all(r[k]==v for k,v in exp["metrics"].items()),"Deterministic summary mismatch")
    with_nn=[];without_nn=[];n=0;gap=0.0;packets=calls=violations=opps=optional=shadow=0
    data=path/f"{split}_mode{mode}_run{rep}.csv"
    pol=m["policies"][str(mode)];overruns=max_overrun=opt_bad=nn_bad=0
    from itertools import zip_longest
    with data.open(newline="",encoding="utf-8") as b,refs.open(newline="",encoding="utf-8") as e,inputs.open(newline="",encoding="utf-8") as x:
        for br,er,xr in zip_longest(csv.DictReader(b),csv.DictReader(e),csv.DictReader(x)):
            check(br is not None and er is not None and xr is not None,"Unexpected CSV length")
            check(int(br["seq"])==n and br["timestamp_utc"]==xr["timestamp_utc"],f"Sequence or timestamp error: {n}")
            for k in EXPECTED_KEYS:
                if k!="score":check(int(br[k])==int(er[k]),f"Row parity {k} at {n}")
            score=float(br["score"]);gap=max(gap,abs(score-float(er["score"])))
            check(math.isfinite(score) and gap<=1e-6,f"Score mismatch at {n}")
            us=int(br["decision_us"]);check(us>=0,"Negative duration")
            called=int(br["called"]);action=int(br["action"]);opp=int(br["opportunity"]);vio=int(br["violation"])
            (with_nn if called else without_nn).append(us);n+=1
            packets+=action!=0;calls+=called;opps+=opp;violations+=vio
            optional+=action in (4,6);shadow=int(br["shadow"])
            check(optional==int(br["optional"]),"Optional prefix mismatch")
            credit=shadow*pol["gate"]//100
            over=max(0,packets-shadow-credit)
            overruns+=over>0;max_overrun=max(max_overrun,over)
            opt_bad+=optional>credit;nn_bad+=calls>opps*pol["quota"]//100
    check(n==d["rows"]==r["rows"],"Row count mismatch")
    metrics={"packets":packets,"nn_calls":calls,"pre_violations":violations,"opportunities":opps,"optional_packets":optional,"shadow_packets":shadow,
             "optional_cap_breaches":opt_bad,"inference_cap_breaches":nn_bad,"total_overrun_rows":overruns,"max_overrun":max_overrun}
    check(all(r[k]==v for k,v in metrics.items()),"Recomputed counter mismatch")
    total=stats(with_nn+without_nn)
    same_stats(total,r["decision_us"]);same_stats(stats(with_nn),r["with_inference_us"]);same_stats(stats(without_nn),r["without_inference_us"])
    check(math.isclose(gap,r["max_score_gap"],rel_tol=1e-9,abs_tol=1e-12),"Score gap disagreement")
    return {"dataset":SPLITS[split],"split":split,"cpu_mhz":freq,"mode":mode,"method":NAMES[mode],"repeat":rep,"rows":n,
            **metrics,"score_error_max":gap,"decision_median_us":total["median"],"decision_p95_us":total["p95"],"decision_max_us":total["max"],
            "decision_sum_us":total["sum"],"decision_mean_us":total["mean"],"inference_decision_median_us":stats(with_nn)["median"],
            "no_inference_decision_median_us":stats(without_nn)["median"],"min_free_heap":r["min_free_heap"],"row_csv_sha256":hash_(data)}

def aggregate(runs):
    out=[]
    for split in SPLITS:
        for freq in FREQS:
            for mode in MODES:
                g=[r for r in runs if (r["split"],r["cpu_mhz"],r["mode"])==(split,freq,mode)]
                if not g:continue
                check(len(g)==3 and {a["repeat"] for a in g}=={1,2,3},"Incomplete repetition group")
                a=g[0]; med=lambda k:statistics.median([q[k] for q in g])
                out.append({k:a[k] for k in ("dataset","split","cpu_mhz","mode","method","rows","packets","pre_violations","nn_calls","opportunities","optional_cap_breaches","inference_cap_breaches","total_overrun_rows","max_overrun")}|
                    {"repetitions":3,"verified_decisions":sum(q["rows"] for q in g),
                     "decision_median_us":med("decision_median_us"),"decision_p95_us":med("decision_p95_us"),
                     "decision_sum_ms":med("decision_sum_us")/1000,
                     "decision_sum_min_ms":min(q["decision_sum_us"] for q in g)/1000,
                     "decision_sum_max_ms":max(q["decision_sum_us"] for q in g)/1000,
                     "worst_decision_us":max(q["decision_max_us"] for q in g),"score_error_max":max(q["score_error_max"] for q in g),
                     "min_free_heap":min(q["min_free_heap"] for q in g)})
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=HERE/"results_multifrequency_v2")
    p.add_argument("--split",choices=["test","external","all"],default="all")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    check(not a.output.exists(),"New summary output directory required")
    splits=list(SPLITS) if a.split=="all" else [a.split]
    manifest=read_json(HERE/"evidence/manifest.json")
    hashes=expected_hashes(); runs=[]; sessions=[]; configs={}; versions=set()
    for split in splits:
        d=manifest["splits"][split]
        for freq in FREQS:
            path=a.input/f"{split}_{freq}MHz"; session=read_json(path/"session.json")
            check(session["status"]=="PASS" and session["split"]==split and session["cpu_mhz"]==freq and session["modes"]==list(MODES) and session["repeat"]==3,"Incomplete or wrong session")
            check(session.get("transport")==TRANSPORT and session.get("row_batch_size")==ROW_BATCH_SIZE and session.get("runner_sha256")==hash_(HERE/"run_board.py"),"Mixed runner/transport; repeat in a fresh output directory")
            build=read_json(path/"build_manifest.json");conf=path/"sdkconfig"
            vals,norm=verify_config(conf,freq)
            check(build["cpu_config_mhz"]==freq and build["target"]=="esp32" and build["pm_enabled"] is False,"Wrong build configuration")
            check(build["firmware_files_sha256"]==hashes and build["sdkconfig_sha256"]==hash_(conf) and build["non_frequency_config_sha256"]==norm,"Firmware/configuration mismatch")
            smoke=read_json(path/"smoke.json")
            check(smoke["status"]=="PASS" and smoke["modes_checked"]==6,"Smoke did not pass")
            check_board(smoke["info"],manifest,freq)
            rp=path/"replay";sm=read_json(rp/"board_summary.json");bi=read_json(rp/"board_info.json")
            check(sm["status"]=="PASS" and sm["board"]==bi,"Replay did not pass")
            check_board(bi,manifest,freq)
            check(bi["idf_version"]==smoke["info"]["idf_version"] and bi["idf_version"] in build["idf_cli_version"],"Different IDF versions")
            versions.add(bi["idf_version"])
            req=read_json(rp/"request.json")
            check(req["cpu_mhz"]==freq and req["split"]==split and req["modes"]==list(MODES) and req["repeat"]==3 and req["baud"]==UART_BAUD and req.get("transport")==TRANSPORT and req.get("row_batch_size")==ROW_BATCH_SIZE and req.get("runner_sha256")==session["runner_sha256"],"Wrong replay request")
            check(len(sm["runs"])==6 and {(r["mode"],r["run"]) for r in sm["runs"]}=={(m,i) for m in MODES for i in (1,2,3)},"Missing or duplicate runs")
            check([(r["mode"],r["run"]) for r in sm["runs"]]==[(0,1),(5,1),(5,2),(0,2),(0,3),(5,3)],"Wrong alternating order")
            for r in sm["runs"]:
                mode,rep=r["mode"],r["run"];file=rp/f"{split}_mode{mode}_run{rep}.json"
                check(read_json(file)==r,"Per-run JSON mismatch")
                runs.append(audit_run(rp,split,freq,mode,rep,r,manifest,d))
            configs[(split,freq)]={k:v for k,v in vals.items() if "DEFAULT_CPU_FREQ" not in k}
            sessions.append({"split":split,"cpu_mhz":freq,"build":build,"board":bi,"smoke_status":smoke["status"],"board_summary_sha256":hash_(rp/"board_summary.json")})
            print(f"{SPLITS[split]} {freq} MHz: 6 runs verified",flush=True)
    check(len(versions)==1,"Different ESP-IDF versions: invalid controlled comparison")
    base_cfg=next(iter(configs.values()))
    for key,cfg in configs.items():
        differences=[k for k in sorted(set(base_cfg)|set(cfg)) if base_cfg.get(k)!=cfg.get(k)]
        check(not differences,f"Non-clock configuration differs for {key}: {differences}")
    agg=aggregate(runs);cmp=[]
    for split in splits:
        for freq in FREQS:
            x=next(q for q in agg if q["split"]==split and q["cpu_mhz"]==freq and q["mode"]==0)
            y=next(q for q in agg if q["split"]==split and q["cpu_mhz"]==freq and q["mode"]==5)
            cmp.append({"dataset":x["dataset"],"cpu_mhz":freq,"STARS_median_us":x["decision_median_us"],"Always_NN_median_us":y["decision_median_us"],
                     "latency_reduction_percent":100*(1-x["decision_median_us"]/y["decision_median_us"]),
                     "STARS_p95_us":x["decision_p95_us"],"Always_NN_p95_us":y["decision_p95_us"],
                     "STARS_sum_ms":x["decision_sum_ms"],"Always_NN_sum_ms":y["decision_sum_ms"],
                     "time_reduction_percent":100*(1-x["decision_sum_ms"]/y["decision_sum_ms"]),
                     "STARS_calls":x["nn_calls"],"Always_NN_calls":y["nn_calls"],
                     "STARS_updates":x["packets"],"Always_NN_updates":y["packets"],"STARS_exceedances":x["pre_violations"],"Always_NN_exceedances":y["pre_violations"]})
    a.output.mkdir(parents=True,exist_ok=False)
    csv_write(a.output/"verified_runs.csv",runs);csv_write(a.output/"summary.csv",agg);csv_write(a.output/"frequency_comparison.csv",cmp)
    save_json(a.output/"verification.json",{"status":"PASS","scope":"Physical replay timing; configured CPU frequency, no direct electrical energy or runtime oscillator measurement","splits":splits,"runs":len(runs),"decisions_checked":sum(r["rows"] for r in runs),"max_score_error":max(r["score_error_max"] for r in runs),"same_non_cpu_frequency_sdkconfig":True,"transport":TRANSPORT,"row_batch_size":ROW_BATCH_SIZE,"runner_sha256":hash_(HERE/"run_board.py"),"sessions":sessions,"comparisons":cmp})
    print(json.dumps(cmp,indent=2),flush=True)
    print("PASS. Send the summary and raw results folders privately.",flush=True)
if __name__=="__main__":main()
