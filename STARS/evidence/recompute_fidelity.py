"""Reproduce frozen V8 MAE, RMSE and idealized time-average AoI.

Example:
python recompute_fidelity.py --v8-dir /path/to/sync_v8_work \
 --measurements /path/to/oman_gain_measurements.csv --output fidelity_metrics.json
Requires the archived V8 run_v8.py, protocol, model, selection and report.
The baseline_comparison.json from the manuscript is read alongside this script.
"""
import argparse, json, sys, tempfile
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--v8-dir", type=Path, required=True)
    ap.add_argument("--measurements",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    sys.path.insert(0,str(a.v8_dir.resolve()))
    import run_v8 as r
    import numpy as np
    import pandas as pd
    report_path=a.v8_dir/"results/replay_report.json"
    model_path=a.v8_dir/"results/do_model.json"
    selection_path=a.v8_dir/"results/frozen_selection.json"
    report=json.loads(report_path.read_text())
    model=json.loads(model_path.read_text())
    base_path=Path(__file__).with_name("baseline_comparison.json")
    base=json.loads(base_path.read_text())
    for path,expected in [(report_path,base["source_report_sha256"]),
        (model_path,base["model_sha256"]),(selection_path,base["selection_sha256"]),
        (r.PROTO,base["protocol_sha256"]),(a.measurements,base["measurement_sha256"])]:
        assert r.sha(path)==expected,path
    traces=r.load_traces(a.measurements)
    result={"definition":{
        "errors":"At non-reset observations, absolute errors between current measurement and last refreshed twin state before the current decision. MAE/RMSE use equal observation weights. Post-decision metrics (audit only) use the same observations after applying the current action.",
        "time_average_aoi_s":"Within each segment, instantaneous successful full-vector refreshes set age to zero and age increases linearly between observations. Integral over consecutive observations only; divide by total covered elapsed seconds. No intervals crossing segment resets, no extrapolation beyond last observation, no network delay.",
        "pre_decision_sample_age_s":"Arithmetic mean of age at non-reset observations before current action (audit only).",
        "verification":"All native replay counters and pre-update sensor errors checked against archived V8 metrics. Primary actions, pre-update errors and ages checked against archived primary traces. AoI integral independently recomputed from durations of consecutive refresh blocks, including terminal hold."},
        "source_hashes":{str(k):r.sha(v) for k,v in {"report":report_path,"model":model_path,"frozen_selection":selection_path,"protocol":r.PROTO,"measurements":a.measurements,"baseline_comparison":base_path,"v8_code":a.v8_dir/"run_v8.py","native_code":a.v8_dir/"native_replay.c"}.items()},
        "splits":{}}
    with tempfile.TemporaryDirectory() as td:
        fn=r.load_c(td)
        for split in ("validation","test","external"):
            assert len(traces[split])==1
            tr=traces[split][0]; p=r.prepare(tr,model)
            src=report["replays"][split]; policies=base["splits"][split]["policies"]
            specs={k:v["spec"] for k,v in policies.items()}
            primary=specs["selective_25"]
            specs.update(no_nn_same_parameters={**primary,"quota":0},
                always_same_parameters={**primary,"quota":100,"risk":0.})
            valid=~tr.reset.astype(bool); n=len(valid); idx=np.arange(n)
            interval=valid[1:]; dt=np.diff(tr.ts)[interval].astype(float)
            covered=dt.sum(); assert covered>0
            result["splits"][split]={"rows":n,"non_reset_observations":int(valid.sum()),"segments":int((~valid).sum()),"covered_seconds":int(covered),"policies":{}}
            for key,s in specs.items():
                counters,actions=r.native(fn,p,s,actions=True)
                if key=="reactive": old=src["reactive"]
                elif key in ("selective_25","no_nn_same_parameters","always_same_parameters"):
                    old=src["primary_ablation"][key]["metrics"]
                else: old=src["methods"][key]["1"]["under_cap"]
                assert all(counters[k]==old[k] for k in counters),(split,key,counters,old)
                if key in policies:
                    assert counters["packets"]==policies[key]["updates"] and counters["pre_violations"]==policies[key]["pre_exceedances"] and counters["nn_calls"]==policies[key]["nn_calls"]
                update=actions>0
                assert update[~valid].all()
                held=np.maximum.accumulate(np.where(update,idx,0))
                previous=np.r_[0,held[:-1]]
                pre=np.abs(tr.x-tr.x[previous]); pre[~valid]=0
                post=np.abs(tr.x-tr.x[held])
                age=tr.ts-tr.ts[previous]; age[~valid]=0
                post_age=tr.ts-tr.ts[held]
                assert np.all(post_age[:-1][interval]+dt==age[1:][interval])
                aoi_integral=float(np.sum(dt*(post_age[:-1][interval]+dt/2)))
                # Independent integration over refresh-to-refresh or last observation spans.
                check=0
                starts=np.flatnonzero(~valid)
                for lo,hi in zip(starts,np.r_[starts[1:],n]):
                    refresh=np.flatnonzero(update[lo:hi])+lo
                    spans=np.diff(np.r_[tr.ts[refresh],tr.ts[hi-1]]).astype(float)
                    check+=float(np.sum(spans**2/2))
                np.testing.assert_allclose(aoi_integral,check,rtol=1e-13,atol=1e-9)
                assert covered==old["covered_seconds"]
                assert ((pre>r.B+r.EPS).any(axis=1)&valid).sum()==counters["pre_violations"]
                all_sensors={}
                for j,c in enumerate(r.SENSORS):
                    x=pre[valid,j]; y=post[valid,j]
                    mae=float(x.mean()); rmse=float(np.sqrt(np.mean(x*x)))
                    np.testing.assert_allclose([mae,rmse],[old["sensors"][c]["pre_mae"],old["sensors"][c]["pre_rmse"]],rtol=1e-12,atol=1e-12)
                    all_sensors[c]={"pre_mae":mae,"pre_rmse":rmse,"post_mae":float(y.mean()),"post_rmse":float(np.sqrt(np.mean(y*y)))}
                if key=="selective_25":
                    path=a.v8_dir/f"results/primary_trace_{split}.csv"
                    saved=pd.read_csv(path)
                    np.testing.assert_array_equal(saved.timestamp_utc,tr.stamp)
                    np.testing.assert_array_equal(saved.reset,tr.reset)
                    np.testing.assert_array_equal(saved.action,actions)
                    np.testing.assert_array_equal(saved.age_s,age)
                    np.testing.assert_allclose(saved[["pre_temperature","pre_ph","pre_do"]].to_numpy(),pre,rtol=1e-12,atol=1e-12)
                    result["splits"][split]["primary_trace_sha256"]=r.sha(path)
                result["splits"][split]["policies"][key]={"spec":s,"updates":counters["packets"],"pre_exceedances":counters["pre_violations"],"nn_calls":counters["nn_calls"],"sensors":all_sensors,"aoi_integral_s2":aoi_integral,"time_average_aoi_s":aoi_integral/covered,"pre_decision_sample_age_s":float(age[valid].mean()),"verification":"PASS"}
                print(split,key,[(round(v["pre_mae"],5),round(v["pre_rmse"],5)) for v in all_sensors.values()],round(aoi_integral/covered,3),flush=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
