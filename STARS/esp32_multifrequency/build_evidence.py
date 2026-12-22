"""Build private board replay vectors from the frozen measurement corpus.
Reference computations are independent of the portable firmware. No training or selection.
Requires sync_v8 and its Python dependencies for frozen q_predict.
"""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(p,header,rows):
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument("--sync-dir",type=Path,required=True);p.add_argument("--measurements",type=Path,required=True);p.add_argument("--results",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.sync_dir.resolve()))
    from run_v8 import load_traces,q_predict,B,EPS
    a.output.mkdir(exist_ok=True,parents=True)
    model=json.loads((a.results/"do_model.json").read_text());freeze=json.loads((a.results/"frozen_selection.json").read_text());report=json.loads((a.results/"replay_report.json").read_text())
    assert sha(a.results/"do_model.json")==freeze["model_sha256"]==report["model_sha256"]
    assert sha(a.results/"frozen_selection.json")==report["frozen_selection_sha256"]
    primary=freeze["primary"]["spec"]
    specs=[primary,{**primary,"quota":0},{**primary,"quota":100},{**primary,"quota":100,"risk":0},
           {"mode":0,"gate":0,"quota":0,"prox":1.01,"risk":0,"threshold":1.01,"period":0},freeze["methods"]["always_do"]["1"]["under_cap"]["spec"]]
    names=["selective_25","no_nn_same_parameters","risk_only_same_parameters","always_same_parameters","reactive","always_calibrated"]
    manifest={"version":"V8","model_sha256":freeze["model_sha256"],"selection_sha256":sha(a.results/"frozen_selection.json"),
              "measurement_sha256":sha(a.measurements),"modes":dict(zip(map(str,range(6)),names)),"policies":dict(zip(map(str,range(6)),specs)),"splits":{}}
    for split in ("validation","test","external"):
        tr=load_traces(a.measurements)[split][0]; t=tr.ts;x=tr.x;r=tr.reset
        dts=np.r_[0,np.diff(t)];dts[r.astype(bool)]=0
        inp=a.output/f"{split}_input.csv"
        write_csv(inp,["timestamp_utc","reset","elapsed_s","temperature_c","ph","do_mg_l"],
            ((tr.stamp[i],int(r[i]),int(dts[i]),*map(float,x[i])) for i in range(len(t))))
        part={"rows":len(t),"input_sha256":sha(inp),"modes":{}}
        manifest["splits"][split]=part
        for mode,s in enumerate(specs):
            last=ref=start=left=0;rows=[]
            packets=violations=calls=opp=shadow=optional=overruns=maxover=history_max=0
            for i in range(len(t)):
                act=call=op=vi=0;score=-1.
                if r[i]:start=left=ref=i;shadow+=1;act=1
                else:
                    while t[left]<t[i]-300:left+=1
                    if (abs(x[i]-x[ref])>B+EPS).any() or t[i]-t[ref]>=900:shadow+=1;ref=i
                    age=int(t[i]-t[last]);err=abs(x[i]-x[last]);vi=int((err>B+EPS).any());violations+=vi
                    credit=shadow*s["gate"]//100
                    if vi:act=2
                    elif age>=900:act=3
                    elif s["mode"] and t[i]-t[start]>=300 and left<i and optional+1<=credit and packets+1<=shadow+credit:
                        if max(err/B)>=s["prox"]:act=4
                        else:
                            op=1;opp+=1
                            risk=np.float32(max(err[2],abs(x[i,2]-x[left,2]))/B[2])
                            if s["quota"] and risk>=np.float32(s["risk"]) and calls+1<=opp*s["quota"]//100:
                                h=x[left:i+1,2];f=np.array([[x[i,2],h.mean(),h.std(),(x[i,2]-x[left,2])/((t[i]-t[left])/60),x[i,2]-x[last,2],age/60]])
                                score=float(np.float32(q_predict(f,model)[0]));calls+=1;call=1
                                if score>=np.float32(s["threshold"]):act=6
                if act:packets+=1;last=i
                if act in (4,6):optional+=1
                credit=shadow*s["gate"]//100
                assert optional<=credit and calls<=opp*s["quota"]//100
                excess=packets-shadow-credit
                if excess>0:overruns+=1;maxover=max(maxover,excess)
                history_max=max(history_max,i-left+1)
                rows.append((act,call,score,op,vi,shadow,optional))
            metrics=dict(rows=len(t),packets=packets,pre_violations=violations,nn_calls=calls,opportunities=opp,shadow_packets=shadow,optional_packets=optional,
                         optional_cap_breaches=0,inference_cap_breaches=0,total_overrun_rows=overruns,max_overrun=maxover,history_max=history_max)
            rep=report["replays"][split]
            expected=rep["primary_ablation"][names[mode]]["metrics"] if mode<4 else rep["reactive"] if mode==4 else rep["methods"]["always_do"]["1"]["under_cap"]
            assert all(expected[k]==v for k,v in metrics.items() if k!="history_max"),(split,mode,metrics,expected)
            if mode==0:
                with (a.results/f"board_seed_{split}.csv").open() as f:
                    for row,ref in zip(rows,csv.DictReader(f),strict=True):
                        assert row[:4]==(int(ref["expected_action"]),int(ref["expected_called"]),float(ref["expected_score"]),int(ref["expected_opportunity"]))
                        assert row[5:]==(int(ref["shadow_packets"]),int(ref["optional_packets_prefix"]))
            assert history_max<=32
            ref=a.output/f"{split}_mode{mode}.csv"
            write_csv(ref,["action","called","score","opportunity","violation","shadow","optional"],rows)
            part["modes"][str(mode)]={"sha256":sha(ref),"metrics":metrics}
            print(split,mode,metrics,flush=True)
    (a.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
if __name__=="__main__":main()
