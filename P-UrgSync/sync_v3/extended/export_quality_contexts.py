"""Export base-budget V3.1 labelled contexts with the nine causal features.

Quality metadata are computed solely from the raw records in each completed
minute. This is a derived real-data dataset, not independently observed
transmission outcomes; each example includes a counterfactual last-send age.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import evaluate as e
import replay as r

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oman",type=Path,required=True)
    p.add_argument("--audit",type=Path,default=r.ROOT/"data/external/tilapia_audit_summary.json")
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    r.BUDGET=e.BASE.copy()
    traces,q,_,source=e.load(a.oman,a.audit)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    counts={}
    features=(*r.FEATURES,*e.QUALITY_FEATURES)
    for split,tr in traces.items():
        rows,ages,f,y=r.contexts(tr)
        ok=(y>=0).all(axis=1)
        f=e.augment(f,rows,q[split])[ok]
        rows=rows[ok];ages=ages[ok];y=y[ok]
        d=pd.DataFrame({"minute_end":tr.time[rows],"last_sent_minute_end":tr.time[rows-ages],
                        "age_min":ages,
                        **{s+"_"+n:f[:,j,k] for j,s in enumerate(r.SENSORS) for k,n in enumerate(features)},
                        **{s+"_refresh_benefit":y[:,j] for j,s in enumerate(r.SENSORS)}})
        if d[["minute_end","last_sent_minute_end"]].duplicated().any():
            raise AssertionError("Duplicated counterfactual state")
        path=a.output_dir/f"{split}_quality_benefit_contexts.csv"
        d.to_csv(path,index=False,lineterminator="\n")
        counts[split]={"rows":len(d),"features_per_sensor":len(features),
                       "positive_contexts":dict(zip(r.SENSORS,(y==1).sum(axis=0).tolist())),
                       "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    e.save(a.output_dir/"quality_dataset_manifest.json",
           {"source":source,"budgets":dict(zip(r.SENSORS,r.BUDGET.tolist())),
            "features_per_sensor":features,"split_summary":counts,
            "notes":"Counterfactual overlapping contexts derived from unchanged real minute measurements; not biological incidents."})
    print(counts)

if __name__=="__main__":main()
