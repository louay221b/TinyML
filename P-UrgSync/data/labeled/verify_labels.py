"""Independent deterministic spot-check of compact label files against master data."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from build_labels import BUDGETS, AGES, EPS, sha256

def verify(master, directory):
    manifest=json.loads((directory/"label_manifest.json").read_text())
    assert sha256(master)==manifest["master_sha256"]
    raw=pd.read_csv(master,usecols=["series_id","timestamp","partition","periodic_1min_candidate",
                                    *BUDGETS, *[s+"_status" for s in BUDGETS]],
                    parse_dates=["timestamp"]).set_index(["series_id","timestamp"])
    rng=np.random.default_rng(42)
    checked=0
    for name,m in manifest["files"].items():
        path=directory/name
        assert sha256(path)==m["sha256"]
        d=pd.read_csv(path,parse_dates=["timestamp"])
        assert len(d)==m["anchors"]
        assert not d.duplicated(["series_id","timestamp"]).any()
        assert d.partition.eq(m["partition"]).all()
        assert d[["current","mean","std","change_per_min","valid_count","mad","range"]].notna().all().all()
        assert (d.valid_count>0).all()
        assert (d[["std","mad","range"]]>=0).all().all()
        bcols=[f"benefit_age_{a:02d}" for a in AGES]
        ecols=[f"error_age_{a:02d}" for a in AGES]
        b=d[bcols].to_numpy()
        e=d[ecols].to_numpy()
        assert np.array_equal(np.isnan(b), np.isnan(e))
        assert np.isin(b[np.isfinite(b)], np.arange(-5,6)).all()
        assert np.array_equal(np.isfinite(b).sum(axis=1), d.eligible_context_count)
        assert np.array_equal((b>0).sum(axis=1),d.positive_context_count)
        assert int(np.isfinite(b).sum())==m["contexts"]
        assert int((b>0).sum())==m["positive_contexts"]
        assert int((b>0).any(axis=1).sum())==m["positive_anchors"]
        s=m["sensor"]; budget=BUDGETS[s]
        # Include positive anchors in addition to random checks; deterministic.
        positive=np.flatnonzero(d.positive_context_count.to_numpy()>0)
        indices=np.unique(np.r_[rng.choice(len(d), min(150,len(d)), replace=False),
                                rng.choice(positive, min(100,len(positive)), replace=False)])
        for i in indices:
            row=d.iloc[i]
            one=raw.loc[row.series_id]
            times=pd.date_range(row.timestamp-pd.Timedelta(minutes=14), periods=20, freq="min")
            v=one.reindex(times)
            valid=(v.partition.eq(row.partition) & v.periodic_1min_candidate.eq(True) &
                   v[s+"_status"].eq("valid") & v[s].notna())
            x=v[s].to_numpy(float)
            ok=valid.to_numpy()
            assert ok[9:20].all()
            cur=x[14]; hist=x[9:15]; future=x[15:20]
            now=int((np.abs(future-cur)>budget+EPS).sum())
            assert np.allclose([row.current,row["mean"],row["std"],row.change_per_min],
                               [cur,hist.mean(),hist.std(),(cur-hist[0])/5],atol=1e-12)
            assert row.refresh_violations==now
            for a in AGES:
                feasible=ok[14-a:15].all() and (np.abs(x[15-a:15]-x[14-a])<=budget+EPS).all()
                if not feasible:
                    assert pd.isna(row[f"benefit_age_{a:02d}"])
                else:
                    assert np.isclose(row[f"error_age_{a:02d}"], cur-x[14-a],atol=1e-12)
                    assert row[f"benefit_age_{a:02d}"]==int((np.abs(future-x[14-a])>budget+EPS).sum())-now
            checked+=1
    return {"verified_files":len(manifest["files"]),"spot_checked_anchors":checked,
            "age_contexts_checked":checked*14,"master_sha256":manifest["master_sha256"]}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--master",type=Path,required=True)
    p.add_argument("--directory",type=Path,required=True)
    a=p.parse_args()
    result=verify(a.master,a.directory)
    (a.directory/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
