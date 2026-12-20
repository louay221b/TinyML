"""Independent checks: old V4 parity on every Oman context, direct GAIN labels."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from build_labels_multirate import load_measurements,sha256,BUDGETS,META,PROTOCOL,label_run,expand_contexts
from test_labels_multirate import check_anchor
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--measurements",type=Path,required=True)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--v4-module-dir",type=Path,required=True,help="Directory with existing V4 build_labels.py or v4_reference.py")
    a=p.parse_args()
    import importlib.util
    ref=a.v4_module_dir/"build_labels.py"
    if not ref.exists():ref=a.v4_module_dir/"v4_reference.py"
    spec=importlib.util.spec_from_file_location("v4_ref",ref);v4=importlib.util.module_from_spec(spec);spec.loader.exec_module(v4)
    d=load_measurements(a.measurements)
    audit=json.loads((a.directory/"label_manifest.json").read_text())
    assert audit["measurement_sha256"]==sha256(a.measurements) and audit["protocol_sha256"]==sha256(PROTOCOL)
    segments={s:g for s,g in d.groupby("segment_id",sort=False)}
    rng=np.random.default_rng(42)
    v4_anchors=v4_contexts=direct_anchors=direct_contexts=0
    for name,r in audit["files"].items():
        f=pd.read_csv(a.directory/name)
        assert sha256(a.directory/name)==r["sha256"]
        assert f.source_partition.eq(r["partition"]).all() and f.source.eq(r["source"]).all()
        assert not f.duplicated(["segment_id","timestamp_utc"]).any()
        count=int(f.eligible_context_count.sum());pos=int(f.positive_context_count.sum())
        assert len(f)==r["anchors"] and count==r["contexts"] and pos==r["positive_contexts"]
        # All compact rows expanded and checked for proper masks/counts.
        nc=np.zeros(len(f),dtype=int);np_=nc.copy()
        for lag in range(1,audit["slot_count"]+1):
            y=f[f"benefit_lag_{lag:02d}"];age=f[f"age_lag_{lag:02d}_s"];e=f[f"error_lag_{lag:02d}"]
            mask=y.notna();assert mask.equals(age.notna()) and mask.equals(e.notna())
            assert age[mask].gt(0).all() and age[mask].lt(900).all()
            assert y[mask].abs().le(f.loc[mask,"future_count"]).all()
            nc+=mask.to_numpy();np_+=y.gt(0).to_numpy()
        np.testing.assert_array_equal(nc,f.eligible_context_count)
        np.testing.assert_array_equal(np_,f.positive_context_count)
        if r["source"]=="oman":
            for sid,g in f.groupby("segment_id",sort=False):
                s=segments[sid];x=s[r["sensor"]].to_numpy(float)
                i,old=v4.label_run(x,BUDGETS[r["sensor"]])
                np.testing.assert_array_equal(s.iloc[i].timestamp_utc.to_numpy(),g.timestamp_utc.to_numpy())
                for col in ["current","mean","std","change_per_min","refresh_violations","eligible_context_count","positive_context_count"]:
                    np.testing.assert_allclose(g[col],old[col],rtol=0,atol=1e-10)
                for lag in range(1,15):
                    for c,q in [(f"error_lag_{lag:02d}",f"error_age_{lag:02d}"),(f"benefit_lag_{lag:02d}",f"benefit_age_{lag:02d}")]:
                        np.testing.assert_allclose(g[c],old[q],rtol=0,atol=1e-10,equal_nan=True)
                v4_anchors+=len(g);v4_contexts+=int(g.eligible_context_count.sum())
        else:
            # All positive anchors plus a deterministic random subset of
            # other anchors; no use in model selection.
            selected=set(f.index[f.positive_context_count.gt(0)])
            selected.update(rng.choice(f.index,size=min(1000,len(f)),replace=False).tolist())
            for sid,g in f.loc[sorted(selected)].groupby("segment_id",sort=False):
                s=segments[sid];t=s._t.to_numpy();x=s[r["sensor"]].to_numpy(float)
                ix={z:i for i,z in enumerate(s.timestamp_utc)}
                for _,row in g.iterrows():
                    check_anchor(t,x,ix[row.timestamp_utc],row,BUDGETS[r["sensor"]],audit["slot_count"])
                    direct_anchors+=1;direct_contexts+=int(row.eligible_context_count)
    result={"status":"PASS","files_verified":len(audit["files"]),"v4_reference_sha256":sha256(ref),"oman_v4_parity_sensor_anchors":v4_anchors,
            "oman_v4_parity_contexts":v4_contexts,"gain_direct_checked_sensor_anchors":direct_anchors,
            "gain_direct_checked_contexts":direct_contexts}
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
