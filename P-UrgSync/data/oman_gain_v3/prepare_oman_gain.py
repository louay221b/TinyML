"""Frozen Oman–GAIN measurement preparation and descriptive synchronization audit.
No interpolation, biological labels, model fitting or policy replay.
"""
from pathlib import Path
import argparse
import hashlib
from io import BytesIO
import json
import zipfile
import numpy as np
import pandas as pd

BASE_SHA = "c0ad30ba0a24be570f8cdb80810de5024bbed003a2bba56a64e2598e52e8b68f"
MEMBER = "unified_3sensor_all_cadences.csv"
MEMBER_SHA = "3ac4ba314a77980ef12ce0ebe5be585e312b4268c844b25b87c70cac825a02e7"
GAIN_SHA = "6caebec50dc05806ce534e50b36f2b35acc061836dc21a64a34a469f0b433e3f"
FILES = {"ph":"inflow_PH_sensor.csv","do_mg_l":"inflow_o2_sensor.csv","temperature_c":"inflow_temperature_sensor.csv"}
SENSORS = ["temperature_c","ph","do_mg_l"]
# Existing V4-V7 application error budgets. Not fish health thresholds.
BUDGET = {"temperature_c":0.5,"ph":0.2,"do_mg_l":0.75}
GAP = {"oman":60,"gain_poland":186}  # original 1.5×124 s GAIN decision
HORIZON = 300
COLS = ["source","site_group","series_id","species","timestamp_recorded","timestamp_utc",
        "timestamp_kind","clock_basis","source_partition","evaluation_role","reference_cadence_s",
        "actual_elapsed_s","reset_required","segment_id","segment_elapsed_s",
        *SENSORS,"quality_status","source_file","source_rows"]

def sha(data):
    return hashlib.sha256(data).hexdigest()

def require(condition, msg):
    if not condition: raise ValueError(msg)

def read_oman(path):
    raw = Path(path).read_bytes()
    require(sha(raw)==BASE_SHA, "Base archive hash mismatch")
    with zipfile.ZipFile(BytesIO(raw)) as z: member=z.read(MEMBER)
    require(sha(member)==MEMBER_SHA,"Base member hash mismatch")
    d=pd.read_csv(BytesIO(member))
    d["source_rows"]=d.index+1
    d=d[d.source.eq("oman")].copy()
    require(d.partition.value_counts().to_dict()=={"test":7666,"train":3756,"validation":3719},"Oman partition counts changed")
    require((d[[s+"_status" for s in SENSORS]]=="valid").all().all(),"Oman quality status changed")
    d["timestamp_recorded"]=d.timestamp
    d["_time"]=pd.to_datetime(d.timestamp,errors="raise").dt.tz_localize("Asia/Muscat").dt.tz_convert("UTC")
    d["timestamp_utc"]=d._time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    d["source_partition"]=d.partition
    d["evaluation_role"]=d.partition.map({"train":"legacy_development_train","validation":"legacy_development_validation","test":"legacy_exploratory_test"})
    d["reference_cadence_s"]=60
    d["quality_status"]="legacy_screened"
    d["source_file"]=MEMBER
    return d,{"archive_sha256":sha(raw),"member":MEMBER,"member_sha256":sha(member),"rows":len(d)}

def read_gain(path):
    raw=Path(path).read_bytes()
    require(sha(raw)==GAIN_SHA,"GAIN archive hash mismatch")
    frames=[]; audit={}
    with zipfile.ZipFile(BytesIO(raw)) as z:
        for col,name in FILES.items():
            f=z.read(name); d=pd.read_csv(BytesIO(f))
            require(len(d.columns)==2,"Unexpected source schema")
            d.columns=["timestamp_recorded",col]
            d["_time"]=pd.to_datetime(d.timestamp_recorded,utc=True,errors="raise")
            require(not d._time.duplicated().any(),"Duplicate sensor timestamp")
            d[col+"_row"]=d.index+1
            audit[name]={"sha256":sha(f),"raw_rows":len(d),"median_elapsed_s":float(d._time.sort_values().diff().dt.total_seconds().median())}
            frames.append(d.drop(columns="timestamp_recorded"))
        outflow=pd.read_csv(z.open("outflow_PH_sensor.csv"))
        require(len(outflow)==0,"Outflow has changed")
    d=frames[0].merge(frames[1],on="_time",validate="one_to_one").merge(frames[2],on="_time",validate="one_to_one")
    require(len(d)==81234,"Unexpected GAIN intersection size")
    d["source"]="gain_poland"; d["site_group"]="nowe_czarnowo_farm";d["series_id"]="gain_inflow";d["species"]="carp (source study)"
    d["timestamp_utc"]=d._time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    d["timestamp_recorded"]=d.timestamp_utc
    d["timestamp_kind"]="exact_common_sensor_timestamp";d["clock_basis"]="explicit UTC"
    d["reference_cadence_s"]=124
    d["source_partition"]="external"
    d["evaluation_role"]="external_native_cadence_reserved"
    d["quality_status"]="broad_screen_pass"
    d["source_file"]=";".join(FILES.values())
    d["source_rows"]=d.ph_row.astype(str)+";"+d.do_mg_l_row.astype(str)+";"+d.temperature_c_row.astype(str)
    return d,{"archive_sha256":sha(raw),"files":audit,"exact_common_triplets":len(d),"outflow_ph_rows":len(outflow),
              "join_retention_by_sensor":{f:len(d)/x["raw_rows"] for f,x in audit.items()}}

def segment(d, gain_gap=GAP["gain_poland"]):
    d=d.sort_values(["source","series_id","_time"]).reset_index(drop=True).copy()
    keys=["source","series_id"]
    require(not d.duplicated(keys+["_time"]).any(),"Duplicate timestamp within source series")
    d["actual_elapsed_s"]=d.groupby(keys)._time.diff().dt.total_seconds()
    prev=d.groupby(keys).source_partition.shift()
    dt=d.actual_elapsed_s
    reset=(dt.isna() | dt.le(0) | d.source_partition.ne(prev)
           | (d.source.eq("oman") & dt.ne(60))
           | (d.source.eq("gain_poland") & dt.gt(gain_gap)))
    d["reset_required"]=reset
    seq=reset.groupby([d.source,d.series_id]).cumsum()
    d["segment_id"]=d.source+":"+d.series_id+":"+seq.astype(str)
    d["segment_elapsed_s"]=dt.where(~reset)
    return d

def window_counts(d):
    # Coverage bracket: observed segment bounds extend >=H in both
    # directions. Exact target timestamps are a separate diagnostic.
    # No values at +/-300 s are fabricated; no label or feature generated.
    both=exact=0
    for _,s in d.groupby("segment_id",sort=False):
        t=s._time.astype("int64").to_numpy()//10**9
        covered=(t-t[0]>=HORIZON)&(t[-1]-t>=HORIZON)
        both+=int(covered.sum())
        exact+=int((np.isin(t-HORIZON,t)&np.isin(t+HORIZON,t)).sum())
    return {"bracketed_past_and_future_300s_anchors":both,
            "both_exact_300s_endpoints_anchors":exact}

def future_departure_audit(d):
    """Descriptive realized variation in (t,t+300s], not a predictor label.
    Require both temporal brackets. Do not inspect any value after horizon.
    """
    counts=np.zeros(len(SENSORS),dtype=int)
    runs=np.zeros(len(SENSORS),dtype=int)
    joint_count=joint_runs=eligible=0
    levels=np.array([BUDGET[c]+1e-9 for c in SENSORS])
    for _,s in d.groupby("segment_id",sort=False):
        t=s._time.astype("int64").to_numpy()//10**9
        v=s[SENSORS].to_numpy()
        anchors=np.flatnonzero((t-t[0]>=HORIZON)&(t[-1]-t>=HORIZON))
        end=np.searchsorted(t,t+HORIZON,side="right")
        masks=np.zeros((len(t),len(SENSORS)),dtype=bool)
        for i in anchors:
            if end[i]<=i+1: continue
            eligible+=1
            masks[i]=np.abs(v[i+1:end[i]]-v[i]).max(axis=0)>levels
        counts+=masks.sum(axis=0)
        runs+=(masks & ~np.vstack([np.zeros((1,len(SENSORS)),dtype=bool),masks[:-1]])).sum(axis=0)
        joint=masks.any(axis=1)
        joint_count+=int(joint.sum())
        joint_runs+=int((joint & ~np.r_[False,joint[:-1]]).sum())
    return {"eligible_bracketed_anchors":eligible,
            "per_sensor":{c:{"positive_anchors":int(counts[i]),"consecutive_positive_anchor_runs":int(runs[i])} for i,c in enumerate(SENSORS)},
            "joint_positive_anchors":joint_count,"joint_positive_anchor_runs":joint_runs}

def run_count(mask, reset):
    # Adjacent flagged transitions constitute one descriptive run.
    # No equivalence with biological events or independent incidents.
    return int((mask & (~mask.shift(fill_value=False)|reset)).sum())

def describe(d):
    dt=d.actual_elapsed_s.dropna()
    lens=d.groupby("segment_id").size()
    valid=~d.reset_required
    jumps={}
    masks=[]
    for col,threshold in BUDGET.items():
        delta=d.groupby(["source","series_id"])[col].diff().abs()
        # Treat round-off at an exactly equal engineering threshold as
        # equality rather than a violation (absolute tolerance 1e-9).
        mask=valid & delta.gt(threshold+1e-9)
        masks.append(mask)
        jumps[col]={"threshold":threshold,"adjacent_exceedances":int(mask.sum()),
                    "consecutive_exceedance_runs":run_count(mask,d.reset_required),
                    "fraction_eligible_transitions":float(mask.sum()/valid.sum()) if valid.sum() else None,
                    "range":[float(d[col].min()),float(d[col].max())]}
    joint=masks[0]|masks[1]|masks[2]
    return {"rows":len(d),"first_utc":d.timestamp_utc.min(),"last_utc":d.timestamp_utc.max(),
            "median_elapsed_s":float(dt.median()) if len(dt) else None,"p95_elapsed_s":float(dt.quantile(.95)) if len(dt) else None,
            "segments":len(lens),"reset_rows":int(d.reset_required.sum()),"eligible_adjacent_transitions":int(valid.sum()),
            "max_segment_rows":int(lens.max()),"segments_ge_11_rows":int(lens.ge(11).sum()),
            **window_counts(d),"observed_future_departure_300s_audit":future_departure_audit(d),"adjacent_change_audit":jumps,"joint_adjacent_exceedances":int(joint.sum()),
            "joint_exceedance_runs":run_count(joint,d.reset_required)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",required=True);p.add_argument("--gain",required=True);p.add_argument("--output-dir",required=True)
    a=p.parse_args(); out=Path(a.output_dir)
    require(not out.exists(),"Output already exists")
    o,oa=read_oman(a.base);g,ga=read_gain(a.gain)
    d=segment(pd.concat([o,g],ignore_index=True))
    require(len(d)==96375 and set(d.source)=={"oman","gain_poland"},"Unexpected source counts")
    require(np.isfinite(d[SENSORS]).all().all(),"Missing/nonfinite sensors")
    require((d.temperature_c.between(0,50)&d.ph.gt(0)&d.ph.le(14)&d.do_mg_l.gt(0)).all(),"Physical screen failed")
    require(d.loc[d.source.eq("gain_poland"),"source_partition"].eq("external").all(),"External data assigned to development")
    require(d.groupby("segment_id").source_partition.nunique().max()==1,"Partition crossed by segment")
    require(d.groupby("segment_id").source.nunique().max()==1,"Source crossed by segment")
    require(d.loc[d.reset_required,"segment_elapsed_s"].isna().all(),"Reset carries a segment interval")
    # Confirm the segmentation agrees with prior source-screen rules.
    out.mkdir(parents=True)
    csv=out/"oman_gain_measurements.csv"
    d[COLS].to_csv(csv,index=False)
    summaries={str(src):describe(v) for src,v in d.groupby("source",sort=False)}
    by_part={f"{src}/{part}":describe(v) for (src,part),v in d.groupby(["source","source_partition"],sort=False)}
    # Diagnostic only; not threshold tuning. 186 remains the fixed default.
    gap_sensitivity={}
    for gap in [150,186,250]:
        xx=segment(g,gain_gap=gap)
        gap_sensitivity[str(gap)]={"segments":int(xx.segment_id.nunique()),**window_counts(xx)}
    # Check no prior values were modified by the join/reordering.
    for x in [o,g]:
        orig=x.sort_values(["source","series_id","_time"])[["_time",*SENSORS]].reset_index(drop=True)
        actual=d[d.source.eq(x.source.iloc[0])][["_time",*SENSORS]].reset_index(drop=True)
        pd.testing.assert_frame_equal(orig,actual,check_exact=True)
    audit={"dataset":"AquaSmart Oman–GAIN v3.0; frozen measurement corpus, not trained or labelled",
           "total_rows":len(d),"sources":summaries,"partitions":by_part,"input_oman":oa,"input_gain":ga,
           "gap_rules_s":GAP,"gain_gap_sensitivity_diagnostic_only":gap_sensitivity,
           "application_error_budgets":BUDGET,"horizon_diagnostic_s":HORIZON,
           "comparison_tolerance":1e-9,"output_sha256":{csv.name:sha(csv.read_bytes())}}
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"sources":summaries,"partitions":{k:{"rows":v["rows"],"anchors":v["bracketed_past_and_future_300s_anchors"],"joint_exceedances":v["joint_adjacent_exceedances"]} for k,v in by_part.items()},"gain_gap_sensitivity_diagnostic_only":gap_sensitivity},indent=2))

if __name__=="__main__":main()
