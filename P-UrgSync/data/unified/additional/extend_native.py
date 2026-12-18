"""Append two new source-native audit-only datasets to frozen schema 1.0.
No inferred units, no new one-minute training samples, no interpolation.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
import pandas as pd

DOIS={"bangladesh_multivariate":"10.17632/66gw2vjr7n.2","telkom_dashboard":"10.34820/FK2/CF0VNY"}
MAIN=("temperature_c","ph","do_mg_l","turbidity_ntu","tds_mg_l")
RAW=("temperature_reported","ph_reported","oxygen_reported","ammonia_reported",
     "tds_reported","conductivity_reported","telkom_temperature_at_reported",
     "telkom_temperature_ds_reported","telkom_ph_at_reported")
NATIVE=("native_source_row","native_temperature_screen_pass","native_ph_screen_pass",
        "native_do_screen_pass","native_complete_raw","native_screen_complete")
EXTRA=(*[x for x in RAW if x not in {"oxygen_reported","ammonia_reported"}],
       "temperature_reported_unit","ph_reported_unit","tds_reported_unit",
       "conductivity_reported_unit",*NATIVE)
SCREEN={"temperature_reported":(1.,50.),"ph_reported":(1.,14.),"oxygen_reported":(0.,20.)}
# Exploratory screens, not calibration, safety thresholds or grounds to discard raw values.

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()

def runs_summary(times, cadence_s, tolerance_s=0):
    times=pd.Series(times).dropna().sort_values().drop_duplicates()
    diff=times.diff().dt.total_seconds()
    sizes=times.groupby((~diff.between(cadence_s-tolerance_s,cadence_s+tolerance_s)).cumsum()).size()
    return {"runs_at_least_11":int(sizes.ge(11).sum()),
            "anchors_5_before_5_after":int((sizes-10).clip(lower=0).sum()),
            "longest_run":int(sizes.max()) if len(sizes) else 0}

def screen(d):
    return pd.DataFrame({s:d[s].between(lo,hi)&(d[s].gt(0) if s=="oxygen_reported" else True)
                         for s,(lo,hi) in SCREEN.items()},index=d.index)

def stats(d,cadences):
    d=d.sort_values("timestamp")
    diff=d.timestamp.diff().dt.total_seconds().dropna()
    flags=screen(d)
    out={"rows":len(d),"recorded_start":str(d.timestamp.min()),"recorded_end":str(d.timestamp.max()),
         "interval_s":{"median":float(diff.median()),"p10":float(diff.quantile(.1)),
                       "p90":float(diff.quantile(.9)),
                       "most_common":[{"seconds":float(k),"count":int(v)} for k,v in diff.value_counts().head(8).items()],
                       "gaps_le_60s":int(diff.le(60).sum()),"gaps_le_5s":int(diff.le(5).sum())},
         "finite_counts":{s:int(d[s].notna().sum()) for s in RAW},
         "do_zero":int(d.oxygen_reported.eq(0).sum()),
         "do_gt_20":int(d.oxygen_reported.gt(20).sum()),
         "temperature_outside_0_50":int((d.temperature_reported.notna()&~d.temperature_reported.between(0,50)).sum()),
         "temperature_zero":int(d.temperature_reported.eq(0).sum()),
         "ph_lt_1":int(d.ph_reported.lt(1).sum()),
         "complete_raw_triplets":int(d[list(SCREEN)].notna().all(axis=1).sum()),
         "screened_complete_raw_triplets":int(flags.all(axis=1).sum()),
         "all_three_missing":int(d[list(SCREEN)].isna().all(axis=1).sum()),
         "do_gt_20_and_temp_fails_screen":int((d.oxygen_reported.gt(20)&~flags.temperature_reported).sum()),
         "one_minute":{},"native_cadences":[]}
    minute=d.timestamp.dt.floor("min")+pd.Timedelta(minutes=1)
    # Generous per-channel OR within minute: upper bound, not a usable label.
    avail=flags.groupby(minute).any()
    for s in SCREEN:
        times=avail.index[avail[s]]
        out["one_minute"][s]={"observed_minutes":len(times),**runs_summary(times,60)}
    joint=flags.all(axis=1)
    complete_minutes=minute[joint].drop_duplicates()
    out["one_minute"]["joint_same_raw_row"]={"observed_minutes":len(complete_minutes),**runs_summary(complete_minutes,60)}
    times=avail.index[avail.all(axis=1)]
    out["one_minute"]["joint_any_record_in_minute"]={"observed_minutes":len(times),**runs_summary(times,60)}
    for cadence in cadences:
        result={"nominal_cadence_s":cadence,"tolerance_s":5}
        for s in SCREEN:result[s]=runs_summary(d.loc[flags[s],"timestamp"],cadence,5)
        result["joint_same_raw_row"]=runs_summary(d.loc[joint,"timestamp"],cadence,5)
        out["native_cadences"].append(result)
    return out

def to_native(d,source,series,site,mapping,tcol,timeformat):
    n=pd.DataFrame({"timestamp":pd.to_datetime(d[tcol],format=timeformat,errors="coerce"),
                    "native_source_row":np.arange(1,len(d)+1)})
    for s in RAW:
        n[s]=pd.to_numeric(d[mapping[s]],errors="coerce").replace([np.inf,-np.inf],np.nan) if s in mapping else np.nan
    n["source"]=source
    n["series_id"]=series if isinstance(series,str) else series.to_numpy()
    n["site_group"]=site if isinstance(site,str) else site.to_numpy()
    n=n.dropna(subset=["timestamp"]).sort_values(["series_id","timestamp"]).reset_index(drop=True)
    if n.duplicated(["series_id","timestamp"]).any():
        raise ValueError("Unresolved exact-time duplicate; audit before extending")
    flags=screen(n)
    n["native_temperature_screen_pass"]=flags.temperature_reported
    n["native_ph_screen_pass"]=flags.ph_reported
    n["native_do_screen_pass"]=flags.oxygen_reported
    n["native_complete_raw"]=n[list(SCREEN)].notna().all(axis=1)
    n["native_screen_complete"]=flags.all(axis=1)
    n["clock_basis"]="recorded clock; timezone not independently verified"
    n["species"]="not_reported"
    n["timestamp_kind"]="recorded_native_irregular"
    n["cadence_s"]=np.nan
    n["partition"]="quality_only"
    n["quality_scope"]="native_cadence_audit_only"
    for s in ("periodic_1min_candidate","tp_available","tp_do_available","tp_window_5min_ready","tp_do_window_5min_ready"):
        n[s]=False
    for s in MAIN:
        n[s]=np.nan
        n[s+"_status"]="not_measured" if s=="turbidity_ntu" or (s=="tds_mg_l" and source=="telkom_dashboard") else "reported_unit_or_quality_not_validated"
        n[s+"_valid_count"]=0
        n[s+"_mad"]=np.nan
        n[s+"_range"]=np.nan
    for s in ("oxygen_reported","ammonia_reported","nitrate_reported","turbidity_reported"):
        measured=s in mapping
        v=n[s].notna() if measured else pd.Series(False,index=n.index)
        n[s+"_valid_count"]=v.astype(int)
        n[s+"_mad"]=np.where(v,0.,np.nan)
        n[s+"_range"]=np.where(v,0.,np.nan)
        n[s+"_unit"]="unit_not_reported" if measured else "not_available"
    for s in ("temperature_reported","ph_reported","tds_reported","conductivity_reported"):
        n[s+"_unit"]="pH" if s=="ph_reported" else "unit_not_reported" if s in mapping else "not_available"
    for s in ("raw_records","retained_records","distinct_recorded_timestamps"): n[s]=1
    return n

def read_sources(bangladesh,telkom):
    with zipfile.ZipFile(bangladesh) as z:
        files=[f for f in z.namelist() if f.endswith("/01_All_Ponds_Integrated_Raw_Data.csv")]
        if len(files)!=1:raise ValueError("Expected single integrated raw file")
        raw=z.read(files[0]);d=pd.read_csv(io.BytesIO(raw))
        ignored=[{"member":x,"sha256":hashlib.sha256(z.read(x)).hexdigest()} for x in z.namelist() if x!=files[0] and x.endswith(".csv")]
        source_members=[{"source":"bangladesh_multivariate","member":files[0],"sha256":hashlib.sha256(raw).hexdigest(),
                         "archive_sha256":sha(bangladesh),"input_rows":len(d),"ignored_derived_members":ignored}]
    sid=d.Pond_ID.map({"Pond 1":"bd_multivariate_pond1","Pond 2":"bd_multivariate_pond2","Pond 3":"bd_multivariate_pond3"})
    if sid.isna().any():raise ValueError("Unexpected pond")
    bd=to_native(d,"bangladesh_multivariate",sid,sid,
                 {"temperature_reported":"Temperature","ph_reported":"pH","oxygen_reported":"DO",
                  "ammonia_reported":"NH3","tds_reported":"TDS"},"Timestamp","%m/%d/%Y %H:%M:%S")
    q=pd.read_csv(telkom);q.columns=q.columns.str.strip()
    tel=to_native(q,"telkom_dashboard","telkom_df_stream","telkom_site_unknown",
                  {"temperature_reported":"Suhu DF","ph_reported":"pH DF","oxygen_reported":"DO DF",
                   "conductivity_reported":"Cond AT","telkom_temperature_at_reported":"Suhu AT",
                   "telkom_temperature_ds_reported":"Suhu DS","telkom_ph_at_reported":"pH AT"},
                  "Date","%Y-%m-%d %H:%M:%S")
    source_members[0].update({"output_rows":len(bd),"dropped_unparseable_time":len(d)-len(bd)})
    source_members.append({"source":"telkom_dashboard","member":telkom.name,"sha256":sha(telkom),
                            "md5":hashlib.md5(telkom.read_bytes()).hexdigest(),"input_rows":len(q),
                            "output_rows":len(tel),"dropped_unparseable_time":len(q)-len(tel)})
    report={"source_dois":DOIS,"source_members":source_members,
            "screen":"diagnostic only: 1 <= reported temperature <= 50, 1 <= pH <= 14, 0 < reported DO <= 20; do not infer units or discard raw readings",
            "series":[],"decision":"both source-native quality-only; no new V4 labels",
            "reason":"dominant nominal cadence 900/1200 s (Bangladesh) or 126 s (Telkom); units and calibration not confirmed; one or zero minute windows",
            "telkom_mapping":"DF temperature/pH/DO retained together by suffix for audit only; AT/DS separate reported fields, co-location and meaning not verified"}
    for g,c in [(bd,[900,1200]),(tel,[126])]:
        for sid,sub in g.groupby("series_id"):
            report["series"].append({"source":sub.source.iloc[0],"series_id":sid,**stats(sub,c)})
    return pd.concat([bd,tel],ignore_index=True),report

def extend(base_dir,bangladesh,telkom,output):
    output.mkdir(parents=True,exist_ok=False)
    base=json.loads((base_dir/"unification_manifest.json").read_text())
    if base["schema_version"]!="1.0":raise ValueError("Expected frozen 1.0 base")
    for name,meta in base["files"].items():
        if sha(base_dir/name)!=meta["sha256"]:raise ValueError("Base hash mismatch "+name)
    native,audit=read_sources(bangladesh,telkom)
    master="unified_real_water_quality.csv"
    with (base_dir/master).open(newline="",encoding="utf-8") as fi,(output/master).open("w",newline="",encoding="utf-8") as fo:
        r=csv.reader(fi);w=csv.writer(fo,lineterminator="\n")
        header=next(r)
        extra=[s for s in EXTRA if s not in header]
        h=header+extra;w.writerow(h)
        count=0
        for row in r:
            if len(row)!=len(header):raise ValueError("Malformed baseline CSV")
            w.writerow(row+[""]*len(extra));count+=1
        if count!=base["files"][master]["rows"]:raise ValueError("Base count mismatch")
        native[ "timestamp" ]=native.timestamp.dt.strftime("%Y-%m-%d %H:%M:%S")
        native.reindex(columns=h).to_csv(fo,index=False,header=False,lineterminator="\n")
    native_path=output/"additional_native_audit_observations.csv"
    native.reindex(columns=h).to_csv(native_path,index=False,lineterminator="\n")
    files={master:{"rows":count+len(native),"sha256":sha(output/master)},
           native_path.name:{"rows":len(native),"sha256":sha(native_path)}}
    for name,meta in base["files"].items():
        if name==master:continue
        shutil.copyfile(base_dir/name,output/name)
        assert sha(output/name)==meta["sha256"]
        files[name]=meta
    # Check the old master projection byte-for-byte at the CSV cell level.
    with (base_dir/master).open(newline="",encoding="utf-8") as a,(output/master).open(newline="",encoding="utf-8") as b:
        original=csv.reader(a);new=csv.reader(b)
        for x in original:
            if next(new)[:len(x)]!=x:raise AssertionError("Original master changed")
        appended=sum(1 for _ in new)
    assert appended==len(native)
    counts=[]
    for (src,sid),g in native.groupby(["source","series_id"]):
        counts.append({"source":src,"series_id":sid,"rows":len(g),"cadence_s":None,
                       "valid":{s:0 for s in MAIN},"tp_1min":0,"tp_do_1min":0,
                       "tp_5min_ready":0,"tp_do_5min_ready":0,"partitions":{"quality_only":len(g)}})
    manifest={**base,"schema_version":"1.1","base_master_sha256":base["files"][master]["sha256"],
              "sources":{**base["sources"],**DOIS},"files":files,"counts":base["counts"]+counts,
              "source_members":base["source_members"]+audit["source_members"],
              "notes":base["notes"]+["New sources retained at native recorded timestamps as quality-only, all raw signals preserved in reported fields.",
                     "No verified units inferred; nominal median cadence is documented in audit only, canonical cadence_s blank for irregular records.",
                     "Old master cells and four learning/external derivative files unchanged; V4 label eligibility unchanged."],
              "verification":{"old_master_cells_identical":True,"existing_derivative_hashes_identical":True,
                              "new_native_rows":len(native),"new_eligible_minute_rows":0}}
    (output/"unification_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    (output/"additional_sources_audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"files":files,"verification":manifest["verification"]},indent=2))
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("base-dir","bangladesh","telkom","output-dir"):
        p.add_argument("--"+x,type=Path,required=True)
    a=p.parse_args();extend(a.base_dir,a.bangladesh,a.telkom,a.output_dir)
