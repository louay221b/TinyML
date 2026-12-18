"""Unify audited, real water-quality measurements without mixing timebases or inventing missing sensors."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"external")]
from audit_dataset import SENSORS, normalize, parse_clock, timestamp_column
from audit_tilapia_sources import read_oman, OFFLINE_END

SIGNALS=("temperature_c","ph","do_mg_l","turbidity_ntu","tds_mg_l",
         "oxygen_reported","ammonia_reported","nitrate_reported","turbidity_reported")
MAIN=SIGNALS[:5]
REFERENCES={
 "temperature_c":(0.,50.),"ph":(0.,14.),"do_mg_l":(0.,np.inf),
 "turbidity_ntu":(0.,np.inf),"tds_mg_l":(0.,np.inf),
 "oxygen_reported":(-np.inf,np.inf),"ammonia_reported":(-np.inf,np.inf),"nitrate_reported":(-np.inf,np.inf),"turbidity_reported":(-np.inf,np.inf)}
CUT_OMAN=pd.Timestamp("2026-04-05")
DOIS={"oman":"10.3390/s26134242","colombia":"10.17632/dgdr2kfbyt.1",
      "ku_mwq":"10.17632/34rczh25kc.4","indonesia":"10.17632/yd36bx6f8f.2",
      "aquasmart":"10.1016/j.dib.2022.108400"}

def sha(raw):return hashlib.sha256(raw).hexdigest()

def member(z,suffix):
    matches=[n for n in z.namelist() if n.endswith(suffix) and "/.git/" not in n]
    if len(matches)!=1:raise ValueError(f"Expected single {suffix}, got {matches}")
    data=z.read(matches[0]);return data,{"member":matches[0],"sha256":sha(data)}

def numeric(v):
    return pd.to_numeric(v,errors="coerce").replace([np.inf,-np.inf],np.nan)

def base_frame(t,d,mapping):
    f=pd.DataFrame({"time":t})
    for k,c in mapping.items():f[k]=numeric(d[c])
    return f

def minute_keys(t):
    # No sample becomes available before the right boundary of recorded minute.
    return t.dt.floor("min")+pd.Timedelta(minutes=1)

def exact_time_collapse(f):
    f=f.sort_values("time",kind="stable").copy()
    grp=f.groupby("time",sort=False)
    for s in SIGNALS:
        if s not in f:continue
        conflict=grp[s].transform("nunique",dropna=False)>1
        # No averaging conflicting values at an identical *precise* timestamp.
        f.loc[conflict,s]=np.nan
    return f.drop_duplicates("time").copy()

def summarize(f, *, source, series, site, species, clock, cadence=60,
              precise=True, min_records=1, units=None, do_zero_invalid=False):
    """Return one canonical row per series/time bin; invalid values are NA.
    Per-sensor raw dispersion is descriptive, not confidence/calibration."""
    units=units or {}
    raw_rows=len(f); f=f.dropna(subset=["time"]).copy()
    if not len(f):raise ValueError(f"No valid timestamps: {series}")
    if cadence==3600:
        if f.time.duplicated().any():raise ValueError("Unexpected duplicate hourly clock")
        f["bin"]=f.time
    else:f["bin"]=minute_keys(f.time)
    raw_counts=f.groupby("bin").size()
    unique_times=f.groupby("bin").time.nunique()
    x=exact_time_collapse(f) if precise else f.copy()
    g=x.groupby("bin",sort=True)
    b=g.size().rename("retained_records").to_frame()
    b["raw_records"]=raw_counts
    b["distinct_recorded_timestamps"]=unique_times
    for s in SIGNALS:
        b[s]=np.nan;b[s+"_valid_count"]=0;b[s+"_mad"]=np.nan;b[s+"_range"]=np.nan
        if s in MAIN:b[s+"_status"]="not_measured"
        if s not in x:continue
        lo,hi=REFERENCES[s]
        valid=x[s].between(lo,hi)
        if s=="do_mg_l" and do_zero_invalid:valid &= x[s]>0
        n=valid.groupby(x.bin).sum().reindex(b.index).astype(int)
        ok=n.eq(b.retained_records)&b.retained_records.ge(min_records)
        med=g[s].median()
        deviations=(x[s]-x.bin.map(med)).abs()
        b[s]=med.where(ok)
        if s in MAIN:b[s+"_status"]=np.where(ok,"valid","invalid_or_incomplete")
        b[s+"_valid_count"]=n
        b[s+"_mad"]=deviations.groupby(x.bin).median().reindex(b.index).where(ok)
        b[s+"_range"]=(g[s].max()-g[s].min()).where(ok)
    if "ph" in x:
        state=pd.Series(np.where(x.ph<6.5,-1,np.where(x.ph>8.2,1,0)),index=x.index)
        e=state.groupby(x.bin).agg(["min","max"]).reindex(b.index)
        b["ph_v2_reference_disagreement"]=(e["min"]!=e["max"]).where(b.ph.notna())
    else:b["ph_v2_reference_disagreement"]=pd.NA
    for s in SIGNALS[5:]:
        b[s+"_unit"]=units.get(s,"not_available")
    b=b.reset_index(names="timestamp")
    b["source"]=source;b["series_id"]=series;b["site_group"]=site;b["species"]=species
    b["clock_basis"]=clock;b["cadence_s"]=cadence
    b["timestamp_kind"]="minute_end" if cadence==60 else "recorded_hourly"
    # Indonesia's minute clock has no sub-minute ordering; strong pH disagreements
    # were documented. Preserve as a quality-analysis source, not routine training.
    b["quality_scope"]="quality_only" if source=="indonesia" else ("hourly_external" if cadence==3600 else "minute_candidate")
    b["partition"]="external_candidate"
    if source=="indonesia":b["partition"]="quality_only"
    if source=="oman":b["partition"]="train" if series=="oman_offline" else np.where(b.timestamp<=CUT_OMAN,"validation","test")
    info={"source":source,"series":series,"input_rows":raw_rows,"dropped_unparseable_time":raw_rows-len(f),
          "collapsed_same_precise_timestamp_rows":len(f)-len(x),"output_rows":len(b)}
    return b,info

def oman(path):
    frames=[];infos=[]
    with zipfile.ZipFile(path) as z:
        for series,suffix in (("oman_offline","/data/raw/offline/raw_readings.csv"),
                              ("oman_live","/data/raw/live/raw_readings_new.csv")):
            d,meta=read_oman(z,suffix)
            n=len(d)
            if series=="oman_offline":d=d[d.time<OFFLINE_END]
            f=base_frame(d.time,d,{"temperature_c":"temperature","ph":"ph","do_mg_l":"do"})
            b,info=summarize(f,source="oman",series=series,site="oman_single_node",species="Nile tilapia (source study)",
                             clock="recorded Oman local; reported UTC+04",min_records=5,do_zero_invalid=True)
            frames.append(b);infos.append({**info,**meta,"archive_rows":n,"excluded_late_offline_rows":n-len(d)})
    return frames,infos

def colombia(path):
    with zipfile.ZipFile(path) as z:raw,meta=member(z,"Monteria_Aquaculture_Data.xlsx")
    d=pd.read_excel(io.BytesIO(raw),sheet_name="Hourly Data")
    f=base_frame(pd.to_datetime(d.DateTime,errors="raise"),d,
                 {"temperature_c":"Temperature","ph":"pH","do_mg_l":"Dissolved_Oxygen","turbidity_ntu":"Turbidity"})
    b,info=summarize(f,source="colombia",series="monteria_hourly",site="monteria_pond",species="Nile tilapia",
                      clock="recorded local; timezone not independently verified",cadence=3600)
    return [b],[{**info,**meta,"daily_averages":"excluded: duplicate aggregation"}]

def ku(path):
    frames=[];infos=[]
    with zipfile.ZipFile(path) as z:
        for depth in (30,60):
            raw,meta=member(z,f"Sensor data for {depth} cm.xlsx")
            d=pd.read_excel(io.BytesIO(raw));d.columns=d.columns.str.strip()
            m={"temperature_c":"Temperature (°C)","turbidity_ntu":"Turbidity (NTU)"}
            if "pH" in d:m["ph"]="pH"
            f=base_frame(pd.to_datetime(d["Date and Time"],format="%Y-%m-%d %H:%M:%S",errors="coerce"),d,m)
            b,info=summarize(f,source="ku_mwq",series=f"ku_{depth}cm",site="ku_same_pond",species="not_reported",
                             clock="recorded local; timezone not independently verified")
            frames.append(b);infos.append({**info,**meta,"depth_cm":depth})
    return frames,infos

def indonesia(path):
    with zipfile.ZipFile(path) as z:raw,meta=member(z,"pond_iot_2023_raw.csv")
    d=pd.read_csv(io.BytesIO(raw))
    if d.id.duplicated().any():raise ValueError("Duplicate source row IDs")
    f=base_frame(pd.to_datetime(d.created_date,format="%m/%d/%Y %H:%M",errors="coerce"),d,
                 {"temperature_c":"water_temp","ph":"water_pH","tds_mg_l":"TDS"})
    b,info=summarize(f,source="indonesia",series="indonesia_raw_minutes",site="indonesia_aquaponic_pond",species="not_reported",
                     clock="recorded local minute precision; no sub-minute reconstruction",precise=False)
    return [b],[{**info,**meta,"filtered_file":"excluded: subset of raw file",
                 "TDS_unit":"mg/L (ppm) as described by source; no conductivity conversion"}]

def aqua_files(path):
    if path.is_dir():
        for p in sorted(path.rglob("*.csv")):
            if re.fullmatch(r"iotpond\d+\.csv",p.name,re.I):yield p.name,p.read_bytes()
    else:
        with zipfile.ZipFile(path) as z:
            for n in sorted(z.namelist()):
                name=Path(n).name
                if re.fullmatch(r"iotpond\d+\.csv",name,re.I):yield name,z.read(n)

def unit_header(v):
    if not v:return "not_available"
    if "ntu" in normalize(v):return "NTU_reported"
    if re.search(r"mg\s*/\s*l",v,re.I):return "mg/L_reported_unverified"
    if re.search(r"g\s*/\s*ml",v,re.I):return "g/ml_reported_unverified"
    return "unit_not_reported"

def aqua(path,audit,manifest,allow_partial=False):
    expected={x["file"].lower():x for x in json.loads(audit.read_text(encoding="utf8"))["files"]}
    files=list(aqua_files(path))
    names={n.lower() for n,_ in files}
    if len(names)!=len(files) or not names or not names<=set(expected):raise ValueError("Unexpected or duplicate IoTPond files")
    if names!=set(expected) and not allow_partial:raise ValueError("Full AquaSmart requires all audited ponds; pass --allow-partial-aquasmart explicitly")
    parts=[];metas={};units={}
    for n,raw in files:
        e=expected[n.lower()]
        exact=sha(raw)==e["sha256_read_bytes"]
        crlf=raw.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
        if not exact and sha(crlf)!=e["sha256_read_bytes"]:raise ValueError("Source hash mismatch "+n)
        d=pd.read_csv(io.BytesIO(raw),dtype=str,index_col=False,encoding="utf-8-sig",low_memory=False)
        if len(d)!=e["rows"]:raise ValueError("Source row mismatch "+n)
        cols={}
        for s,p in SENSORS.items():
            m=[c for c in d if re.match(p,normalize(c))]
            if len(m)>1:raise ValueError("Ambiguous header "+n)
            if m:cols[s]=m[0]
        time,explicit=parse_clock(d[timestamp_column(d)])
        time=time.where(explicit).dt.tz_localize(None)
        # Preserve reported DO and nutrient units only, do not trust even the
        # mg/L oxygen column from pond8 given documented questionable readings.
        m={"temperature_c":cols["temperature"],"ph":cols["ph"],"oxygen_reported":cols["oxygen"]}
        if "turbidity" in cols:m["turbidity_reported"]=cols["turbidity"]
        if "ntu" in normalize(cols.get("turbidity","")):m["turbidity_ntu"]=cols["turbidity"]
        for s in ("ammonia","nitrate"):
            if s in cols:m[s+"_reported"]=cols[s]
        f=base_frame(time,d,m);f["_series"]=n.lower().removesuffix(".csv")
        # Raw four-sensor fingerprint also includes undocumented turbidity.
        f["_finger_turbidity"]=numeric(d[cols["turbidity"]]) if "turbidity" in cols else np.nan
        parts.append(f)
        key=f["_series"].iloc[0];metas[key]={"file":n,"sha256":sha(raw),"audited_sha256":e["sha256_read_bytes"],
                   "hash_match":"exact" if exact else "CRLF_line_endings_verified","source_rows":len(d)}
        units[key]={s+"_reported":unit_header(cols.get(s)) for s in ("oxygen","ammonia","nitrate","turbidity")}
    f=pd.concat(parts,ignore_index=True)
    keys=["time","temperature_c","ph","oxygen_reported","_finger_turbidity"]
    complete=f[keys].notna().all(axis=1)
    # Remove copies in other ponds only; same-pond repeated timestamps are handled
    # later. Canonical first pond is lexicographic, matching earlier V3 protocol.
    valid=f.loc[complete,keys+["_series"]]
    ordered=valid.sort_values("_series",kind="stable")
    first=ordered.groupby(keys,sort=False)["_series"].transform("first")
    duplicated_idx=ordered.index[ordered["_series"]!=first]
    dup=f.loc[duplicated_idx].groupby("_series").size().to_dict()
    f=f.drop(index=duplicated_idx)
    cuts=json.loads(manifest.read_text(encoding="utf8"))["split_cutoffs_utc"]
    c1,c2=[pd.Timestamp(s).tz_localize(None) for s in cuts]
    frames=[];infos=[]
    for key,g in f.groupby("_series",sort=True):
        b,info=summarize(g,source="aquasmart",series=key,site=key,species="catfish (source study)",
                         clock="UTC from explicit source time zone",units=units[key])
        b["do_mg_l_status"]="reported_unit_or_quality_not_validated"
        if "turbidity_ntu" not in g or g.turbidity_ntu.isna().all():b["turbidity_ntu_status"]="reported_unit_not_validated"
        begin=b.timestamp-pd.Timedelta(minutes=1)
        b["partition"]=np.select([b.timestamp<=c1,(begin>=c1)&(b.timestamp<=c2),begin>=c2],
                                 ["train","validation","test"],default="boundary_excluded")
        frames.append(b);infos.append({**info,**metas[key],"cross_pond_duplicate_rows_excluded":int(dup.get(key,0))})
    return frames,infos,sorted(set(expected)-names)

def ready_windows(b,fields):
    """Mark anchors with fully observed 5-min history & future in same
    series, same partition. No labels or interpolation."""
    result=pd.Series(False,index=b.index)
    usable=b[fields].notna().all(axis=1)&b.quality_scope.eq("minute_candidate")&~b.partition.eq("boundary_excluded")
    for _,g in b.loc[usable].groupby(["series_id","partition"],sort=False):
        g=g.sort_values("timestamp")
        diff=g.timestamp.diff().dt.total_seconds().ne(60)
        ids=diff.cumsum()
        for _,part in g.groupby(ids,sort=False):
            if len(part)>=11:result.loc[part.index[5:-5]]=True
    return result

def write_csv(d,path):
    d.to_csv(path,index=False,lineterminator="\n")
    return {"rows":len(d),"sha256":sha(path.read_bytes())}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("oman","colombia","ku","indonesia"):
        p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--aquasmart",type=Path)
    p.add_argument("--aquasmart-audit",type=Path)
    p.add_argument("--allow-partial-aquasmart",action="store_true")
    p.add_argument("--v2-manifest",type=Path,default=ROOT/"full_chronological_split_summary_v2.json")
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    frames=[];infos=[]
    for name,fn in (("oman",oman),("colombia",colombia),("ku",ku),("indonesia",indonesia)):
        f,m=fn(getattr(a,name));frames+=f;infos+=m
    missing="all AquaSmart ponds not provided"
    if a.aquasmart:
        if not a.aquasmart_audit:raise ValueError("--aquasmart-audit required")
        f,m,missing=aqua(a.aquasmart,a.aquasmart_audit,a.v2_manifest,a.allow_partial_aquasmart);frames+=f;infos+=m
    b=pd.concat(frames,ignore_index=True).sort_values(["source","series_id","timestamp"],kind="stable").reset_index(drop=True)
    if b[["series_id","timestamp"]].duplicated().any():raise AssertionError("duplicate canonical key")
    b["periodic_1min_candidate"]=b.quality_scope.eq("minute_candidate")&~b.partition.eq("boundary_excluded")
    b["tp_available"]=b[["temperature_c","ph"]].notna().all(axis=1)
    b["tp_do_available"]=b[["temperature_c","ph","do_mg_l"]].notna().all(axis=1)
    b["tp_window_5min_ready"]=ready_windows(b,["temperature_c","ph"])
    b["tp_do_window_5min_ready"]=ready_windows(b,["temperature_c","ph","do_mg_l"])
    head=["source","series_id","site_group","species","timestamp","clock_basis","timestamp_kind","cadence_s","partition","quality_scope",
          "periodic_1min_candidate",*MAIN,*[s+"_status" for s in MAIN],"tp_available","tp_do_available","tp_window_5min_ready","tp_do_window_5min_ready",
          "raw_records","retained_records","distinct_recorded_timestamps"]
    b=b[head+[c for c in b if c not in head]]
    core=head+[c for c in b if c.endswith(("_mad","_range","_valid_count")) and any(c.startswith(s+"_") for s in MAIN)]
    files={}
    files["unified_real_water_quality.csv"]=write_csv(b,a.output_dir/"unified_real_water_quality.csv")
    for filename,mask in (("tinyml_1min_temperature_ph.csv",b.periodic_1min_candidate&b.tp_available),
                          ("tinyml_1min_temperature_ph_do.csv",b.periodic_1min_candidate&b.tp_do_available),
                          ("unified_3sensor_all_cadences.csv",b.tp_do_available),
                          ("external_hourly_colombia.csv",b.cadence_s.eq(3600))):
        files[filename]=write_csv(b.loc[mask,core],a.output_dir/filename)
    counts=[]
    for (src,sid),g in b.groupby(["source","series_id"],sort=True):
        counts.append({"source":src,"series_id":sid,"rows":len(g),"cadence_s":int(g.cadence_s.iloc[0]),
                       "valid":{s:int(g[s].notna().sum()) for s in MAIN},
                       "tp_1min":int((g.periodic_1min_candidate&g.tp_available).sum()),
                       "tp_do_1min":int((g.periodic_1min_candidate&g.tp_do_available).sum()),
                       "tp_5min_ready":int(g.tp_window_5min_ready.sum()),"tp_do_5min_ready":int(g.tp_do_window_5min_ready.sum()),
                       "partitions":g.partition.value_counts().to_dict()})
    report={"schema_version":"1.0","sources":DOIS,"aquasmart_missing_ponds":missing,
            "files":files,"source_members":infos,"counts":counts,
            "notes":["Derived from source measurements; not independent biological labels, no interpolation or missing-sensor imputation.",
             "AquaSmart oxygen, ammonia and nitrate retained only in *_reported fields with reported units; no DO conversion, pond8 also excluded from trusted DO. Turbidity without explicit NTU is reported only.",
             "Indonesia retained as quality-only due recorded minute resolution and pH disagreements; repeated recorded minute is not necessarily duplicate.",
             "Colombia native hourly data never resampled; separate cadence. KU depths are different series of same pond.",
             "Minute medians require every retained observation for that sensor valid and source minimum count (Oman 5 distinct timestamps; other sources 1); nulls indicate absent or invalid.",
             "Readiness means contiguous 11 observations (five history + anchor + five future) in same partition/source; no actual ML label computed.",
             "Do not use source/site identifiers as learned numeric measurements; same-site splits not external-generalization proof."]}
    (a.output_dir/"unification_manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({"files":files,"missing_aquasmart":missing,"counts":counts},indent=2,allow_nan=False))

if __name__=="__main__":main()
