"""Prepare a provenance-preserving, three-sensor multirate candidate view.

No imputation, resampling, label generation, fitting, or changes to V7.
Requires pandas >=2 and numpy. Source files remain outside Git.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

SENSORS = ["temperature_c", "ph", "do_mg_l"]
FLAGS = ["qc_time", "qc_do", "qc_ph"]
EXPECTED_GAIN = "6caebec50dc05806ce534e50b36f2b35acc061836dc21a64a34a469f0b433e3f"
FWI_URL = "https://github.com/fish-welfare-initiative/Data-Campaign-Data"
FWI_IDS = "3b2f3973 858b914c 148f1633 29660d32 3eab831e c9cdacda 573a2826 4f79fc8d 0f143c64 0677080b ca187575 3ed4df8e b3d128ac 45e1cde5 176528d3 d52ddb31 6ca69422".split()
EXPECTED_FWI = dict(zip(FWI_IDS, """da25c26a6e14c0f40baed78651d7bc44917e3d95 b7eaf9a97c2e34b5bf6cf788e33b6b63ce77f4f4 2e71848b4dc78c982413e86e32cf874c5dcb9654 03bc40fdf3ca91cd7a4057d8bf632f49a11e7373 8218e6894e3a869efdf196365e1fb55599b5cb2a 38230b4530505b768043bf164999e4863969413d 90208306fe08dcbcc859291fc67fc89559fca264 d0b9dd8c5c5380cf38fae9dae2b7a13e22e3686a a82fbd3a321afe1fac7c846841da5822df201889 50a1de266889fb2acdcf11511fac02186f3baf32 781884e2a7bb7873efd3e8a37a45b8030255179e 254c1f0f3442ec32a8bc1d3401464335938fa747 8d83580711b087ac93850785d2ddef8210e202d8 203b92eeede7031f2c21592210dc3fae1c639a3f 3cc22b9880d2cc74fd5e20d3ffd339bea0e7bae9 ad0ada61ab9fa270c4cf19ed3f6d742add627e53 ba8bc3d06f97c5e01f1241769507bb373e299781""".split()))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def git_sha(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

def physical_screen(d):
    # Broad, nonbiological diagnostic checks; zeros are conservative exclusions.
    return (np.isfinite(d[SENSORS]).all(axis=1) & d.temperature_c.between(0, 50)
            & d.ph.gt(0) & d.ph.le(14) & d.do_mg_l.gt(0))

def populate(d, source, site, series, species, cadence, basis, kind, role):
    d = d.copy()
    d["source"], d["site_group"], d["series_id"] = source, site, series
    d["species"], d["reference_cadence_s"] = species, cadence
    d["clock_basis"], d["timestamp_kind"], d["evaluation_role"] = basis, kind, role
    return d

def legacy(path):
    with zipfile.ZipFile(path) as z:
        member = z.read("unified_3sensor_all_cadences.csv")
    from io import BytesIO
    d = pd.read_csv(BytesIO(member))
    assert set(d.source) == {"oman", "colombia"} and len(d) == 19486
    assert (d[[s+"_status" for s in SENSORS]] == "valid").all().all()
    d["timestamp_recorded"] = d.timestamp
    d["_time"] = pd.to_datetime(d.timestamp, errors="raise")
    d["timestamp_utc"] = ""
    oman = d.source.eq("oman")
    d.loc[oman,"timestamp_utc"] = d.loc[oman,"_time"].dt.tz_localize("Asia/Muscat").dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    d["reference_cadence_s"] = d.cadence_s
    d["evaluation_role"] = np.where(oman,"legacy_v7_development_and_replay","external_hourly_previously_screened")
    d["source_partition"] = d.partition
    d["source_rows"] = d.index + 1
    d["source_file"] = "unified_3sensor_all_cadences.csv"
    d["quality_status"] = "legacy_screened"
    for c in FLAGS: d[c] = ""
    return d, {"zip_sha256":sha(Path(path).read_bytes()),"member_sha256":sha(member),"rows":len(d)}

def gain(path):
    raw = Path(path).read_bytes()
    if sha(raw) != EXPECTED_GAIN: raise ValueError("Unexpected GAIN archive hash")
    files = {"ph":"inflow_PH_sensor.csv","do_mg_l":"inflow_o2_sensor.csv","temperature_c":"inflow_temperature_sensor.csv"}
    dfs=[]; stats={}
    with zipfile.ZipFile(path) as z:
        for col, name in files.items():
            df=pd.read_csv(z.open(name))
            df.columns=["timestamp_recorded",col]
            df["_time"]=pd.to_datetime(df.timestamp_recorded, utc=True, errors="raise").dt.tz_localize(None)
            if df._time.duplicated().any(): raise ValueError("Duplicate GAIN sensor timestamp")
            df[col+"_source_row"]=df.index+1
            stats[name]={"rows":len(df),"median_native_gap_s":float(df._time.sort_values().diff().dt.total_seconds().median()),"sha256":sha(z.read(name))}
            dfs.append(df.drop(columns="timestamp_recorded"))
    d=dfs[0].merge(dfs[1], on="_time",validate="one_to_one").merge(dfs[2],on="_time",validate="one_to_one")
    assert len(d)==81234
    d["timestamp_utc"]=d._time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    d["timestamp_recorded"]=d.timestamp_utc
    d=populate(d,"gain_poland","nowe_czarnowo_farm","gain_inflow","carp (source study)",124,"explicit UTC","exact_common_sensor_timestamp","new_external_candidate_unassigned")
    d["source_partition"]="unassigned"; d["source_file"]=";".join(files.values())
    d["source_rows"] = d["ph_source_row"].astype(str)+";"+d["do_mg_l_source_row"].astype(str)+";"+d["temperature_c_source_row"].astype(str)
    for c in FLAGS: d[c]=""
    d["quality_status"]=np.where(physical_screen(d),"broad_screen_pass","physical_screen_fail")
    return d, {"zip_sha256":sha(raw),"source_files":stats,"exact_triplets":len(d),"outflow_excluded":"pH file header only"}

def fwi(directory):
    all_d=[]; audits=[]; exclusions=[]
    for pond in FWI_IDS:
        p=Path(directory)/f"ara2_{pond}.csv"; raw=p.read_bytes()
        if git_sha(raw)!=EXPECTED_FWI[pond]: raise ValueError(f"Unexpected FWI blob: {p}")
        d=pd.read_csv(p,keep_default_na=True)
        d=d.rename(columns={"Date/Time (IST)":"timestamp_recorded","DO (mg/L)":"do_mg_l","pH":"ph","Temperature (°C)":"temperature_c","QC_Flag_DateTime":"qc_time","QC_Flag_DO":"qc_do","QC_Flag_pH":"qc_ph"})
        d["source_rows"]=d.index+1
        for c in FLAGS: d[c]=d[c].fillna("").str.strip()
        d["_time"]=pd.to_datetime(d.timestamp_recorded,errors="raise")
        d["timestamp_utc"]=d._time.dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        d=populate(d,"fwi_india","fwi_india_campaign",f"ara2_{pond}","not assigned",900,"recorded IST (UTC+05:30)","recorded_native","new_external_candidate_unassigned")
        d["source_partition"]="unassigned";d["source_file"]=p.name
        nr=len(d)
        positive=int(physical_screen(d).sum())
        flag_free=d[FLAGS].eq("").all(axis=1)
        pre_screen=int((physical_screen(d)&flag_free).sum())
        # At a duplicate timestamp, any differing sensor or QC field makes the
        # entire timestamp ambiguous. Identical data are collapsed once.
        cmp=SENSORS+FLAGS
        dup=d[d._time.duplicated(keep=False)]
        conflict_times=dup.groupby("_time")[cmp].nunique(dropna=False).gt(1).any(axis=1)
        conflict_times=conflict_times[conflict_times].index
        conflict=d._time.isin(conflict_times)
        identical=(~conflict)&d._time.duplicated(keep="first")
        ex=d[conflict|identical].copy()
        ex["exclusion_reason"]=np.where(conflict.loc[ex.index],"conflicting_timestamp","identical_duplicate")
        exclusions.append(ex)
        d=d[~(conflict|identical)].copy()
        phys=physical_screen(d); unflagged=d[FLAGS].eq("").all(axis=1)
        d["quality_status"]=np.select([~phys,~unflagged],["physical_screen_fail","source_qc_flagged"],default="broad_screen_pass")
        audits.append({"file":p.name,"git_blob_sha":git_sha(raw),"sha256":sha(raw),"input_rows":nr,
          "pre_duplicate_physical_pass":positive,"pre_duplicate_strict_pass":pre_screen,
          "conflicting_timestamps":len(conflict_times),"conflicting_rows":int(conflict.sum()),"identical_duplicates_removed":int(identical.sum()),
          "unique_retained_rows":len(d),"physical_screen_fail":int((~phys).sum()),"source_qc_flagged_retained":int((phys&~unflagged).sum()),"strict_candidate":int((phys&unflagged).sum())})
        all_d.append(d)
    return pd.concat(all_d,ignore_index=True),pd.concat(exclusions,ignore_index=True),audits

COLS=["source","site_group","series_id","species","timestamp_recorded","timestamp_utc","clock_basis","timestamp_kind",
      "reference_cadence_s","actual_elapsed_s","source_partition","evaluation_role","temperature_c","ph","do_mg_l",
      "quality_status","qc_time","qc_do","qc_ph","strict_candidate","candidate_segment","source_file","source_rows"]

def segment(d):
    d=d.sort_values(["source","series_id","_time"]).reset_index(drop=True)
    assert not d.duplicated(["source","series_id","_time"]).any()
    d["strict_candidate"]=d.quality_status.isin(["legacy_screened","broad_screen_pass"])
    key=["source","series_id"]
    d["actual_elapsed_s"]=d.groupby(key)._time.diff().dt.total_seconds()
    prev_ok=d.groupby(key).strict_candidate.shift(fill_value=False)
    prev_partition=d.groupby(key).source_partition.shift()
    # A conservative candidate segmentation, not a biological or prediction horizon.
    # Legacy fixed-rate streams must match the exact interval. GAIN and FWI
    # split on intervals exceeding 1.5x their reference interval.
    limit=d.reference_cadence_s*np.where(d.source.isin(["oman","colombia"]),1.,1.5)
    gap=d.actual_elapsed_s.isna() | d.actual_elapsed_s.gt(limit) | d.actual_elapsed_s.le(0)
    gap |= d.source.isin(["oman","colombia"]) & d.actual_elapsed_s.ne(d.reference_cadence_s)
    starts=d.strict_candidate & (~prev_ok | gap | d.source_partition.ne(prev_partition))
    ids=starts.groupby([d.source,d.series_id]).cumsum()
    d["candidate_segment"]=np.where(d.strict_candidate,d.series_id+":"+ids.astype(str),"")
    return d

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",required=True);p.add_argument("--gain",required=True);p.add_argument("--fwi-dir",required=True)
    p.add_argument("--output-dir",required=True);a=p.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=False)
    b,ba=legacy(a.base);g,ga=gain(a.gain);f,exc,fa=fwi(a.fwi_dir)
    d=segment(pd.concat([b,g,f],ignore_index=True))
    candidate=d[d.strict_candidate].copy()
    d[COLS].to_csv(out/"unified_3sensor_multirate_all.csv",index=False)
    candidate[COLS].to_csv(out/"unified_3sensor_multirate_strict.csv",index=False)
    # Source line indexes and reason only; originals remain available separately.
    exc[["source","series_id","timestamp_recorded","source_file","source_rows","exclusion_reason"]].to_csv(out/"fwi_duplicate_exclusions.csv",index=False)
    summary=[]
    for source,s in d.groupby("source",sort=False):
        c=s[s.strict_candidate];lens=c.groupby("candidate_segment").size()
        summary.append({"source":source,"retained_rows":len(s),"strict_candidate_rows":len(c),"series":int(s.series_id.nunique()),"site_groups":int(s.site_group.nunique()),
          "median_elapsed_s":float(s.actual_elapsed_s.median()),"segments":len(lens),"segments_ge_11":int(lens.ge(11).sum()),"rows_in_segments_ge_11":int(lens[lens.ge(11)].sum()),"max_segment_rows":int(lens.max()),
          "strict_ranges":{v:[float(c[v].min()),float(c[v].max())] for v in SENSORS}})
    assert len(b)==19486 and len(g)==81234 and sum(x["input_rows"] for x in fa)==72750
    assert int(d.source.eq("fwi_india").sum())+len(exc)==72750
    assert not d.duplicated(["source","series_id","timestamp_recorded"]).any()
    assert candidate[SENSORS].notna().all().all()
    assert candidate[candidate.source.eq("fwi_india")][FLAGS].eq("").all().all()
    assert d.loc[d.source.eq("colombia"),"timestamp_utc"].eq("").all()
    audit={"scope":"three-sensor multirate supplement, not V7 minute dataset or prediction-labelled dataset","base":ba,"gain":ga,"fwi":fa,
           "total_retained":len(d),"total_strict_candidate":len(candidate),"duplicate_excluded_fwi_rows":len(exc),"sources":summary,
           "output_sha256":{p.name:sha(p.read_bytes()) for p in out.glob("*.csv")}}
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in audit.items() if k not in ["fwi","gain","base"]},indent=2))

if __name__=="__main__": main()
