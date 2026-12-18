import unittest
import numpy as np
import pandas as pd
from build_unified import summarize,ready_windows,exact_time_collapse

def meta(**kwargs):
    return dict(source="oman",series="oman_offline",site="oman",species="tilapia",clock="local",**kwargs)

class UnificationTests(unittest.TestCase):
    def test_no_fake_readings_or_missing_sensor_imputation(self):
        d=pd.DataFrame({"time":pd.to_datetime(["2026-03-28 12:00:04","2026-03-28 12:00:30","2026-03-28 12:03:00"]),
                        "temperature_c":[27.,28.,29.],"ph":[7.5,7.7,8.]})
        b,_=summarize(d,**meta())
        self.assertEqual(len(b),2)
        self.assertEqual(b.timestamp.iloc[0],pd.Timestamp("2026-03-28 12:01"))
        self.assertEqual(b.timestamp.iloc[1],pd.Timestamp("2026-03-28 12:04"))
        self.assertEqual(b.temperature_c.iloc[0],27.5)
        self.assertTrue(b.do_mg_l.isna().all())
        self.assertTrue((b.do_mg_l_status=="not_measured").all())

    def test_invalid_and_duplicate_conflicts_not_averaged(self):
        d=pd.DataFrame({"time":pd.to_datetime(["2026-03-28 12:00:01"]*2+["2026-03-28 12:00:05"]),
                        "temperature_c":[27.,27.,27.],"ph":[7.,8.,7.],"do_mg_l":[5.,5.,0.]})
        b,info=summarize(d,**meta(do_zero_invalid=True))
        self.assertEqual(info["collapsed_same_precise_timestamp_rows"],1)
        self.assertEqual(b.raw_records.iloc[0],3)
        self.assertEqual(b.retained_records.iloc[0],2)
        self.assertTrue(pd.isna(b.ph.iloc[0]));self.assertTrue(pd.isna(b.do_mg_l.iloc[0]))
        self.assertEqual(b.ph_status.iloc[0],"invalid_or_incomplete")
        self.assertEqual(b.temperature_c.iloc[0],27.)

    def test_minute_precision_not_deduplicated_by_timestamp(self):
        d=pd.DataFrame({"time":pd.to_datetime(["2026-03-28 12:00:00"]*3),"ph":[6.,7.,9.]})
        b,_=summarize(d,source="indonesia",series="i",site="i",species="unknown",clock="minute",precise=False)
        self.assertEqual(b.retained_records.iloc[0],3)
        self.assertEqual(b.distinct_recorded_timestamps.iloc[0],1)
        self.assertEqual(b.ph.iloc[0],7.)
        self.assertTrue(b.ph_v2_reference_disagreement.iloc[0])
        self.assertEqual(b.quality_scope.iloc[0],"quality_only")

    def test_hourly_stays_hourly(self):
        d=pd.DataFrame({"time":pd.date_range("2024-01-01",periods=3,freq="h"),"temperature_c":[27,28,29]})
        b,_=summarize(d,source="colombia",series="co",site="co",species="tilapia",clock="local",cadence=3600)
        self.assertEqual(len(b),3);self.assertEqual(b.timestamp.iloc[0],d.time.iloc[0])
        self.assertTrue((b.cadence_s==3600).all())

    def test_window_does_not_cross_gap_series_or_partition(self):
        t=pd.date_range("2026-01-01",periods=22,freq="min")
        b=pd.DataFrame({"timestamp":t,"series_id":"a","partition":["train"]*11+["test"]*11,
                        "quality_scope":"minute_candidate","temperature_c":27.,"ph":7.})
        v=ready_windows(b,["temperature_c","ph"])
        self.assertEqual(np.flatnonzero(v).tolist(),[5,16])
        b.loc[8,"ph"]=np.nan
        v=ready_windows(b,["temperature_c","ph"])
        self.assertEqual(np.flatnonzero(v).tolist(),[16])
        b.loc[16:,"series_id"]="b"
        self.assertEqual(int(ready_windows(b,["temperature_c","ph"]).sum()),0)

if __name__=="__main__":unittest.main()
