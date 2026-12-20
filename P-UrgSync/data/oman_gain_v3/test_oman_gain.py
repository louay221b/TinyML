import unittest
import pandas as pd
import numpy as np
from prepare_oman_gain import segment, window_counts, future_departure_audit, describe

def trace(source, seconds, partition=None, temp=None, ph=None, oxygen=None):
    n=len(seconds)
    d=pd.DataFrame({"source":[source]*n,"series_id":["test"]*n,
        "source_partition":partition or ["external"]*n,
        "_time":pd.Timestamp("2020-01-01",tz="UTC")+pd.to_timedelta(seconds,unit="s"),
        "temperature_c":temp or [25.]*n,"ph":ph or [7.]*n,"do_mg_l":oxygen or [5.]*n})
    d["timestamp_utc"]=d._time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return d

class TestOmanGain(unittest.TestCase):
    def test_native_irregular_gap_and_partition(self):
        d=segment(trace("gain_poland",[0,124,249,435,622,746],["a","a","a","a","a","b"]))
        self.assertEqual(d.reset_required.tolist(),[True,False,False,False,True,True])
        self.assertTrue(np.isnan(d.segment_elapsed_s.iloc[4]))
        self.assertEqual(d.actual_elapsed_s.iloc[4],187)
    def test_oman_fixed_interval_and_boundary(self):
        d=segment(trace("oman",[0,60,120,240,300],["train","train","validation","validation","validation"]))
        self.assertEqual(d.reset_required.tolist(),[True,False,True,True,False])
    def test_no_cross_source_segment(self):
        d=segment(pd.concat([trace("oman",[0,60]),trace("gain_poland",[0,124])]))
        self.assertEqual(d.segment_id.nunique(),2)
        self.assertEqual(int(d.reset_required.sum()),2)
    def test_repeated_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            segment(trace("gain_poland",[0,124,124]))
    def test_coverage_and_future_excursion_at_boundary(self):
        seconds=list(range(0,721,60))
        x=[7.]*len(seconds);x[10]=7.31  # time=600, exactly +300 from t=300
        d=segment(trace("oman",seconds,ph=x))
        self.assertEqual(window_counts(d),{"bracketed_past_and_future_300s_anchors":3,"both_exact_300s_endpoints_anchors":3})
        s=future_departure_audit(d)
        self.assertEqual(s["per_sensor"]["ph"]["positive_anchors"],3)
        self.assertEqual(s["per_sensor"]["ph"]["consecutive_positive_anchor_runs"],1)
    def test_future_outside_horizon_not_used(self):
        seconds=list(range(0,661,60));x=[7.]*len(seconds);x[11]=7.31
        d=segment(trace("oman",seconds,ph=x))
        # t=300 is eligible, t=360 is eligible; only t=360 includes t=660.
        self.assertEqual(future_departure_audit(d)["per_sensor"]["ph"]["positive_anchors"],1)
    def test_never_bridge_gap_to_count_changes(self):
        d=segment(trace("gain_poland",[0,124,500,624],ph=[7,7,8,8]))
        self.assertEqual(describe(d)["adjacent_change_audit"]["ph"]["adjacent_exceedances"],0)
    def test_threshold_equal_not_exceedance(self):
        d=segment(trace("oman",[0,60,120],ph=[7,7.2,7.41]))
        self.assertEqual(describe(d)["adjacent_change_audit"]["ph"]["adjacent_exceedances"],1)

if __name__=="__main__":unittest.main()
