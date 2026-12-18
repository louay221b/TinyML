import unittest
import pandas as pd
import numpy as np
from extend_native import runs_summary,to_native,stats,RAW

class NativeTest(unittest.TestCase):
    def test_runs(self):
        t=pd.date_range("2025-01-01",periods=11,freq="min")
        self.assertEqual(runs_summary(t,60)["anchors_5_before_5_after"],1)
        self.assertEqual(runs_summary(t.delete(5),60)["anchors_5_before_5_after"],0)
        self.assertEqual(runs_summary(pd.date_range("2025-01-01",periods=30,freq="20min"),60)["anchors_5_before_5_after"],0)

    def test_native_preserves_and_excludes(self):
        d=pd.DataFrame({"t":["2025-01-01 00:00:00","2025-01-01 00:20:00"],"temp":[-129.95,27.],"ph":[7.,7.],"do":[0.,8.]})
        n=to_native(d,"demo","series","site",{"temperature_reported":"temp","ph_reported":"ph","oxygen_reported":"do"},"t","%Y-%m-%d %H:%M:%S")
        self.assertEqual(n.temperature_reported.tolist(),[-129.95,27.])
        self.assertEqual(n.oxygen_reported.tolist(),[0.,8.])
        self.assertEqual(n.native_screen_complete.tolist(),[False,True])
        self.assertTrue(n.do_mg_l.isna().all())
        self.assertFalse(n.periodic_1min_candidate.any())
        self.assertTrue(n.partition.eq("quality_only").all())
        self.assertTrue(n.cadence_s.isna().all())

    def test_duplicates_fail(self):
        d=pd.DataFrame({"t":["2025-01-01 00:00:00"]*2,"temp":[1,2]})
        with self.assertRaises(ValueError):
            to_native(d,"demo","series","site",{"temperature_reported":"temp"},"t","%Y-%m-%d %H:%M:%S")

if __name__=="__main__":unittest.main()
