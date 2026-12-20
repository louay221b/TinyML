import unittest
import numpy as np
import pandas as pd
from prepare_multirate import physical_screen, segment, git_sha

class TestMultirate(unittest.TestCase):
    def test_numeric_screen_is_not_biological_threshold(self):
        d=pd.DataFrame({"temperature_c":[25,25,25,25,25,25],
                        "ph":[5,8,8,15,8,8],"do_mg_l":[.1,25.56,0,3,np.inf,np.nan]})
        self.assertEqual(physical_screen(d).tolist(),[True,True,False,False,False,False])

    def test_segment_breaks_on_flag_gap_and_partition(self):
        d=pd.DataFrame({"source":["gain_poland"]*7,"series_id":["s"]*7,
              "_time":pd.to_datetime("2020-01-01")+pd.to_timedelta([0,124,248,372,496,900,1024],unit="s"),
              "source_partition":["a"]*6+["b"],
              "quality_status":["broad_screen_pass"]*2+["source_qc_flagged"]+["broad_screen_pass"]*4,
              "reference_cadence_s":[124]*7})
        r=segment(d)
        self.assertEqual(r.candidate_segment.tolist(),["s:1","s:1","","s:2","s:2","s:3","s:4"])
        self.assertEqual(r.actual_elapsed_s.iloc[5],404)

    def test_fixed_interval_cannot_bridge_gap(self):
        d=pd.DataFrame({"source":["oman"]*3,"series_id":["s"]*3,
              "_time":pd.to_datetime("2020-01-01")+pd.to_timedelta([0,60,180],unit="s"),
              "source_partition":["a"]*3,"quality_status":["legacy_screened"]*3,
              "reference_cadence_s":[60]*3})
        self.assertEqual(segment(d).candidate_segment.tolist(),["s:1","s:1","s:2"])

    def test_git_blob_hash(self):
        self.assertEqual(git_sha(b""),"e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")

if __name__=="__main__": unittest.main()
