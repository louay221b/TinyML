import unittest
import numpy as np
import pandas as pd
from audit_external_sources import event_audit, minute_bins
from prepare_sensor_targets import build_segment, features

class AuditTests(unittest.TestCase):
    def test_confirmed_onset(self):
        t=np.arange(30)*60.;x=np.full(30,7.);x[10:13]=9.
        v=np.ones(30,dtype=bool)
        r=event_audit(t,x,v,v,(6.5,8.2))
        self.assertEqual((r["predictable_distinct_onsets"],r["positive_windows"]),(1,4))
        a,l,c,on=build_segment(t,x,(6.5,8.2))
        self.assertEqual(int((on>=0).sum()),4)
        self.assertEqual(set(on[on>=0]),{10})
        self.assertTrue((t[c]-t[a]>=300).all())
        self.assertTrue((x[a]==7).all())
        last,mean,std,delta=features(x,t,a,l)
        np.testing.assert_allclose(last,x[a])
    def test_no_confirmation_in_horizon(self):
        t=np.arange(30)*60.;x=np.full(30,7.);x[10]=9.
        v=np.ones(30,dtype=bool)
        self.assertEqual(event_audit(t,x,v,v,(6.5,8.2))["positive_windows"],0)
    def test_missing_breaks(self):
        t=np.arange(30)*60.;x=np.full(30,7.);x[10:13]=9.
        valid=np.ones(30,dtype=bool);valid[9]=False
        self.assertEqual(event_audit(t,x,valid,valid,(6.5,8.2))["positive_windows"],0)
    def test_consensus_and_causal_minute(self):
        f=pd.DataFrame({"time":pd.to_datetime(["2023-01-01 12:00:01","2023-01-01 12:00:20","2023-01-01 12:01:00"]),
                        "ph":[7.,9.,7.],"temperature":[26.,26.,26.]})
        b,_=minute_bins(f)
        self.assertEqual(b.index[0],pd.Timestamp("2023-01-01 12:01:00"))
        self.assertEqual(b.ph.iloc[0],8.)
        self.assertTrue(b.ph_valid.iloc[0])
        self.assertFalse(b.ph_consensus.iloc[0])
        self.assertTrue(b.ph_consensus.iloc[1])

if __name__=="__main__":unittest.main()
