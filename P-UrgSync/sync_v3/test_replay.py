import unittest
import numpy as np
import pandas as pd
from replay import as_trace, contexts, benefit, replay, score_table, select, SENSORS, BUDGET

def trace(x,t=None):
    x=np.array(x,float)
    if t is None:t=pd.date_range("2026-04-01",periods=len(x),freq="min")
    return as_trace(pd.DataFrame(x,index=t,columns=SENSORS))

class ReplayTests(unittest.TestCase):
    def test_counterfactual_benefit(self):
        future=np.array([[27.8,7.5,7.0],[28.,7.5,7.]])
        old=np.array([27.,7.5,7.]);new=np.array([27.5,7.5,7.])
        np.testing.assert_array_equal(benefit(future,old,new),[2,0,0])
        np.testing.assert_array_equal(benefit(future,new,old),[-2,0,0])

    def test_no_future_features_and_gap(self):
        x=np.column_stack([27+np.arange(16)*.05,np.full(16,7.5),np.full(16,7.)])
        t=pd.date_range("2026-04-01",periods=16,freq="min")
        tr=trace(x,t);r,a,f,y=contexts(tr)
        mutated=x.copy();mutated[11:]+=10
        rr,aa,ff,yy=contexts(trace(mutated,t))
        ix=(r==10)&(a==1);jx=(rr==10)&(aa==1)
        np.testing.assert_allclose(f[ix],ff[jx])
        self.assertTrue((y[r>=11]==-1).all())
        g=t.to_series();g.iloc[8:]+=pd.Timedelta(minutes=4)
        rr,aa,ff,yy=contexts(trace(x,pd.DatetimeIndex(g)))
        self.assertTrue(((rr<=7)|(rr>=13)).all())
        self.assertTrue((yy==-1).all())

    def test_guard_and_periodic(self):
        tr=trace([[27,7.5,7.],[27.2,7.5,7.],[27.6,7.5,7.],[27.7,7.5,7.]])
        periodic=replay(tr,{"guard":False,"period":15})
        guard=replay(tr,{"guard":True,"period":None})
        self.assertEqual(guard["packets"],2)
        self.assertEqual(guard["pre_any_violation_count"],1)
        self.assertEqual(guard["post_any_violation_count"],0)
        self.assertEqual(periodic["post_any_violation_count"],2)

    def test_predictor_can_avoid_pre_update_violation(self):
        tr=trace([[27,7.5,7.],[27.3,7.5,7.],[27.6,7.5,7.],[27.8,7.5,7.]])
        s=np.full((4,16),-np.inf);s[1,1]=.8
        a=replay(tr,{"guard":True,"period":None,"threshold":.5},s)
        self.assertEqual(a["predictive_packets"],1)
        self.assertEqual(a["pre_any_violation_count"],0)
        self.assertEqual(a["post_any_violation_count"],0)

    def test_gaps_and_heartbeat(self):
        tt=pd.date_range("2026-04-01",periods=20,freq="min")
        tr=trace(np.tile([27,7.5,7.],(20,1)),tt)
        self.assertEqual(replay(tr,{"guard":True,"period":None})["packets"],2)
        t=tt.to_series();t.iloc[4:]+=pd.Timedelta(minutes=10)
        tr=trace(np.tile([27,7.5,7.],(20,1)),pd.DatetimeIndex(t))
        r=replay(tr,{"guard":True,"period":None})
        self.assertEqual(r["reset_packets"],2);self.assertEqual(r["packets"],3)

    def test_selection_has_fallback_and_table_or(self):
        r=np.array([1,3]);a=np.array([1,2])
        s=np.array([[.1,.8,.3],[.5,.3,.4]])
        tab=score_table(4,r,a,{"dt":s})
        self.assertEqual(tab["dt"][1,1],.8)
        self.assertEqual(tab["dt"][0,0],-np.inf)
        tr=trace(np.tile([27,7.5,7.],(30,1)))
        all_scores={name:np.ones((30,16)) for name in ("lr","dt","nn","nn_int8","linear")}
        chosen,_,cap=select(tr,all_scores)
        self.assertLessEqual(chosen["dt"]["metrics"]["packet_rate"],cap)
        self.assertEqual(chosen["dt"]["policy"]["threshold"],1.01)

if __name__=="__main__":unittest.main()
