import unittest
import numpy as np
import pandas as pd
import evaluate as e
import replay as r

def trace(x):
    return r.as_trace(pd.DataFrame(x,index=pd.date_range("2026-04-02",periods=len(x),freq="min"),
                                   columns=r.SENSORS))

class StudyTests(unittest.TestCase):
    def setUp(self):
        r.BUDGET=e.BASE.copy()

    def test_quality_no_future_records(self):
        t=pd.date_range("2026-03-30",periods=12,freq="10s")
        d=pd.DataFrame({"time":t,"temperature":27.,"ph":7.5,"do":np.r_[np.arange(6)+1.,np.arange(6)+5.]})
        b=e.summarize_minutes(d)
        self.assertEqual(len(b),2)
        self.assertEqual(b.index[0],pd.Timestamp("2026-03-30 00:01"))
        self.assertEqual(b.readings.iloc[0],6)
        self.assertEqual(b.do_mad.iloc[0],1.5)
        self.assertEqual(b.do_range.iloc[0],5.)
        d.loc[6:,"do"]=7.
        self.assertEqual(e.summarize_minutes(d).do_mad.iloc[0],1.5)

    def test_augmentation_alignment(self):
        q=np.arange(4*3*3).reshape(4,3,3)
        f=np.zeros((2,3,6));rows=np.array([3,0])
        out=e.augment(f,rows,q)
        np.testing.assert_array_equal(out[:,:,6:],q[rows])
        self.assertEqual(out.shape,(2,3,9))

    def test_degenerate_target(self):
        f=np.arange(12*3*6,dtype=float).reshape(12,3,6)
        y=np.zeros((12,3),dtype=int);y[:,1]=1
        m,_=e.fit_q(f,y)
        z=e.qscore(f,m)
        np.testing.assert_array_equal(z,y)

    def test_common_traffic_cap(self):
        d={"guard":[{"policy":e.GUARD,"packet_rate":.3,"packets":30,"pre_count":20}],
           "test":[{"policy":{**e.GUARD,"threshold":.1},"packet_rate":.4,"packets":40,"pre_count":10},
                   {"policy":{**e.GUARD,"threshold":.5},"packet_rate":.32,"packets":32,"pre_count":17},
                   {"policy":{**e.GUARD,"threshold":1.01},"packet_rate":.3,"packets":30,"pre_count":20}]}
        self.assertEqual(e.select_at(d,.1)["selected"]["test"]["packets"],32)
        self.assertEqual(e.select_at(d,0)["selected"]["test"]["packets"],30)

    def test_noise_reproducible_and_reference_not_modified(self):
        tr=trace(np.tile([27.,7.5,7.],(30,1)))
        original=tr.x.copy()
        a=e.bias_observed(tr,"gaussian_0.25",11); b=e.bias_observed(tr,"gaussian_0.25",11)
        np.testing.assert_array_equal(a.x,b.x)
        np.testing.assert_array_equal(tr.x,original)
        z=e.noisy_eval(tr,a,{"policy":e.GUARD},{})
        self.assertEqual(z["observed_post_rate"],0)
        clean=e.noisy_eval(tr,tr,{"policy":e.GUARD},{})
        self.assertEqual(clean["reference_pre_rate"],0)
        self.assertEqual(clean["reference_post_rate"],0)

    def test_noisy_truth_error_is_not_observed_guard_error(self):
        tr=trace(np.tile([27.,7.5,7.],(30,1)))
        ob=r.Trace(tr.time,tr.x+2*r.BUDGET,tr.start)
        z=e.noisy_eval(tr,ob,{"policy":e.GUARD},{})
        self.assertEqual(z["observed_post_rate"],0)
        self.assertEqual(z["reference_post_rate"],1)

if __name__=="__main__":unittest.main()
