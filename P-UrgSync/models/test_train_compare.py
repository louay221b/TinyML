import unittest
import numpy as np
from types import SimpleNamespace

from train_compare import (operating_threshold, metrics, rule_scores, quantize_mlp, q_predict,
                           cascade_scores, route, group_max_scores)


class ComparisonTests(unittest.TestCase):
    def test_threshold_counts_events_not_windows(self):
        scores=np.array([.1,.8,.9,.2,.4,.5])
        y=np.array([0,1,1,1,1,0])
        ids=np.array(["","a","a","b","c",""])
        # Three events with maxima .9, .2, .4. 2/3 target -> threshold .4.
        th=operating_threshold(scores,y,ids,2/3)
        self.assertEqual(th,.4)
        m=metrics(scores,scores>=th,y,ids,np.array([np.nan,20,40,60,80,np.nan]))
        self.assertEqual(m["events_detected"],2)
        self.assertEqual(m["event_count"],3)
        self.assertEqual(m["fp"],1)
        self.assertEqual(m["median_earliest_correct_lead_s"],60)

    def test_threshold_ties_inclusive(self):
        s=np.array([.5,.5,.5,.1]);y=np.array([1,1,1,0]);ids=np.array(["a","b","c",""])
        self.assertEqual(operating_threshold(s,y,ids,.9),.5)

    def test_rule(self):
        x=np.zeros((2,8)); x[:,0]=26.;x[:,4]=7.;x[1,3]=-.2
        r=rule_scores(x)
        self.assertLess(r[0],0)
        self.assertGreater(r[1],0)

    def test_reference_quantization_single_layer(self):
        model=SimpleNamespace(coefs_=[np.array([[.5],[-.25]])],intercepts_=[np.array([.1])])
        x=np.array([[-1.,1.],[0.,0.],[1.,-1.]])
        layers=quantize_mlp(model,x)
        q=q_predict(x,layers)
        exact=1/(1+np.exp(-(x@model.coefs_[0]+model.intercepts_[0]).ravel()))
        np.testing.assert_allclose(q,exact,atol=.01)
        self.assertTrue(np.all((q>0)&(q<1)))

    def test_cascade_only_routes_uncertain(self):
        dt=np.array([.1,.45,.49,.8]); nn=np.array([.7,.7,.2,.1])
        s,r=cascade_scores(dt,nn,.5,.5,(.1,.1))
        np.testing.assert_array_equal(r,[False,True,True,False])
        np.testing.assert_array_equal(s>=0,[False,True,False,True])
        self.assertFalse(route(dt,.5,None).any())


if __name__=="__main__": unittest.main()
