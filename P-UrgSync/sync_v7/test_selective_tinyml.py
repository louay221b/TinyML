import tempfile,unittest
import numpy as np
import selective_tinyml as v7
from types import SimpleNamespace

class TestSelective(unittest.TestCase):
    def test_randomized_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(v7.verify_native(v7.load_native(tmp)),480)
    def test_prefix_inference_cap_and_no_do(self):
        n=40;reset=np.zeros(n,bool);reset[0]=True
        guard=np.zeros((n,16),bool);eligible=np.ones_like(guard);prox=np.zeros_like(guard,dtype=float);risk=np.ones_like(prox);score=np.zeros_like(prox)
        shadow=np.arange(1,n+1,dtype=np.int32)
        p=v7.Prepared(SimpleNamespace(reset=reset,x=np.zeros((n,1))),guard,eligible,prox,risk,score,shadow,0)
        spec={"proximity":.9,"risk":.5,"threshold":.8}
        out=v7.replay(p,spec,10,25)
        self.assertGreater(out["nn_calls"],0)
        self.assertEqual(out["nn_calls"],out["opportunities"]//4)
        self.assertEqual(out["inference_cap_breach_minutes"],0)
        p.do_index=None
        out=v7.replay(p,spec,10,25);self.assertEqual(out["nn_calls"],0);self.assertEqual(out["opportunities"],0)
    def test_zero_credit_and_proximity_precedence(self):
        n=100;reset=np.zeros(n,bool);reset[0]=True
        guard=np.zeros((n,16),bool);eligible=np.ones_like(guard);prox=np.ones((n,16));risk=prox.copy();score=prox.copy()
        p=v7.Prepared(SimpleNamespace(reset=reset,x=np.zeros((n,1))),guard,eligible,prox,risk,score,np.arange(1,n+1,dtype=np.int32),0)
        spec={"proximity":.9,"risk":.5,"threshold":.8}
        r=v7.replay(p,spec,10,100);self.assertGreater(r["proximity_packets"],0);self.assertEqual(r["nn_calls"],0)
        r=v7.replay(p,spec,0,100);self.assertEqual(r["predictive_packets"],0);self.assertEqual(r["nn_calls"],0)
    def test_unmatched_band(self):
        p={"target_validation_overhead_percent":[1],"traffic_tolerance_percentage_points":.25}
        r={"id":0,"packets":1000,"pre_violations":4,"nn_calls":0,"gate":1,"within_final_cap_each_series":True}
        self.assertIsNone(v7.select([r],1000,p)["1"]["matched_band"])

if __name__=="__main__":unittest.main()
