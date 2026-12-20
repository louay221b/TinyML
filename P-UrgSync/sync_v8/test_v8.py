import unittest,tempfile
import numpy as np
import run_v8 as v

def simple_model():
    return {"scaler_mean":[0.]*6,"scaler_scale":[1.]*6,"layers":[
        {"weights_int8":np.zeros((6,8),int).tolist(),"bias_int32":[0]*8,"input_scale":6/127,"weight_scale":.1,"output_scale":.1},
        {"weights_int8":np.zeros((8,1),int).tolist(),"bias_int32":[0],"input_scale":.1,"weight_scale":.1,"output_scale":None}]}
def tr(t,x=None,resets=None):
    n=len(t)
    if x is None:x=np.tile([25.,7.,6.],(n,1))
    if resets is None:resets=np.r_[True,np.zeros(n-1,bool)]
    return v.Trace("synthetic_test","test","validation",np.asarray(t,np.int64),np.ascontiguousarray(x,np.float64),np.asarray(resets,np.uint8),np.array([str(a) for a in t]))

class TestV8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.fn=v.load_c(cls.tmp.name);cls.model=simple_model()
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def parity(self,p,s):
        d,act,age,pre,c=v.direct(p,s,self.model)
        r,aa=v.native(self.fn,p,s,True)
        self.assertEqual(r,d);np.testing.assert_array_equal(aa,act)
        return d,act,age
    def test_time_heartbeat_native_125s(self):
        p=v.prepare(tr(np.arange(0,2000,125)),self.model)
        r,a,age=self.parity(p,v.spec(0))
        np.testing.assert_array_equal(np.flatnonzero(a),[0,8])
        self.assertEqual(age[8],1000)
    def test_real_age_and_tail_history(self):
        p=v.prepare(tr(np.arange(0,1200,125)),self.model)
        self.assertTrue(p.history[-1]);self.assertEqual(v.actual_feature(p,4,3)[0,-1],125/60)
        self.assertEqual(p.tr.ts[4]-p.tr.ts[p.left[4]],250)
    def test_reset_clears_history_and_preserves_shadow(self):
        p=v.prepare(tr([0,125,250,375,1000,1125,1250,1375],resets=[1,0,0,0,1,0,0,0]),self.model)
        self.assertFalse(p.history[4]);self.assertTrue(p.history[7]);self.assertEqual(p.shadow[-1],2)
    def test_guard_before_heartbeat(self):
        x=np.tile([25.,7.,6.],(9,1));x[-1,2]=7.
        p=v.prepare(tr(np.arange(0,1125,125),x),self.model)
        r,a,age=self.parity(p,v.spec(0));self.assertEqual(a[-1],2);self.assertEqual(r["pre_violations"],1)
    def test_periodic_unguarded_can_violate(self):
        x=np.tile([25.,7.,6.],(6,1));x[1:,2]=7
        p=v.prepare(tr(np.arange(0,750,125),x),self.model)
        r,a,age=self.parity(p,v.spec(1,period=600));self.assertEqual(a[1],0);self.assertGreater(r["pre_violations"],0)
    def test_no_credit_no_optional(self):
        p=v.prepare(tr(np.arange(0,8000,125)),self.model)
        r,a,age=self.parity(p,v.spec(5,gate=0,quota=100,prox=1.01,threshold=.4))
        self.assertEqual(r["nn_calls"],0);self.assertEqual(r["optional_packets"],0)
    def test_credit_prefix_and_actual_calls(self):
        p=v.prepare(tr(np.arange(0,40000,125)),self.model)
        r,a,age=self.parity(p,v.spec(5,gate=100,quota=25,prox=1.01,threshold=.4))
        self.assertGreater(r["nn_calls"],0);self.assertLessEqual(r["nn_calls"],r["opportunities"]//4)
        self.assertEqual(r["optional_cap_breaches"],0);self.assertEqual(r["inference_cap_breaches"],0)
    def test_causal_feature_future_invariance(self):
        t=np.arange(0,2000,125);x=np.tile([25.,7.,6.],(len(t),1));p=v.prepare(tr(t,x.copy()),self.model)
        x[9:,2]=8;p2=v.prepare(tr(t,x),self.model)
        np.testing.assert_array_equal(v.actual_feature(p,8,7),v.actual_feature(p2,8,7))
    def test_randomized_C_python_native_parity(self):
        rng=np.random.default_rng(42)
        for _ in range(30):
            n=100;t=np.r_[0,np.cumsum(rng.integers(55,187,n-1))]
            x=np.array([25.,7.,6.])+np.cumsum(rng.normal(0,[.15,.05,.2],(n,3)),axis=0)
            reset=rng.random(n)<.035;reset[0]=True
            p=v.prepare(tr(t,x,reset),self.model)
            for s in [v.spec(0),v.spec(1,period=300),v.spec(2,gate=10,period=120),v.spec(3,gate=10,prox=.5),v.spec(4,gate=10,prox=.9,threshold=.4),v.spec(5,gate=10,quota=25,prox=.95,risk=.2,threshold=.4)]:
                r,_,_=self.parity(p,s)
                if s["mode"]!=1:self.assertEqual(r["optional_cap_breaches"]+r["inference_cap_breaches"],0)

if __name__=="__main__":unittest.main()
