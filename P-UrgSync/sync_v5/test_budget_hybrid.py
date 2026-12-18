import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import budget_hybrid as b
import train_replay as v4

class V5Tests(unittest.TestCase):
    def test_zero_optional_budget(self):
        reset=np.array([True]+[False]*19)
        guard=np.zeros((20,16),bool);req=np.ones_like(guard)
        shadow=b.shadow_prefix(reset,guard)
        _,a,r=b.actions(reset,guard,req,shadow,percent=0)
        self.assertEqual((a==4).sum(),0)
        self.assertEqual((a==3).sum(),1)
        self.assertGreater(r["suppressed_requests"],0)

    def test_exact_admission_and_mandatory_override(self):
        reset=np.array([True]*10+[False,False])
        guard=np.zeros((12,16),bool);req=np.zeros_like(guard)
        req[10,1]=True;guard[11,1]=True
        shadow=b.shadow_prefix(reset,guard)
        _,a,r=b.actions(reset,guard,req,shadow)
        self.assertEqual(a[-2:].tolist(),[4,2])
        self.assertEqual(r["optional_limit"],1)
        self.assertEqual(r["optional_cap_breach_minutes"],0)
        self.assertEqual(r["max_prefix_overrun"],1)
        self.assertEqual((a>0).sum(),12)
        self.assertEqual(r["total_final_cap"],11)

    def test_budget_persists_across_resets(self):
        reset=np.array([True]*10+[False,True,False])
        guard=np.zeros((13,16),bool);req=np.ones_like(guard)
        shadow=b.shadow_prefix(reset,guard)
        _,a,r=b.actions(reset,guard,req,shadow)
        self.assertEqual((a==4).sum(),1)
        self.assertEqual(r["suppressed_requests"],1)
        self.assertEqual(shadow[-1],11)

    def test_channel_specific_thresholds(self):
        a=np.array([[[0.3,0.5]],[[0.7,0.1]]])
        x=b.trigger({"linear":a},b.SENSORS[:2],"linear",{b.SENSORS[0]:.4,b.SENSORS[1]:.8})
        np.testing.assert_array_equal(x,[[False,True]])

    def test_mixed_expert_trigger(self):
        tables={"linear":np.array([[[0.3,0.7]],[[0.9,0.9]]]),
                "nn_int8":np.array([[[0.9,0.9]],[[0.8,0.2]]])}
        expert={b.SENSORS[0]:"linear",b.SENSORS[1]:"nn_int8"}
        thresholds={b.SENSORS[0]:.6,b.SENSORS[1]:.85}
        np.testing.assert_array_equal(b.trigger(tables,b.SENSORS[:2],expert,thresholds),[[False,True]])

    def test_signed_target(self):
        d=pd.DataFrame({"current":[1.],"mean":[2.],"std":[3.],"change_per_min":[4.],"refresh_violations":[999]})
        for a in b.AGES:
            d[f"benefit_age_{a:02d}"]=-2 if a==1 else np.nan
            d[f"error_age_{a:02d}"]=.1 if a==1 else np.nan
        x,y=b.signed_contexts(d)
        np.testing.assert_array_equal(x,[[1,2,3,4,.1,1]])
        np.testing.assert_allclose(y,[-.4])

    def test_int8_linear_reference(self):
        layers=[{"weights_int8":[[2]],"bias_int32":[1],"input_scale":.1,"weight_scale":.2,"output_scale":.1},
                {"weights_int8":[[3]],"bias_int32":[-1],"input_scale":.1,"weight_scale":.1,"output_scale":None}]
        # x=.5 => q=5, hidden .22 => q=2, output .05
        np.testing.assert_allclose(b.q_linear(np.array([[.5]]),layers),[.05])

    def test_causal_prepare(self):
        def f(x,s,old,new):return {k:x[:,4] for k in b.FAMILIES}
        def tr(x):
            return v4.Trace("aquasmart","x","x",b.SENSORS[:1],np.arange(len(x)),x[:,None],np.r_[True,np.zeros(len(x)-1,bool)])
        a=np.linspace(0,.4,20);c=a.copy();c[13:]=100
        with patch("budget_hybrid.all_scores",f):
            p=b.prepare(tr(a),{},{})
            q=b.prepare(tr(c),{},{})
        np.testing.assert_array_equal(p[1][:13],q[1][:13])
        np.testing.assert_array_equal(p[3][:13],q[3][:13])
        for k in b.FAMILIES:np.testing.assert_array_equal(p[2][k][:,:13],q[2][k][:,:13])

if __name__=="__main__":unittest.main()
