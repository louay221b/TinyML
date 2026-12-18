import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from train_replay import (Trace, prepare, replay_one, policy, aggregate, sample_train,
                          context_arrays, FAMILIES, SENSORS, selection)

def trace(values, reset=None):
    x=np.array(values,float)
    if x.ndim==1:x=x[:,None]
    n=len(x)
    return Trace("aquasmart","testpond","testpond",SENSORS[:x.shape[1]],
                 pd.date_range("2025-01-01",periods=n,freq="min").to_numpy(),
                 np.array(x),np.asarray(reset if reset is not None else [True]+[False]*(n-1)))

def fake_scores(x,model,budget):
    return {k:np.maximum(x[:,4],0.) for k in FAMILIES}

class ReplayTests(unittest.TestCase):
    def test_guard_and_reset(self):
        tr=trace([0,.4,.6,.6,1.9,2.3],[True,False,False,False,True,False])
        with patch("train_replay.scores",fake_scores):
            guard,tables=prepare(tr,{s:None for s in SENSORS})
        r=replay_one(tr,guard,tables,policy("reactive"))
        self.assertEqual(r["packets"],3)
        self.assertEqual(r["reset_packets"],2)
        self.assertEqual(r["pre_violations"],1)
        self.assertEqual(r["post_violations"],0)

    def test_heartbeat(self):
        tr=trace(np.zeros(31))
        with patch("train_replay.scores",fake_scores):g,t=prepare(tr,{s:None for s in SENSORS})
        r=replay_one(tr,g,t,policy("reactive"))
        self.assertEqual(r["packets"],3)
        self.assertEqual(r["heartbeat_packets"],2)

    def test_future_invariance_and_warmup(self):
        x=np.linspace(0,.3,20)
        y=x.copy();y[13:]=5
        with patch("train_replay.scores",fake_scores):
            g1,t1=prepare(trace(x),{s:None for s in SENSORS})
            g2,t2=prepare(trace(y),{s:None for s in SENSORS})
        np.testing.assert_array_equal(g1[:13],g2[:13])
        for k in FAMILIES:np.testing.assert_array_equal(t1[k][:13],t2[k][:13])
        self.assertTrue(np.isneginf(t1["lr"][:5]).all())
        self.assertTrue(np.isfinite(t1["lr"][5,1]))

    def test_joint_guard_or(self):
        tr=trace([[25,7],[25.1,7.3],[25.1,7.3]])
        with patch("train_replay.scores",fake_scores):g,t=prepare(tr,{s:None for s in SENSORS})
        r=replay_one(tr,g,t,policy("reactive"))
        self.assertEqual(r["packets"],2)
        self.assertEqual(r["pre_violations"],1)
        self.assertEqual(r["sensors"]["temperature_c"]["pre_violations"],0)
        self.assertEqual(r["sensors"]["ph"]["pre_violations"],1)

    def test_balanced_sampling(self):
        x=np.arange(10000*6).reshape(-1,6);y=np.zeros(10000,bool);y[0:7]=True
        a,b,w=sample_train(x,y)
        self.assertEqual(b.sum(),7)
        self.assertAlmostEqual(w[b].sum(),w[~b].sum())
        np.testing.assert_array_equal(a,sample_train(x,y)[0])

    def test_whitelisted_contexts(self):
        d=pd.DataFrame({"current":[1.],"mean":[2.],"std":[3.],"change_per_min":[4.],"refresh_violations":[999]})
        for age in range(1,15):
            d[f"benefit_age_{age:02d}"]=1. if age==1 else np.nan
            d[f"error_age_{age:02d}"]=.1 if age==1 else np.nan
        x,y=context_arrays(d)
        np.testing.assert_array_equal(x,[[1,2,3,4,.1,1]])
        self.assertTrue(y[0])

if __name__=="__main__":unittest.main()
