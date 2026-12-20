import unittest
import numpy as np
import pandas as pd
from build_labels_multirate import label_run,expand_contexts,FEATURES,META,BUDGETS

def brute(t,x,i,b):
    h=np.flatnonzero((t>=t[i]-300)&(t<=t[i]))
    f=np.flatnonzero((t>t[i])&(t<=t[i]+300))
    if t[i]-t[0]<300 or t[-1]-t[i]<300 or len(h)<2 or not len(f):return None
    ret={"current":x[i],"mean":np.mean(x[h]),"std":np.std(x[h]),"change_per_min":(x[i]-x[h[0]])/((t[i]-t[h[0]])/60),
         "history_count":len(h),"history_span_s":t[i]-t[h[0]],"future_count":len(f)}
    eps=1e-10
    refresh=sum(abs(x[k]-x[i])>b+eps for k in f)
    ret["refresh_violations"]=refresh; contexts={}
    for j in range(i):
        age=t[i]-t[j]
        if age>=900 or any(abs(x[k]-x[j])>b+eps for k in range(j+1,i+1)):continue
        hold=sum(abs(x[k]-x[j])>b+eps for k in f)
        contexts[i-j]=(age,x[i]-x[j],hold-refresh)
    return ret,contexts

def check_anchor(t,x,i,row,budget,maxlag):
    direct=brute(t,x,i,budget)
    assert direct is not None
    base,contexts=direct
    for k,v in base.items():np.testing.assert_allclose(row[k],v,rtol=0,atol=1e-10)
    assert int(row["eligible_context_count"])==len(contexts)
    assert int(row["positive_context_count"])==sum(z[2]>0 for z in contexts.values())
    for lag in range(1,maxlag+1):
        a,e,b=(row[f"age_lag_{lag:02d}_s"],row[f"error_lag_{lag:02d}"],row[f"benefit_lag_{lag:02d}"])
        if lag in contexts:np.testing.assert_allclose([a,e,b],contexts[lag],rtol=0,atol=1e-10)
        else: assert np.isnan([a,e,b]).all()

class TestV8(unittest.TestCase):
    def test_random_irregular_against_brute(self):
        rng=np.random.default_rng(42)
        for _ in range(50):
            t=np.r_[0,np.cumsum(rng.integers(48,187,65))]
            x=7+np.cumsum(rng.normal(0,.12,len(t)))
            i,f=label_run(t,x,.2)
            expected=[j for j in range(len(t)) if brute(t,x,j,.2) is not None]
            self.assertEqual(i.tolist(),expected)
            lag=sum(c.startswith("age_lag_") for c in f.columns)
            for n,j in enumerate(i):check_anchor(t,x,j,f.iloc[n],.2,lag)
    def test_exact_heartbeat_excluded(self):
        t=np.arange(0,1801,60);x=np.ones(len(t))*7
        i,f=label_run(t,x,.2)
        row=f.iloc[np.flatnonzero(t[i]==900)[0]]
        self.assertEqual(row.eligible_context_count,14)
        self.assertNotIn("age_lag_15_s",f.columns)
        self.assertEqual(row.age_lag_14_s,840)
    def test_future_does_not_change_causal_features(self):
        t=np.arange(0,1201,60);x=np.ones(len(t))*7
        i,a=label_run(t,x,.2)
        j=np.where(t[i]==600)[0][0]
        x[t>600]=7.3
        _,b=label_run(t,x,.2)
        same=FEATURES[:4]+[c for c in a.columns if c.startswith(("age_lag_","error_lag_"))]
        np.testing.assert_allclose(a.iloc[j][same].astype(float),b.iloc[j][same].astype(float),equal_nan=True)
    def test_guard_checks_intervening_even_when_current_returns(self):
        t=np.arange(0,1201,60);x=np.ones(len(t))*7
        x[8]=7.31
        i,f=label_run(t,x,.2)
        row=f.iloc[np.where(i==10)[0][0]]
        self.assertTrue(np.isnan(row["benefit_lag_03"])) # last send 7, violation at 8
    def test_future_endpoint_and_beyond(self):
        t=np.arange(0,1201,60);x=np.ones(len(t))*7
        x[9]=7.19;x[10]=7.19;x[15]=7.39;x[16]=8.0
        i,f=label_run(t,x,.2)
        row=f.iloc[np.where(i==10)[0][0]]
        self.assertEqual(row.future_count,5)
        self.assertEqual(row.benefit_lag_02,1) # old=7; 7.39 triggers, current=7.19 is within budget; row 16 excluded
    def test_irregular_age_is_real_seconds(self):
        t=np.arange(0,1700,125);x=np.zeros(len(t))+7
        i,f=label_run(t,x,.2)
        self.assertTrue((f.age_lag_01_s==125).all())
        self.assertTrue((f.history_span_s==250).all())
        self.assertTrue((f.future_count==2).all())
    def test_expand_features_only_whitelist(self):
        t=np.arange(0,1200,60);x=np.ones(len(t))*7
        _,f=label_run(t,x,.2)
        for c in META:f[c]="test"
        x=pd.concat(expand_contexts(f))
        self.assertEqual(x[FEATURES].shape[1],6)
        self.assertTrue(x.age_min.between(1,14).all())
        self.assertEqual(int(x.label.sum()),0)
    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):label_run([0,60,60],[7,7,7],.2)

if __name__=="__main__":unittest.main()
