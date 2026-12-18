import unittest
import numpy as np
import pandas as pd
from build_labels import label_run, label_group, expand_contexts, META, QUALITY, BUDGETS

class Labels(unittest.TestCase):
    def test_positive_and_causal(self):
        x = np.r_[np.zeros(5), .4, np.full(5, .8)]
        t, f = label_run(x, .5)
        self.assertEqual(t.tolist(), [5])
        self.assertAlmostEqual(f.error_age_01.iloc[0], .4)
        self.assertEqual(f.benefit_age_01.iloc[0], 5)
        self.assertEqual(f.refresh_violations.iloc[0], 0)
        self.assertEqual(f.positive_context_count.iloc[0], 5)
        self.assertAlmostEqual(f["mean"].iloc[0], .4/6)
        self.assertTrue(np.isnan(f.error_age_06.iloc[0]))

    def test_negative(self):
        x = np.r_[np.zeros(5), .4, np.full(5, -.4)]
        _, f = label_run(x, .5)
        self.assertEqual(f.benefit_age_01.iloc[0], -5)

    def test_prior_guard(self):
        x = np.r_[0.,0.,0.,0.,.7,.2,np.full(5,.2)]
        _, f = label_run(x, .5)
        # Current error .2 is safe relative to t-2, but intervening .7 isn't.
        self.assertTrue(np.isnan(f.error_age_02.iloc[0]))
        self.assertTrue(np.isfinite(f.error_age_01.iloc[0]))

    def test_gaps_and_missing_sensor(self):
        sensor = "temperature_c"
        time = pd.date_range("2026-01-01", periods=25, freq="min")
        d = pd.DataFrame({"timestamp": time, "temperature_c": 25.,
                          "temperature_c_status": "valid", "source": "demo",
                          "site_group": "site", "series_id": "pond", "partition":"train",
                          "temperature_c_valid_count": 1, "temperature_c_mad":0.,
                          "temperature_c_range": 0.})
        d.loc[12, "temperature_c_status"] = "invalid_or_incomplete"
        d["ph"] = np.nan
        n,r,f = label_group(d, sensor)
        self.assertEqual((n,r,len(f)), (24,2,4))
        self.assertEqual(f.timestamp.tolist(), [time[i] for i in [5,6,18,19]])

    def test_expand(self):
        t,f = label_run(np.r_[np.zeros(5), .4, np.full(5,.8)], .5)
        for m in META: f[m]="x"
        for q in QUALITY: f[q]=1.
        long = pd.concat(list(expand_contexts(f)),ignore_index=True)
        self.assertEqual(len(long), f.eligible_context_count.sum())
        self.assertEqual(long.label.sum(), f.positive_context_count.sum())
        self.assertNotIn("refresh_violations", long.columns)

if __name__ == "__main__":
    unittest.main()
