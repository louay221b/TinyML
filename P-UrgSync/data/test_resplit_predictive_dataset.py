import unittest
import numpy as np
import pandas as pd
from resplit_predictive_dataset import temporal_assignment


class ResplitTests(unittest.TestCase):
    def test_cutoffs_from_timestamp_counts_only(self):
        t = pd.Series(pd.date_range("2021-06-01", periods=100, freq="min", tz="UTC"))
        split, keep, cuts = temporal_assignment(t, t+pd.Timedelta(minutes=5), 300)
        self.assertEqual(cuts, [t.iloc[60],t.iloc[80]])
        self.assertEqual(list(np.unique(split, return_counts=True)[1]), [20,60,20])
        for s,a,b in [("train",None,cuts[0]),("validation",cuts[0],cuts[1]),("test",cuts[1],None)]:
            mask = (split==s)&keep
            if a: self.assertGreaterEqual((t[mask]-pd.Timedelta(minutes=5)).min(),a)
            if b: self.assertLess((t[mask]+pd.Timedelta(minutes=5)).max(),b)

    def test_ties_not_split(self):
        t = pd.Series(pd.date_range("2021-06-01", periods=100, freq="min", tz="UTC").repeat(2))
        split, _, _ = temporal_assignment(t, t+pd.Timedelta(minutes=5), 300)
        self.assertTrue((split[::2]==split[1::2]).all())

    def test_purge_coverage_beyond_horizon(self):
        t = pd.Series(pd.date_range("2021-06-01", periods=100, freq="min", tz="UTC"))
        coverage = t+pd.Timedelta(minutes=5)
        coverage.iloc[54] += pd.Timedelta(minutes=1)
        _, keep, _ = temporal_assignment(t, coverage, 300)
        self.assertFalse(keep[54])
        self.assertTrue(keep[53])


if __name__ == "__main__":
    unittest.main()
