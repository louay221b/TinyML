import unittest
import numpy as np
import pandas as pd

from prepare_predictive_dataset import (build_segment, event_onsets, remove_cross_duplicates,
                                        split_and_segment, FEATURES)

CFG = {"lookback_s": 60, "horizon_s": 60, "max_gap_s": 20,
       "persistence_samples": 2, "bounds": {"temperature": [25.5, 30.5], "ph": [6.5, 8.2]}}


def segment(ph):
    n = len(ph)
    return pd.DataFrame({"timestamp": pd.date_range("2021-01-01", periods=n, freq="10s", tz="UTC"),
                         "temperature": np.full(n, 27.), "ph": ph, "pond": "iotpond1",
                         "segment": 1, "split": "train", "valid": True})


class PredictiveTests(unittest.TestCase):
    def test_causal_features_and_future_positive(self):
        ph = np.full(25, 7.0)
        ph[10:12] = 8.5
        g = segment(ph)
        data, _ = build_segment(g, CFG)
        anchor = g.timestamp.iloc[6]
        row = data.loc[data.timestamp_utc == anchor].iloc[0]
        self.assertEqual(row.label, 1)
        self.assertEqual(row.lead_time_s, 40)
        self.assertEqual(row.ph_last, 7.)
        self.assertEqual(row.ph_mean, 7.)
        self.assertEqual(row.ph_std, 0.)
        g.loc[10:11, "ph"] = 7.
        other, _ = build_segment(g, CFG)
        row2 = other.loc[other.timestamp_utc == anchor].iloc[0]
        self.assertEqual(row2.label, 0)
        np.testing.assert_allclose(row[FEATURES].astype(float), row2[FEATURES].astype(float))

    def test_no_unconfirmed_or_outside_anchor(self):
        ph = np.full(25, 7.0)
        ph[10] = 8.5
        data, _ = build_segment(segment(ph), CFG)
        self.assertFalse(data.label.any())
        self.assertNotIn(segment(ph).timestamp.iloc[10], data.timestamp_utc.tolist())
        ph[11] = 8.5
        data, _ = build_segment(segment(ph), CFG)
        # anchor 4 would see onset at horizon but not confirmation; no history
        # coverage for anchor 4, so test a later onset at index 14.
        ph[:] = 7.
        ph[14:16] = 8.5
        g = segment(ph)
        data, _ = build_segment(g, CFG)
        self.assertEqual(data.loc[data.timestamp_utc == g.timestamp.iloc[8], "label"].item(), 0)
        self.assertEqual(data.loc[data.timestamp_utc == g.timestamp.iloc[9], "label"].item(), 1)

    def test_persistence_same_direction(self):
        events, _ = event_onsets(np.array([7, 9, 5, 9, 9, 7]), [6.5, 8.2], 2)
        self.assertEqual(events, [(3, 4)])

    def test_split_and_gaps(self):
        g = segment(np.full(60, 7.))
        g.loc[15, "valid"] = False
        g.loc[25:, "timestamp"] += pd.Timedelta(seconds=30)
        clean, _ = split_and_segment(g, 20)
        self.assertNotEqual(clean.loc[14, "segment"], clean.loc[16, "segment"])
        self.assertNotEqual(clean.loc[24, "segment"], clean.loc[25, "segment"])
        sets = {}
        for _, part in clean.groupby("segment"):
            self.assertEqual(part["split"].nunique(), 1)
            data, _ = build_segment(part, CFG)
            if len(data):
                self.assertLessEqual(data.coverage_end_utc.max(), part.timestamp.max())
                self.assertGreaterEqual(data.history_start_utc.min(), part.timestamp.min())
            sets.setdefault(part["split"].iloc[0], set()).update(part.timestamp)
        for a, b in [("train","validation"), ("train","test"), ("validation","test")]:
            self.assertFalse(sets[a] & sets[b])

    def test_duplicate_fingerprint(self):
        g = segment(np.full(10, 7.))
        g["oxygen"], g["turbidity"] = 6., 40.
        peer = g.assign(pond="iotpond2")
        frame = pd.concat([peer, g], ignore_index=True)
        counts = remove_cross_duplicates(frame)
        self.assertEqual(counts, {"iotpond2": 10})
        self.assertEqual(frame.valid.sum(), 10)


if __name__ == "__main__":
    unittest.main()
