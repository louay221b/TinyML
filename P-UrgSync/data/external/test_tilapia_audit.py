"""Regression fixtures for the exploratory tilapia source audit."""
import unittest

import numpy as np
import pandas as pd

from audit_tilapia_sources import (
    clean_timestamps, counts_by_target, fingerprint_overlap, minute_view,
)


def frame(times, do=None, ph=None):
    n = len(times)
    return pd.DataFrame({
        "time": pd.to_datetime(times), "temperature": np.full(n, 27.0),
        "ph": np.full(n, 7.5) if ph is None else ph,
        "do": np.full(n, 7.0) if do is None else do,
    })


class TilapiaAudit(unittest.TestCase):
    def test_clock_shift_fingerprint(self):
        a = frame(pd.date_range("2026-04-01 16:00", periods=6, freq="7s"))
        b = a.copy()
        b.time -= pd.Timedelta(hours=4)
        b.loc[0, "ph"] = 8.0
        counts = fingerprint_overlap(a, b)
        self.assertEqual(counts["-4"]["exact_three_sensor_matches"], 5)
        self.assertEqual(counts["0"]["exact_three_sensor_matches"], 0)

    def test_duplicates_and_conflicts(self):
        f = frame(["2026-04-01 00:00:00"]*3 + ["2026-04-01 00:00:07"],
                  [7., 7., 6., 0.])
        c = clean_timestamps(f)
        self.assertEqual(len(c), 2)
        self.assertFalse(c.do_valid.any())
        self.assertTrue(c.ph_valid.all())

    def test_minute_boundary_and_invalid(self):
        t = pd.date_range("2026-04-01", periods=15, freq="10s")
        f = frame(t)
        f.loc[0, "do"] = 0.
        b, _ = minute_view(clean_timestamps(f))
        self.assertEqual(b.index[0], pd.Timestamp("2026-04-01 00:01"))
        self.assertEqual(b.readings.tolist(), [6,6,3])
        self.assertEqual(b.do_valid.tolist(), [False,True,False])
        self.assertEqual(b.ph_valid.tolist(), [True,True,False])

    def test_two_minute_event_vs_single_observation(self):
        t = pd.date_range("2026-04-01", periods=120, freq="10s")
        do = np.full(len(t), 7.)
        do[60:72] = 4.
        d = clean_timestamps(frame(t, do))
        b, rows = minute_view(d)
        v = counts_by_target(d,b,rows)["do_below5_warning"]["minute_median"]
        self.assertEqual(v["predictable_distinct_onsets"], 1)
        self.assertGreater(v["positive_windows"], 0)
        do[66:72] = 7.
        d = clean_timestamps(frame(t, do))
        b, rows = minute_view(d)
        v = counts_by_target(d,b,rows)["do_below5_warning"]["minute_median"]
        self.assertEqual(v["positive_windows"], 0)

if __name__ == "__main__":
    unittest.main()
