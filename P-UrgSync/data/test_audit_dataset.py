import tempfile
import unittest
from pathlib import Path

import pandas as pd

from audit_dataset import audit_file, cross_pond_matches, parse_clock


class AuditTests(unittest.TestCase):
    def test_timestamp_without_clock_not_invented(self):
        s = pd.Series(["2021-06-25 15:14:07 CET", "5/12/2021",
                       "2021-06-25T14:14:07Z", "invalid",
                       "2021-06-25 14:14:27"])
        parsed, explicit = parse_clock(s)
        self.assertEqual(int(parsed.notna().sum()), 3)
        self.assertEqual(int(explicit.sum()), 2)
        self.assertEqual(parsed.iloc[0], parsed.iloc[2])
        self.assertFalse(explicit.iloc[4])

    def test_read_only_flags_and_cross_pond_overlap(self):
        data = ("created_at,Temperature (C),PH,Dissolved Oxygen(g/ml),Turbidity(NTU)\n"
                "2021-06-25 15:14:07 CET,25,7,40,5\n"
                "2021-06-25 15:14:27 CET,-127,15,2,-1\n"
                "5/12/2021,25,7,5,5\n"
                "2021-06-25 15:14:47 CET,25,7,inf,5\n")
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "IoTpond1.csv"
            b = Path(d) / "IoTPond2.csv"
            a.write_text(data)
            b.write_text(data)
            report, f1 = audit_file(a, partial=True)
            _, f2 = audit_file(b)
            self.assertEqual(report["scope"], "sample_only")
            self.assertEqual(report["precise_timestamp_rows"], 3)
            self.assertEqual(report["precise_broad_plausible_core_rows"], 1)
            self.assertEqual(report["raw_flags"]["oxygen_above_20_raw_unit_unverified"], 1)
            self.assertEqual(report["sensor_stats"]["oxygen"]["missing_or_nonfinite"], 1)
            self.assertEqual(report["median_interval_s"], 20)
            self.assertEqual(report["headers"]["oxygen"], "Dissolved Oxygen(g/ml)")
            self.assertEqual(cross_pond_matches([f1, f2])[0]["exact_shared_timestamp_sensor_tuples"], 2)
            self.assertEqual(a.read_text(), data)

if __name__ == "__main__":
    unittest.main()
