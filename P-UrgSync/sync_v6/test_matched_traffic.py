import tempfile,unittest
import matched_traffic as v6

class TestMatchedTraffic(unittest.TestCase):
    def test_integer_bounds(self):
        self.assertEqual(v6.bounds(10807,.5,.25),(10835,10861))
        self.assertEqual(v6.bounds(10807,1,.25),(10889,10915))
    def test_native_randomized_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(v6.verify_native(v6.load_native(tmp)),144)
    def test_cap_selection(self):
        proto={"target_overhead_percent":[1],"match_band_percentage_points":.25}
        rows=[{"id":i,"packets":p,"pre_violations":v,"gate":g,"within_final_cap_each_series":ok}
              for i,(p,v,g,ok) in enumerate([(1000,50,1,True),(1009,40,5,True),
              (1008,39,10,False),(1011,1,1,True),(1009,40,2,True),(1002,30,2,True)])]
        selected=v6.select(rows,1000,proto)["1"]
        self.assertEqual(selected["under_cap"]["id"],5)
        self.assertEqual(selected["matched_band"]["id"],4)
    def test_unavailable_band(self):
        proto={"target_overhead_percent":[1],"match_band_percentage_points":.25}
        row={"id":0,"packets":1000,"pre_violations":2,"gate":1,"within_final_cap_each_series":True}
        self.assertIsNone(v6.select([row],1000,proto)["1"]["matched_band"])

if __name__=="__main__":unittest.main()
