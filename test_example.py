import unittest
from example import history, prices


class PricingTests(unittest.TestCase):
    def test_exhaustive_settlement(self):
        p = prices(28, 1)
        self.assertAlmostEqual(sum(p), 1)
        self.assertAlmostEqual(p[0], p[2])
        self.assertAlmostEqual(p[1], .3829249, places=6)

    def test_station_fallback(self):
        model = history()
        common = {"month": 7, "lead_time_bucket": "12_24h"}
        seen = model.inspect({**common, "station_code": "LEMD"})
        unseen = model.inspect({**common, "station_code": "UNSEEN"})
        self.assertEqual(seen["selected_level"], "station_month_lead")
        self.assertEqual(unseen["selected_level"], "global")
        self.assertGreater(unseen["std"], seen["std"])
