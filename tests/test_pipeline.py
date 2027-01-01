import unittest
import numpy as np
import pandas as pd
from run import metrics_reg, bootstrap_mae
class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        m=metrics_reg([1,2,3],[1,2,3])
        self.assertEqual(m["mae"],0)
        self.assertEqual(m["r2"],1)
    def test_bootstrap_is_reproducible(self):
        a=bootstrap_mae([1,2,3],[1,1,1],n=20)
        self.assertEqual(a,bootstrap_mae([1,2,3],[1,1,1],n=20))
        self.assertLessEqual(a[0],a[1])
    def test_bundled_data(self):
        from run import load_data
        d=load_data()
        self.assertEqual(d.shape,(442,11))
        self.assertTrue(d["target"].notna().all())
if __name__=="__main__":
    unittest.main()
