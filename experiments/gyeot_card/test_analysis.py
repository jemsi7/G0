import math
import unittest
from .analysis import holm,lm_metrics,lm_pair,paired,wilson


class StatisticsTests(unittest.TestCase):
    def test_binary_pairs_ties_and_holm(self):
        self.assertEqual(paired({"a":True},{"a":True})["p"],1)
        self.assertEqual(paired({"a":True,"b":True},{"a":False,"b":False})["p"],.5)
        self.assertEqual(holm([.025,.001,.9]),[.05,.003,.9])
        self.assertAlmostEqual(wilson(0,40)[1],.0876216,places=5)
        with self.assertRaises(ValueError):
            paired({"a": True},{"b": True})

    def test_document_weighting_and_paired_bootstrap(self):
        rows=[dict(bytes=n,tokens=n//2,nll=n*math.log(2),unknown=0,exact_roundtrip=True) for n in (2,38)]
        metrics=lm_metrics(rows)
        self.assertAlmostEqual(metrics["bpb"],1)
        self.assertAlmostEqual(metrics["ppl"],4)
        a=dict(enumerate(rows))
        self.assertEqual(lm_pair(a,a)["ci"],[0,0])
