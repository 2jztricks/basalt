"""Offline checks with the two measured primary orders. No GPU is needed."""
import json
from pathlib import Path
import unittest

from choose_pair import rank


def measured():
    here = Path(__file__).parent
    return {(order, 1280): [json.loads((here / f"pr-{way}-{i}-pr03.json").read_text()) for i in [2, 3]]
            for order, way in [("0,1", "forward"), ("1,0", "reverse")]}


class Orders(unittest.TestCase):
    def test_both(self):
        scores = rank(measured(), 2)
        self.assertEqual(len(scores), 2)
        self.assertLess(scores[0]["median"], scores[1]["median"])

    def test_order_is_measured(self):
        trials = measured()
        old = rank(trials, 2)[0]["gpu"]
        for run in trials[old, 1280]:
            for result in run["results"]:
                result["tok_s"] /= 10
        self.assertNotEqual(old, rank(trials, 2)[0]["gpu"])

    def test_reject_incomplete_spill_and_lossy(self):
        for case in ["missing", "spill", "lossy"]:
            trials = measured()
            series = trials["0,1", 1280]
            if case == "missing":
                series.pop()
            elif case == "spill":
                series[0]["engine_info"]["spill_experts"] = "1"
            else:
                series[1]["lossy"] = ["dummy"]
            self.assertEqual([x["gpu"] for x in rank(trials, 2)], ["1,0"])

    def test_reject_mismatch(self):
        for field in ("context", "kv", "spec", "gpus"):
            trials = measured()
            trials["1,0", 1280][0]["engine_info"][field] = "changed"
            with self.assertRaises(ValueError):
                rank(trials, 2)

    def test_cannot_select(self):
        with self.assertRaises(ValueError):
            rank(measured(), 3)


if __name__ == "__main__":
    unittest.main()
