import unittest
from unittest.mock import patch
from compare_qa import chinese, decision, read
from short_qa import verify_support


class BilingualTests(unittest.TestCase):
    def test_split_and_provenance(self):
        dev, test = list(chinese("dev")), list(chinese("eval"))
        self.assertEqual((len(dev), len(test)), (12, 60))
        self.assertEqual(sum(bool(t["answers"]) for t in test), 40)
        self.assertFalse(set(dev[0]["passages"]) & set(test[0]["passages"]))
        for name in ("traffic-top2", "traffic-anchored"):
            pairs = read("docs/" + name + ".json")
            self.assertEqual(set(pairs), {t["id"] for t in dev + test})
            for t in dev + test:
                self.assertEqual(len(set(pairs[t["id"]])), 2)
                self.assertTrue(set(pairs[t["id"]]) <= set(t["passages"]))

    def test_wrong_unit_and_wrong_citation(self):
        t = dict(id="T01", gold="a", passages={"a": "精度为3米", "b": "3米或3秒"}, answers=["3米"])
        row = dict(ids=["a", "b"], output=dict(source=2, answer="3米"))
        self.assertTrue(decision(t, row)["exact"])
        self.assertFalse(decision(t, row)["supported"])
        row["output"]["answer"] = "3秒"
        self.assertFalse(decision(t, row)["exact"])

    @patch("short_qa.generate")
    def test_verifier_fails_closed(self, model):
        self.assertFalse(verify_support("q", ["x"], dict(source=2, answer="x")))
        model.assert_not_called()
        model.return_value = {"supported": "true"}
        with self.assertRaises(ValueError):
            verify_support("q", ["x"], dict(source=1, answer="x"))
