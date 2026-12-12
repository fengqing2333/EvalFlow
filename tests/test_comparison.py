import unittest

from compare_checkpoints import transitions
from inspect_samples import validate
from prepare_samples import identity
from test_scoring import fixture


class Comparison(unittest.TestCase):
    def setUp(self):
        self.rows = [fixture(), dict(fixture("two", (-3, -1), index=1), acc=1)]
        self.manifest = [identity(r["doc"], i, "rev") for i, r in enumerate(self.rows)]
        self.metrics = {"acc,none": .5, "acc_norm,none": 1.0}

    def check_rows(self, rows):
        return validate(rows, self.manifest, self.metrics)

    def test_order_and_turnover(self):
        a = self.check_rows(self.rows)
        self.assertEqual(a, self.check_rows(self.rows[::-1]))
        b = self.check_rows([dict(fixture(scores=(-3, -1)), acc=1), fixture("two", index=1)])
        self.assertEqual(transitions(a, b), {"A": [], "B": ["two"], "C": ["one"], "D": []})

    def test_incomplete(self):
        for rows in [self.rows[:1], self.rows * 2, [], self.rows[:1] * 2]:
            with self.assertRaises(ValueError):
                self.check_rows(rows)
        with self.assertRaises(ValueError):
            transitions({}, {})

    def test_label(self):
        self.rows[0]["doc"]["answerKey"] = "A"
        with self.assertRaises(ValueError):
            self.check_rows(self.rows)

    def test_content(self):
        self.rows[0]["doc"]["choices"]["text"].reverse()
        with self.assertRaises(ValueError):
            self.check_rows(self.rows)

    def test_summary(self):
        self.metrics["acc,none"] = 0
        with self.assertRaises(ValueError):
            self.check_rows(self.rows)
