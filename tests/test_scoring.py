import unittest

from inspect_samples import score


def fixture(key="one", scores=(-1, -2), label="B", index=0):
    doc = dict(id=key, question=key, choices=dict(text=["a", "bbbb"], label=["A", "B"]),
               answerKey=label)
    return dict(doc=doc, doc_id=index, filtered_resps=[[str(x), "False"] for x in scores],
                target=str(["A", "B"].index(label)), acc=0, acc_norm=1)


class Scoring(unittest.TestCase):
    def test_character_normalization(self):
        r = score(fixture())
        self.assertTrue(r["matched"])
        self.assertEqual((r["gold"], r["prediction"], r["norm_prediction"]), (1, 0, 1))

    def test_first_on_tie(self):
        self.assertEqual(score(fixture(scores=(-1, -1)))["prediction"], 0)

    def test_invalid_values(self):
        for scores in [(1,), (1, float("nan")), (-float("inf"), 2)]:
            with self.assertRaises(ValueError):
                score(fixture(scores=scores))

    def test_mismatched_target(self):
        with self.assertRaises(ValueError):
            score(dict(fixture(), target="0"))
