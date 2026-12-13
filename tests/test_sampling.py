import unittest
from prepare_samples import prepare
from test_scoring import fixture


class Sampling(unittest.TestCase):
    def test_pool(self):
        docs = [fixture(str(i))["doc"] for i in range(20)]
        docs += [dict(docs[0], id="copy"), dict(docs[1], id="conflict", answerKey="A"),
                 dict(docs[2], id="duplicate"), docs[3], dict(docs[4], id="empty", question=" ")]
        smoke, sample, excluded = prepare(docs, "v", [0], 17, 42)
        self.assertEqual(len(smoke), 1)
        self.assertEqual(sample, prepare(docs, "v", [0], 17, 42)[1])
        self.assertEqual({r["source_index"] for r in sample}, set(range(20)) - {0, 1, 3})
        self.assertEqual(excluded[20], "smoke_or_copy")
        self.assertEqual(excluded[21], "conflicting_labels")
        self.assertEqual(excluded[22], "duplicate_content")
        self.assertEqual(excluded[23], "duplicate_id")
        self.assertEqual(excluded[24], "question")

from itertools import combinations

import pytest

from evalflow.sampling import sampling_risk


@pytest.mark.parametrize("b,c,down,tie,mae", [
    (169, 302, .02440825141506, .01140454657181, .0239010368495944),
    (127, 167, .20721717637189, .06538643307250, .0190305012948395),
])
def test_arc_easy(b, c, down, tie, mae):
    result = sampling_risk(2366, b, c, 200)
    assert (result.p_reverse, result.p_decrease, result.p_tie,
            result.p_increase, result.mean_abs_error) == pytest.approx(
        (down, down, tie, 1 - down - tie, mae), abs=1e-12)


def test_openbookqa():
    result = sampling_risk(500, 25, 25, 200)
    assert result.p_reverse is None
    assert result.p_increase == result.p_decrease == pytest.approx(.44274623715528, abs=1e-12)
    assert result.p_tie == pytest.approx(.11450752568944, abs=1e-12)


@pytest.mark.parametrize("N", range(1, 9))
def test_every_subset(N):
    for B in range(N + 1):
        for C in range(N - B + 1):
            items = [-1] * B + [1] * C + [0] * (N - B - C)
            delta = sum(items) / N
            for n in range(1, N + 1):
                r = sampling_risk(N, B, C, n)
                values = [sum(group) / n for group in combinations(items, n)]
                up = sum(x > 0 for x in values) / len(values)
                down = sum(x < 0 for x in values) / len(values)
                tie = values.count(0) / len(values)
                mae = sum(abs(x - delta) for x in values) / len(values)
                assert (r.full_delta, r.p_increase, r.p_decrease, r.p_tie,
                        r.mean_abs_error) == pytest.approx((delta, up, down, tie, mae), abs=1e-12)
                assert r.p_reverse == (None if not delta else down if delta > 0 else up)
                assert r.p_increase + r.p_decrease + r.p_tie == pytest.approx(1, abs=1e-12)
                swapped = sampling_risk(N, C, B, n)
                assert (swapped.p_increase, swapped.p_reverse, swapped.mean_abs_error) == (
                    r.p_decrease, r.p_reverse, r.mean_abs_error)


@pytest.mark.parametrize("args", [
    (0, 0, 0, 0), (3, -1, 2, 1), (3, 1, -1, 1), (3, 2, 2, 1),
    (3, 0, 0, 0), (3, 0, 0, 4),
])
def test_invalid_counts(args):
    with pytest.raises(ValueError):
        sampling_risk(*args)


def test_counts_are_integers():
    for index in range(4):
        for bad in (True, 1.0, "1", None):
            args = [3, 1, 1, 1]
            args[index] = bad
            with pytest.raises(TypeError):
                sampling_risk(*args)
