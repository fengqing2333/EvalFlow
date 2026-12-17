"""Cross-family analysis script: statistics on synthetic rows only."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import families


def row(qid, acc, flips=False):
    return dict(id=qid, acc=acc, acc_norm=acc,
                prediction=int(acc) + int(flips), norm_prediction=int(acc))


def test_mcnemar_counts_and_p():
    a = [row("1", 1), row("2", 1), row("3", 0), row("4", 0)]
    b = [row("1", 1), row("2", 0), row("3", 0), row("4", 1)]
    c = families.mcnemar(a, b)
    assert c["challenger_right"] == 1 and c["opponent_right"] == 1
    assert c["delta"] == 0
    assert c["p"] == 1.0


def test_mcnemar_one_sided_signal():
    a = [row(str(i), 1) for i in range(10)]
    b = [row(str(i), i < 8) for i in range(10)]
    c = families.mcnemar(a, b)
    assert c["challenger_right"] == 2 and c["opponent_right"] == 0
    assert c["p"] == pytest.approx(2 * 0.5**2, rel=1e-9)  # exact binomial, two-sided
    assert c["delta"] == pytest.approx(0.2)


def test_mcnemar_rejects_different_questions():
    with pytest.raises(ValueError):
        families.mcnemar([row("1", 1)], [row("2", 1)])


def test_summarize_metrics():
    rows = [row("1", 1), row("2", 0, flips=True), row("3", 1), row("4", 0)]
    s = families.summarize(rows)
    assert s["n"] == 4 and s["correct"] == 2
    assert s["acc"] == 0.5 and s["acc_norm"] == 0.5
    assert s["flips"] == 1