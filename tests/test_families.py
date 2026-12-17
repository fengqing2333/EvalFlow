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


def full_row(qid, acc=1, norm=None, content=None, gold=0):
    norm = acc if norm is None else norm
    return dict(
        id=qid, acc=acc, acc_norm=norm, correct=acc, norm_correct=norm,
        prediction=int(acc), norm_prediction=int(norm),
        content=content if content is not None else "c" + qid,
        gold=gold, choices=["a", "b"],
    )


def plan(task="arc_easy", template="T", manifest="M", dtype="float16", shots=0):
    return dict(task=task, template=template, manifest=manifest,
                protocol=dict(dtype=dtype, shots=shots))


def test_check_comparable_accepts_identical_protocols():
    entries = [
        ("a", plan(), [full_row("1"), full_row("2")]),
        ("b", plan(), [full_row("1"), full_row("2")]),
    ]
    families.check_comparable(entries)


@pytest.mark.parametrize("field,value", [
    ("task", "hellaswag"), ("template", "OTHER"), ("manifest", "X" * 64),
])
def test_check_comparable_rejects_protocol_drift(field, value):
    entries = [
        ("a", plan(), [full_row("1")]),
        ("b", plan(**{field: value}), [full_row("1")]),
    ]
    with pytest.raises(ValueError):
        families.check_comparable(entries)


def test_check_comparable_rejects_dtype_drift():
    entries = [
        ("a", plan(), [full_row("1")]),
        ("b", plan(dtype="float32"), [full_row("1")]),
    ]
    with pytest.raises(ValueError):
        families.check_comparable(entries)


def test_check_comparable_rejects_changed_questions():
    entries = [
        ("a", plan(), [full_row("1")]),
        ("b", plan(), [full_row("1", content="different")]),
    ]
    with pytest.raises(ValueError):
        families.check_comparable(entries)


def test_validate_v3_job_pins_condition():
    good = dict(status="complete", runs=[["qwen3-1.7b", "step0", "arc_easy"]])
    families.validate_v3_job(good, "arc_easy")
    for bad in (
        dict(good, status="running"),
        dict(good, runs=[["qwen3-1.7b", "step1", "arc_easy"]]),
        dict(good, runs=[["smol", "step-125000", "arc_easy"]]),
        dict(good, runs=[["qwen3-1.7b", "step0", "hellaswag"]]),
    ):
        with pytest.raises(ValueError):
            families.validate_v3_job(bad, "arc_easy")


def test_pinned_job_ids_are_stable():
    assert families.QWEN3_JOBS == {
        "arc_easy": "255b5f4b386543e4a55da0c2e1ada552",
        "hellaswag": "26a6d290a235436cb99818a1403de098",
        "openbookqa": "d2724b9805f64f4cb0c3178f1fe64986",
    }


def test_correct_marks_verdict_flips_between_calibers():
    comparisons = {
        "flip": {
            "acc": dict(p=0.04),
            "acc_norm": dict(p=0.30),
        },
        "stable": {
            "acc": dict(p=1e-9),
            "acc_norm": dict(p=1e-8),
        },
    }
    families.correct(comparisons)
    assert comparisons["flip"]["verdict_changes"] is True
    assert comparisons["flip"]["acc"]["significant"] is True
    assert comparisons["flip"]["acc_norm"]["significant"] is False
    assert comparisons["stable"]["verdict_changes"] is False


def test_mcnemar_respects_caliber():
    a = [full_row("1", acc=1, norm=0), full_row("2", acc=0, norm=1)]
    b = [full_row("1", acc=0, norm=1), full_row("2", acc=1, norm=0)]
    raw = families.mcnemar(a, b, "acc")
    norm = families.mcnemar(a, b, "acc_norm")
    assert raw["challenger_right"] == 1 and raw["opponent_right"] == 1
    assert norm["delta"] == 0.0