"""Scale-trend script: pure statistics on synthetic rows only."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import families
import scale


def row(qid, acc, norm=None, content=None, gold=0):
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


def test_family_comparison_large_wins_consistently():
    small_rows = [row(str(i), i % 2) for i in range(20)]
    large_rows = [row(str(i), 1) for i in range(20)]
    comp = scale.family_comparison(
        (plan(), small_rows, "job-small"), (plan(), large_rows, "job-large")
    )
    assert comp["acc"]["delta"] == pytest.approx(1 - sum(r["acc"] for r in small_rows) / 20)
    assert comp["acc"]["significant"] is True
    assert comp["acc_norm"]["significant"] is True
    assert comp["verdict_changes"] is False


def test_family_comparison_rejects_protocol_drift():
    rows = [row("1", 1)]
    with pytest.raises(ValueError):
        scale.family_comparison(
            (plan(manifest="A" * 64), rows, "j1"),
            (plan(manifest="B" * 64), rows, "j2"),
        )


def test_family_comparison_rejects_question_drift():
    with pytest.raises(ValueError):
        scale.family_comparison(
            (plan(), [row("1", 1)], "j1"),
            (plan(), [row("2", 1)], "j2"),
        )


def test_pinned_qwen3_jobs_match_families():
    assert scale.QWEN3_JOBS == families.QWEN3_JOBS


def test_qwen4_jobs_are_pinned_literals():
    assert set(scale.QWEN4_JOBS) == {"arc_easy", "hellaswag", "openbookqa"}
    for job_id in scale.QWEN4_JOBS.values():
        assert len(job_id) == 32 and all(c in "0123456789abcdef" for c in job_id)