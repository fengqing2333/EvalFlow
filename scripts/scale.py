"""Within-family scale-trend analysis (E3).

Two scale curves, each holding the tokenizer family constant so the
comparison isolates scale rather than tokenizer identity:

- Pythia: 410M step143000 -> 2.8B step143000 (archived v2 matrix)
- Qwen3:  1.7B step0 -> 4B step0 (pinned v3 experiments below)

Per task, the larger model is the challenger in an exact paired McNemar
test on both scoring calibers (raw acc and length-normalized acc_norm),
Holm-corrected within task. The point of E3 is the contrast with E2:
across families the caliber changed significance verdicts; within one
tokenizer family it should be far less sensitive. Read-only, no model
calls, no network. Outputs artifacts/scale/{scale.json,scale.md}.
"""
import argparse
import json
from pathlib import Path

from evalflow.core import check, load
from evalflow.jobs import collect

from families import (
    ALPHA,
    CALIBERS,
    V2_ROOT,
    QWEN3_JOBS,
    check_comparable,
    correct,
    mcnemar,
    question_key,
    summarize,
)

V3_ROOT = Path("runs/v3")
OUT = Path("artifacts/scale")

# Pinned 4B experiment inputs (2026-12-18 runs).
QWEN4_JOBS = {
    "arc_easy": "e8b381945e8a45bdabdf0821595310c7",
    "hellaswag": "036cd774d5e743d5946a4d98a470a12a",
    "openbookqa": "bf433e32766b42f886a10713fa67ebc6",
}

FAMILIES = {
    "pythia": {
        "small": ("410m", "step143000"),
        "large": ("2.8b", "step143000"),
        "tokenizer": "shared (Pythia)",
    },
    "qwen3": {
        "small_jobs": QWEN3_JOBS,
        "large_jobs": QWEN4_JOBS,
        "tokenizer": "shared (Qwen3)",
    },
}


def load_v3_condition(job_id, task, root=V3_ROOT):
    path = root / job_id / "job.json"
    check(path.is_file(), f"pinned v3 job {job_id} missing for {task}")
    job = load(path)
    check(job["status"] == "complete", "v3 job incomplete")
    plan, rows = collect(root / job_id / "0")
    check(not plan["pilot"], "Pilot run cannot back a scale comparison")
    return plan, rows, job_id


def load_v2_condition(v2_job, model, step, task, root=V2_ROOT):
    base = root / v2_job
    job = load(base / "job.json")
    check(job["status"] == "complete", "v2 job incomplete")
    k = next(
        (i for i, r in enumerate(job["runs"]) if r == [model, step, task]), None
    )
    check(k is not None, f"{model}/{step}/{task} absent from v2 matrix")
    plan, rows = collect(base / str(k))
    check(plan["model"] == model and plan["step"] == step, "Run identity")
    return plan, rows, v2_job


def family_comparison(small, large):
    """small/large: (plan, rows, job_id). Returns corrected comparisons."""
    check_comparable([("small", small[0], small[1]), ("large", large[0], large[1])])
    comparisons = {
        caliber: mcnemar(large[1], small[1], caliber) for caliber in CALIBERS
    }
    return correct({"large_vs_small": comparisons})["large_vs_small"]


def analyze(v2_job):
    result = dict(v2_job=v2_job, families={})
    for name, spec in FAMILIES.items():
        tasks = {}
        for task in ("arc_easy", "hellaswag", "openbookqa"):
            if name == "pythia":
                small = load_v2_condition(v2_job, *spec["small"], task)
                large = load_v2_condition(v2_job, *spec["large"], task)
            else:
                small = load_v3_condition(spec["small_jobs"][task], task)
                large = load_v3_condition(spec["large_jobs"][task], task)
            comp = family_comparison(small, large)
            key = question_key(small[1])
            check(key == question_key(large[1]), "Question sets differ")
            tasks[task] = dict(
                n=len(key),
                small=dict(job=small[2], **summarize(small[1])),
                large=dict(job=large[2], **summarize(large[1])),
                large_vs_small=comp,
            )
        result["families"][name] = dict(tokenizer=spec["tokenizer"], tasks=tasks)
    return result


def fmt(p):
    return f"{p:.4g}"


def markdown(result):
    lines = [
        "# Within-family scale trend (E3)",
        "",
        f"Larger model as challenger; exact McNemar, Holm within task, "
        f"alpha={ALPHA}. Each family keeps one tokenizer, unlike the "
        "cross-family E2 comparison.",
        "",
    ]
    for name, fam in result["families"].items():
        lines += [f"## {name} ({fam['tokenizer']})", ""]
        lines += [
            "| task | n | acc small→large | Δacc | holm(acc) | sig | Δnorm | holm(norm) | sig | flips |",
            "|---|---:|---|---:|---:|:-:|---:|---:|:-:|:-:|",
        ]
        for task, d in fam["tasks"].items():
            c = d["large_vs_small"]
            a, n = c["acc"], c["acc_norm"]
            lines.append(
                f"| {task} | {d['n']} "
                f"| {d['small']['acc']:.4f} → {d['large']['acc']:.4f} "
                f"| {a['delta']:+.4f} | {fmt(a['holm'])} | "
                f"{'Y' if a['significant'] else 'N'} "
                f"| {n['delta']:+.4f} | {fmt(n['holm'])} | "
                f"{'Y' if n['significant'] else 'N'} "
                f"| {'YES' if c['verdict_changes'] else '-'} |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-job", default="c1fc112cc4fb4f7ba84f02addec86085")
    args = parser.parse_args()
    result = analyze(args.v2_job)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scale.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False), encoding="utf8"
    )
    (OUT / "scale.md").write_text(markdown(result), encoding="utf8")
    print(markdown(result))