"""Cross-family final-stage comparison and scoring-caliber analysis.

Compares one final stage per registered model family on the same frozen
questions, using only verified local results (jobs.collect re-checks every
shard receipt). The Qwen3 experiments are pinned by job id below so the
analysis input cannot drift when new experiments exist.

For every opponent, both raw accuracy and length-normalized accuracy get
an exact paired McNemar test with Holm correction within the task; the
report flags comparisons whose significance verdict changes between the
two calibers. Read-only re-analysis: no model calls, no network.

Outputs artifacts/families/families.json plus a Markdown summary.
"""
import argparse
import json
from pathlib import Path

from statsmodels.stats.multitest import multipletests
from scipy.stats import binomtest

from evalflow.core import check, load, digest
from evalflow.jobs import collect

V2_ROOT = Path("runs/v2")
V3_ROOT = Path("runs/v3")
OUT = Path("artifacts/families")

# Pinned analysis inputs (2026-12-18 runs). Changing these requires a
# deliberate edit here, never implicit "newest completed job" selection.
QWEN3_JOBS = {
    "arc_easy": "255b5f4b386543e4a55da0c2e1ada552",
    "hellaswag": "26a6d290a235436cb99818a1403de098",
    "openbookqa": "d2724b9805f64f4cb0c3178f1fe64986",
}
QWEN3 = ("qwen3-1.7b", "step0")

# One final stage per family: the v2 matrix holds the Pythia/SmolLM2 legs.
REPRESENTATIVES = {
    "pythia-410m": ("410m", "step143000"),
    "pythia-2.8b": ("2.8b", "step143000"),
    "smollm2-1.7b": ("smol", "step-5125000"),
    "qwen3-1.7b": QWEN3,
}

ALPHA = 0.05
CALIBERS = ("acc", "acc_norm")


def validate_v3_job(job, task):
    """Pure checks on a decoded v3 job record for one pinned task."""
    check(job["status"] == "complete", "v3 job incomplete")
    check(
        job["runs"] == [[QWEN3[0], QWEN3[1], task]],
        "v3 job runs differ from the pinned Qwen3 condition",
    )


def load_v3(task, root=V3_ROOT):
    job_id = QWEN3_JOBS[task]
    path = root / job_id / "job.json"
    check(path.is_file(), f"pinned v3 job {job_id} missing for {task}")
    job = load(path)
    validate_v3_job(job, task)
    plan, rows = collect(root / job_id / "0")
    check(plan["model"] == QWEN3[0] and plan["step"] == QWEN3[1], "Run identity")
    state = load(root / job_id / "0" / "model.json")
    check(state["plan"] == digest(plan), "Plan identity")
    return rows, job_id, state["tokenizer"]


def load_v2(job_id, root=V2_ROOT):
    """Map (model, step, task) -> (rows, tokenizer) for final stages only."""
    base = root / job_id
    job = load(base / "job.json")
    check(job["status"] == "complete", "v2 job incomplete")
    wanted = {(a, b) for label, (a, b) in REPRESENTATIVES.items() if label != "qwen3-1.7b"}
    found = {}
    for k, (m, s, t) in enumerate(job["runs"]):
        if (m, s) in wanted:
            plan, rows = collect(base / str(k))
            check(plan["model"] == m and plan["step"] == s, "Run identity")
            found[(m, s, t)] = (rows, load(base / str(k) / "model.json")["tokenizer"])
    return found


def question_key(rows):
    """Per-question identity: id -> (content digest, gold, choices)."""
    key = {}
    for r in rows:
        check(r["id"] not in key, "Duplicate ids")
        key[r["id"]] = (r["content"], r["gold"], tuple(r["choices"]))
    check(key, "Empty question set")
    return key


def check_comparable(entries):
    """entries: list of (label, plan, rows). Enforce one frozen protocol.

    Same task, prompt template, sample manifest, scoring precision and
    shots, plus identical per-question content/gold/choices. Protocol
    checksums (engine/lock) legitimately differ between the archived v2
    runs and current v3 runs, so they are not compared; the manifest and
    per-question digests carry the question-set identity instead.
    """
    base_label, plan0, rows0 = entries[0]
    key0 = question_key(rows0)
    for label, plan, rows in entries[1:]:
        for field in ("task", "template", "manifest"):
            check(
                plan[field] == plan0[field],
                f"{label}: {field} differs from {base_label}",
            )
        for field in ("dtype", "shots"):
            check(
                plan["protocol"][field] == plan0["protocol"][field],
                f"{label}: protocol {field} differs from {base_label}",
            )
        check(
            question_key(rows) == key0,
            f"{label}: questions differ from {base_label}",
        )


def summarize(rows):
    n = len(rows)
    return dict(
        n=n,
        correct=sum(r["acc"] for r in rows),
        acc=sum(r["acc"] for r in rows) / n,
        acc_norm=sum(r["acc_norm"] for r in rows) / n,
        flips=sum(r["prediction"] != r["norm_prediction"] for r in rows),
    )


def mcnemar(a, b, caliber="acc"):
    """Exact paired test on discordant items. a is the challenger."""
    x = {r["id"]: r for r in a}
    y = {r["id"]: r for r in b}
    check(set(x) == set(y), "Question sets differ")
    right = wrong = 0
    for qid in x:
        ca, cb = x[qid][caliber], y[qid][caliber]
        right += ca and not cb
        wrong += cb and not ca
    p = binomtest(right, right + wrong, 0.5).pvalue if right + wrong else 1.0
    delta = (sum(r[caliber] for r in a) - sum(r[caliber] for r in b)) / len(a)
    return dict(delta=delta, challenger_right=right, opponent_right=wrong, p=p)


def correct(comparisons):
    """Holm-adjust within task and mark the ALPHA verdict per caliber."""
    for caliber in CALIBERS:
        holm = multipletests(
            [c[caliber]["p"] for c in comparisons.values()], method="holm"
        )[1]
        for c, p in zip(comparisons.values(), holm):
            c[caliber]["holm"] = float(p)
            c[caliber]["significant"] = bool(float(p) < ALPHA)
    for c in comparisons.values():
        c["verdict_changes"] = (
            c["acc"]["significant"] != c["acc_norm"]["significant"]
        )
    return comparisons


def analyze(v2_job, v3_root=V3_ROOT, v2_root=V2_ROOT):
    v2 = load_v2(v2_job, v2_root)
    v2_runs = load(v2_root / v2_job / "job.json")["runs"]
    result = dict(v2_job=v2_job, v3_jobs=dict(QWEN3_JOBS), tasks={})
    for task in ("arc_easy", "hellaswag", "openbookqa"):
        legs, entries = {}, []
        for label, (m, s) in REPRESENTATIVES.items():
            if label == "qwen3-1.7b":
                rows, jid, tok = load_v3(task, v3_root)
                base, k = v3_root / QWEN3_JOBS[task], "0"
            else:
                rows, tok = v2[(m, s, task)]
                jid = v2_job
                base = v2_root / v2_job
                k = str(next(i for i, r in enumerate(v2_runs)
                             if r[:2] == [m, s] and r[2] == task))
            legs[label] = dict(rows=rows, job=jid, tokenizer=tok, **summarize(rows))
            entries.append((label, load(base / k / "plan.json"), rows))
        check_comparable(entries)
        qwen_rows = legs["qwen3-1.7b"]["rows"]
        comparisons = {}
        for label, leg in legs.items():
            if label != "qwen3-1.7b":
                comparisons[label] = {
                    caliber: mcnemar(qwen_rows, leg["rows"], caliber)
                    for caliber in CALIBERS
                }
        correct(comparisons)
        result["tasks"][task] = dict(
            n=legs["qwen3-1.7b"]["n"],
            models={k: {f: v for f, v in leg.items() if f != "rows"}
                    for k, leg in legs.items()},
            qwen3_vs=comparisons,
        )
    return result


def fmt(p):
    return f"{p:.4g}"


def markdown(result):
    lines = ["# Cross-family final-stage comparison", ""]
    lines += [
        f"Calibers: raw acc and length-normalized acc_norm; "
        f"exact McNemar, Holm within task, alpha={ALPHA}.",
        "",
    ]
    for task, data in result["tasks"].items():
        distinct = len({m["tokenizer"] for m in data["models"].values()})
        lines += [
            f"## {task} (n={data['n']}, {distinct} distinct tokenizers)",
            "",
            "| model | acc | acc_norm | norm flips | tokenizer |",
            "|---|---:|---:|---:|---|",
        ]
        for label, m in data["models"].items():
            lines.append(
                f"| {label} | {m['acc']:.4f} | {m['acc_norm']:.4f} | {m['flips']} "
                f"| `{str(m['tokenizer'])[:12]}` |"
            )
        lines += [
            "",
            "Qwen3-1.7B vs (significance per caliber may differ):",
            "",
            "| opponent | Δacc | holm(acc) | sig | Δnorm | holm(norm) | sig | verdict flips |",
            "|---|---:|---:|:-:|---:|---:|:-:|:-:|",
        ]
        for label, c in data["qwen3_vs"].items():
            a, n = c["acc"], c["acc_norm"]
            lines.append(
                f"| {label} | {a['delta']:+.4f} | {fmt(a['holm'])} | "
                f"{'Y' if a['significant'] else 'N'} | {n['delta']:+.4f} | "
                f"{fmt(n['holm'])} | {'Y' if n['significant'] else 'N'} | "
                f"{'YES' if c['verdict_changes'] else '-'} |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-job", default="c1fc112cc4fb4f7ba84f02addec86085")
    args = parser.parse_args()
    result = analyze(args.v2_job)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "families.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False), encoding="utf8"
    )
    (OUT / "families.md").write_text(markdown(result), encoding="utf8")
    print(markdown(result))