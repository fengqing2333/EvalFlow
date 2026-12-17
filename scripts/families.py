"""Cross-family final-stage comparison and tokenizer-bias analysis.

Compares one final stage per registered model family on the same frozen
questions, using only verified local results (jobs.collect re-checks every
shard receipt). Qwen3 runs come from the v3 experiment route; the three
Pythia/SmolLM2 conditions come from the archived v2 formal matrix.

Outputs artifacts/families/families.json plus a Markdown summary. No model
calls, no network: this is a read-only re-analysis of stored predictions.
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

# One final stage per family: the v2 matrix holds the Pythia/SmolLM2 legs.
REPRESENTATIVES = {
    "pythia-410m": ("410m", "step143000"),
    "pythia-2.8b": ("2.8b", "step143000"),
    "smollm2-1.7b": ("smol", "step-5125000"),
    "qwen3-1.7b": ("qwen3-1.7b", "step0"),
}


def find_v2_runs(job_id):
    """Map (model, step, task) -> rows for the archived formal matrix."""
    base = V2_ROOT / job_id
    job = load(base / "job.json")
    check(job["status"] == "complete", "v2 job incomplete")
    found = {}
    for k, (m, s, t) in enumerate(job["runs"]):
        if (m, s) in {(a, b) for a, b in REPRESENTATIVES.values()}:
            plan, rows = collect(base / str(k))
            check(plan["model"] == m and plan["step"] == s and plan["task"] == t,
                  "Run identity")
            found[(m, s, t)] = (rows, load(base / str(k) / "model.json")["tokenizer"])
    return found


def find_v3_run(task):
    """Locate the completed single-stage Qwen3 experiment for one task."""
    for path in sorted(V3_ROOT.glob("*/job.json")):
        job = load(path)
        if job.get("status") != "complete":
            continue
        runs = job["runs"]
        if len(runs) == 1 and runs[0] == ["qwen3-1.7b", "step0", task]:
            plan, rows = collect(path.parent / "0")
            state = load(path.parent / "0" / "model.json")
            check(state["plan"] == digest(plan), "Plan identity")
            return rows, job["id"], state["tokenizer"]
    raise SystemExit(f"no completed v3 run for {task}")


def summarize(rows):
    n = len(rows)
    acc = sum(r["acc"] for r in rows) / n
    accn = sum(r["acc_norm"] for r in rows) / n
    flips = sum(r["prediction"] != r["norm_prediction"] for r in rows)
    return dict(n=n, correct=sum(r["acc"] for r in rows), acc=acc,
                acc_norm=accn, flips=flips)


def mcnemar(a, b):
    """Exact paired test on discordant items. a is the challenger."""
    x = {r["id"]: r for r in a}
    y = {r["id"]: r for r in b}
    check(set(x) == set(y), "Question sets differ")
    bc = cb = 0
    for qid in x:
        ac, cc = x[qid]["acc"], y[qid]["acc"]
        bc += ac and not cc
        cb += cc and not ac
    p = binomtest(bc, bc + cb, 0.5).pvalue if bc + cb else 1.0
    return dict(delta=(sum(r["acc"] for r in a) - sum(r["acc"] for r in b)) / len(a),
                challenger_right=bc, opponent_right=cb, p=p)


def analyze(v2_job):
    v2 = find_v2_runs(v2_job)
    result = dict(v2_job=v2_job, tasks={})
    for task in ("arc_easy", "hellaswag", "openbookqa"):
        legs = {}
        for label, (m, s) in REPRESENTATIVES.items():
            if label == "qwen3-1.7b":
                rows, jid, tok = find_v3_run(task)
            else:
                rows, tok = v2[(m, s, task)]
                jid = v2_job
            check(len({r["id"] for r in rows}) == len(rows), "Duplicate ids")
            legs[label] = dict(rows=rows, job=jid, tokenizer=tok, **summarize(rows))
        # Same frozen questions across every family for this task.
        ids = [set(r["id"] for r in leg["rows"]) for leg in legs.values()]
        check(all(s == ids[0] for s in ids), "Task question sets differ")
        comparisons = {}
        for label in legs:
            if label == "qwen3-1.7b":
                continue
            comparisons[label] = mcnemar(legs["qwen3-1.7b"]["rows"], legs[label]["rows"])
        holm = multipletests([c["p"] for c in comparisons.values()], method="holm")[1]
        for (label, c), p in zip(comparisons.items(), holm):
            c["holm"] = float(p)
        result["tasks"][task] = dict(
            n=ids[0].__len__(),
            models={k: {f: v for f, v in leg.items() if f != "rows"}
                    for k, leg in legs.items()},
            qwen3_vs=comparisons,
        )
    return result


def markdown(result):
    lines = ["# Cross-family final-stage comparison", ""]
    for task, data in result["tasks"].items():
        distinct = len({m["tokenizer"] for m in data["models"].values()})
        lines += [f"## {task} (n={data['n']}, {distinct} distinct tokenizers)", "",
                  "| model | acc | acc_norm | norm flips | tokenizer |",
                  "|---|---:|---:|---:|---|"]
        for label, m in data["models"].items():
            lines.append(
                f"| {label} | {m['acc']:.4f} | {m['acc_norm']:.4f} | {m['flips']} "
                f"| `{str(m['tokenizer'])[:12]}` |"
            )
        lines += ["", "Qwen3-1.7B vs (exact McNemar, Holm within task):", ""]
        for label, c in data["qwen3_vs"].items():
            lines.append(
                f"- {label}: delta {c['delta']:+.4f} "
                f"(discordant {c['challenger_right']}:{c['opponent_right']}, "
                f"p={c['p']:.3g}, holm={c['holm']:.3g})"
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