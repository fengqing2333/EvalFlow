import numpy as np
from statsmodels.stats.multitest import multipletests

from .analysis import paired
from .contracts import check_matrix_runs
from .core import check, digest, load
from .jobs import collect, models
from .jobs import folder as location


def alert(delta, upper, adjusted):
    return bool(delta <= -0.01 and upper < 0 and adjusted < 0.05)


def gap(row):
    a, b = sorted((x[0] for x in row["raw"]), reverse=True)[:2]
    return a - b


def pair(j, l, r):
    data = []
    for i in (l, r):
        folder = location(j) / str(i)
        p, rows = collect(folder)
        state = load(folder / "model.json")
        check(state["plan"] == digest(p), "Plan identity")
        check(j["runs"][i] == [p["model"], p["step"], p["task"]], "Run identity")
        data.append((p, rows, state))
    (a, x, u), (b, y, v) = data
    for key in ("model", "task", "template", "manifest", "protocol", "pilot"):
        check(a[key] == b[key], "Mismatch: " + key)
    for key in ("tokenizer", "device"):
        check(u[key] == v[key], "Mismatch: " + key)
    for key in ("revision", "weights"):
        check(a[key] != b[key], "Duplicate " + key)
    check(u["tensor"] != v["tensor"], "Duplicate tensor")
    stages = list(models[a["model"]])
    check(stages.index(a["step"]) < stages.index(b["step"]), "Stage order")
    return x, y


def describe(x, y):
    stats = paired([r["correct"] for r in x], [r["correct"] for r in y])
    groups = [
        "ABCD"[3 - 2 * a["correct"] - b["correct"]] for a, b in zip(x, y, strict=True)
    ]
    stats["wrong_changed"] = sum(
        g == "D" and a["prediction"] != b["prediction"] for g, a, b in zip(groups, x, y)
    )
    stats["norm_delta"] = sum(
        b["norm_correct"] - a["norm_correct"] for a, b in zip(x, y)
    ) / len(x)
    tags = [[] for _ in x]
    for name, vals in [
        ("题干", [len(a["prompt"]) for a in x]),
        ("选项", [sum(map(len, a["choices"])) for a in x]),
        ("分差", list(map(gap, x))),
    ]:
        edges = np.percentile(vals, [25, 50, 75])
        for tag, q in zip(tags, np.searchsorted(edges, vals)):
            tag.append(f"{name} Q{q + 1}")
    for tag, a in zip(tags, x):
        tag.append(
            "归一化翻转" if a["prediction"] != a["norm_prediction"] else "归一化稳定"
        )
    stats["slices"] = []
    for name in sorted(set(sum(tags, []))):
        g = [v for v, t in zip(groups, tags) if name in t]
        stats["slices"].append(
            dict(
                name=name,
                n=len(g),
                B=g.count("B"),
                C=g.count("C"),
                delta=(g.count("C") - g.count("B")) / len(g) if len(g) >= 30 else None,
            )
        )
    return stats, groups, tags


def summarize(j):
    full = j["mode"] == "formal"
    if full:
        # Archived runs and the canonical spec may order whole family
        # blocks differently (the v2 archive starts with 410m, the sorted
        # registry order starts with 2.8b). Validate the frozen contract
        # instead of list equality; stored positions are never rewritten,
        # so indices, directions, primary attribution and report order
        # keep following the job's own run list.
        check_matrix_runs(j["runs"])
    if len(j["runs"]) == 1:
        # Single-condition experiment (e.g. a final-release model): there is
        # no pair to compare, so report one accuracy summary instead of an
        # empty comparison list. Keep the evidence chain as strong as the
        # paired path: the stored run state must bind to this exact plan.
        m, a, t = j["runs"][0]
        folder = location(j) / "0"
        p, rows = collect(folder)
        check(p["model"] == m and p["step"] == a and p["task"] == t, "Run identity")
        state = load(folder / "model.json")
        check(state["plan"] == digest(p), "Plan identity")
        n = len(rows)
        return [
            dict(
                single=True,
                l=0,
                r=0,
                model=m,
                task=t,
                a=a,
                b=a,
                n=n,
                correct=sum(r["correct"] for r in rows),
                acc=sum(r["acc"] for r in rows) / n,
                acc_norm=sum(r["acc_norm"] for r in rows) / n,
                flips=sum(r["prediction"] != r["norm_prediction"] for r in rows),
                label="单模型摘要",
            )
        ]
    result = []
    triples = full or len(j["runs"]) == 3
    if triples:
        groups = [[(i, i + 2), (i, i + 1), (i + 1, i + 2)] for i in range(0, len(j["runs"]), 3)]
    elif len(j["runs"]) == 2:
        groups = [[(0, 1)]]
    else:
        check(False, "Unsupported run count")
    for group in groups:
        for l, r in group:
            m, a, t = j["runs"][l]
            stats = describe(*pair(j, l, r))[0]
            stats.update(
                l=l, r=r, model=m, task=t, a=a, b=j["runs"][r][1], label="探索对照"
            )
            result.append(stats)
    if full:
        main = result[::3]
        for d, p in zip(main, multipletests([d["p"] for d in main], method="holm")[1]):
            d.update(
                holm=float(p),
                label="退化告警"
                if alert(d["delta"], d["ci"][1], p)
                else "下降待观察"
                if d["delta"] < 0
                else "未见整体下降",
            )
    if j["mode"] in ("precision", "repeat"):
        from .diagnosis import control_summary

        result[0]["controls"] = [
            {k: v for k, v in r.items() if k != "details"} for r in control_summary(j)
        ]
    return result
