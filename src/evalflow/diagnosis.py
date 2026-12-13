"""Verified trajectories and within-checkpoint controls. No model calls."""

from collections import Counter

from . import jobs as q
from .core import check, digest, load
from .results import gap, pair

CODES = ("111", "000", "011", "001", "100", "110", "101", "010")


def traces(j, start):
    check(
        j["status"] == "complete"
        and start >= 0
        and start % 3 == 0
        and start + 2 < len(j["runs"]),
        "Incomplete triple",
    )
    x, y = pair(j, start, start + 1)
    _, z = pair(j, start + 1, start + 2)
    pair(j, start, start + 2)
    check(len({r["id"] for r in x}) == len(x), "Duplicate sample")
    records = []
    for i, group in enumerate(zip(x, y, z, strict=True)):
        a, b, c = group
        check(
            all(
                all(a[k] == r[k] for k in ("id", "prompt", "choices", "gold"))
                for r in group
            ),
            "Sample drift",
        )
        flags = []
        gaps = list(map(gap, group))
        if min(gaps) == 0:
            flags.append("并列")
        if any(0 < v <= 0.05 for v in gaps):
            flags.append("小分差")
        if any(r["norm_prediction"] != r["prediction"] for r in group):
            flags.append("归一化翻转")
        if len({r["prediction"] for r in group}) > 1:
            flags.append("换选项")
        if any(
            not u["correct"] and not v["correct"] and u["prediction"] != v["prediction"]
            for u, v in ((a, b), (a, c), (b, c))
        ):
            flags.append("错选项变化")
        records.append(
            dict(
                index=i,
                id=a["id"],
                code="".join(str(r["correct"]) for r in group),
                category=a.get("category", ""),
                flags=flags,
                gaps=gaps,
                stages=group,
            )
        )
    return records


def overview(records):
    counts = Counter(r["code"] for r in records)
    categories = []
    for cat in sorted({r["category"] for r in records}):
        rows = [r for r in records if r["category"] == cat]
        categories.append(
            dict(
                name=cat,
                n=len(rows),
                correct=[sum(r["code"][k] == "1" for r in rows) for k in range(3)],
            )
        )
    return dict(
        counts={code: counts[code] for code in CODES},
        categories=categories,
        flags=dict(Counter(f for r in records for f in r["flags"])),
    )


def control_summary(job):
    check(job["mode"] in ("precision", "repeat"), "Not a control")
    parent = q.lookup(job["parent"])
    check(
        parent["status"] == "complete" and parent["runs"] == job["runs"], "Wrong parent"
    )
    results = []
    for k, run in enumerate(job["runs"]):
        paths = [q.folder(j) / str(k) for j in (parent, job)]
        (a, x), (b, y) = map(q.collect, paths)
        u, v = [load(p / "model.json") for p in paths]
        check(u["plan"] == digest(a) and v["plan"] == digest(b), "Plan identity")
        check([a[f] for f in ("model", "step", "task")] == run, "Wrong condition")
        check(all(u[key] == v[key] for key in ("tokenizer", "device")), "Runtime drift")
        left = dict(a["protocol"])
        if job["mode"] == "precision":
            check(
                a["model"] == "410m" and left["dtype"] == "float16",
                "Invalid precision baseline",
            )
            left["dtype"] = "float32"
        check(left == b["protocol"], "Control protocol mismatch")
        check(
            {
                key: val
                for key, val in a.items()
                if key not in ("protocol", "samples", "manifest")
            }
            == {
                key: val
                for key, val in b.items()
                if key not in ("protocol", "samples", "manifest")
            },
            "Control condition mismatch",
        )
        lookup = {idx: i for i, idx in enumerate(parent["indices"])}
        check(all(idx in lookup for idx in job["indices"]), "Foreign subset")
        ids = [lookup[idx] for idx in job["indices"]]
        check([a["samples"][i] for i in ids] == b["samples"], "Control samples changed")
        matches = list(zip([x[i] for i in ids], y, strict=True))
        differences = []
        for r, s in matches:
            changed = r["prediction"] != s["prediction"]
            differences.append(
                dict(
                    id=r["id"],
                    before=r["prediction"],
                    after=s["prediction"],
                    gold=r["gold"],
                    changed=changed,
                    norm_changed=r["norm_prediction"] != s["norm_prediction"],
                    gaps=[gap(r), gap(s)],
                    scores=[[p[0] for p in row["raw"]] for row in (r, s)],
                    error=max(
                        abs(p[0] - q[0])
                        for p, q in zip(r["raw"], s["raw"], strict=True)
                    ),
                )
            )
        loss = sum(r["correct"] > s["correct"] for r, s in matches)
        gain = sum(r["correct"] < s["correct"] for r, s in matches)
        results.append(
            dict(
                step=run[1],
                n=len(y),
                B=loss,
                C=gain,
                delta=(gain - loss) / len(y),
                changed=sum(d["changed"] for d in differences),
                norm_changed=sum(d["norm_changed"] for d in differences),
                max_error=max(d["error"] for d in differences),
                ties=[sum(d["gaps"][i] == 0 for d in differences) for i in (0, 1)],
                seconds=[u["seconds"], v["seconds"]],
                peak=[u["peak"], v["peak"]],
                details=sorted(
                    differences, key=lambda d: (not d["changed"], min(d["gaps"]))
                ),
            )
        )
    return results
