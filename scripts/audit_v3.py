"""Independent numerical audit of three-stage runs and precision controls."""

import hashlib
import math
import sys
from collections import Counter

from evalflow import contracts
from evalflow import jobs as q
from evalflow.core import check, load, save
from evalflow.diagnosis import control_summary, overview, traces


def audit(job):
    base = q.folder(job)
    report = load(base / "report.json")
    check(job["status"] == "complete" and len(report) == len(job["runs"]), "Incomplete")
    all_rows = []
    summaries = []
    for k, run in enumerate(job["runs"]):
        folder = base / str(k)
        plan = load(folder / "plan.json")
        check(run == [plan[key] for key in ("model", "step", "task")], "Run")
        rows = []
        size = plan["protocol"]["shard"]
        for i in range(0, len(plan["samples"]), size):
            path = folder / f"{i}.json"
            check(
                hashlib.sha256(path.read_bytes()).hexdigest()
                == load(folder / f"{i}.ok")[1],
                "Checksum",
            )
            for row, expected in zip(
                load(path), plan["samples"][i : i + size], strict=True
            ):
                check(all(row[key] == v for key, v in expected.items()), "Sample")
                scores = [v[0] for v in row["raw"]]
                check(all(map(math.isfinite, scores)), "Nonfinite")
                norm = [v / len(c) for v, c in zip(scores, row["choices"], strict=True)]
                pred = scores.index(max(scores))
                npred = norm.index(max(norm))
                check(
                    row["prediction"] == pred and row["norm_prediction"] == npred,
                    "Prediction",
                )
                check(row["acc"] == row["correct"] == int(pred == row["gold"]), "Score")
                check(
                    row["acc_norm"] == row["norm_correct"] == int(npred == row["gold"]),
                    "Norm",
                )
                rows.append((row["id"], row["correct"], pred))
        all_rows.append(rows)
    check(sum(map(len, all_rows)) == job["total"], "Coverage")
    for k in range(0, len(all_rows), 3):
        counts = Counter()
        for group in zip(*all_rows[k : k + 3], strict=True):
            check(len({r[0] for r in group}) == 1, "Identity")
            counts["".join(str(r[1]) for r in group)] += 1
        summary = overview(traces(job, k))
        check(counts == Counter(summary["counts"]), "Trajectory")
        for d, (a, b) in zip(report[k : k + 3], [(0, 2), (0, 1), (1, 2)], strict=True):
            check((d["l"], d["r"]) == (k + a, k + b), "Direction")
            check(
                [
                    sum(n for code, n in counts.items() if code[a] + code[b] == ab)
                    for ab in ("11", "10", "01", "00")
                ]
                == [d[key] for key in "ABCD"],
                "Projection",
            )
        summaries.append(summary)
    print(
        job["id"],
        "verified",
        job["total"],
        "predictions",
        len(summaries),
        "triples",
        flush=True,
    )
    return summaries, all_rows


def verify(archive):
    old = q.lookup(archive)
    check(old["mode"] == "formal", "Historical matrix")
    check(old["total"] == contracts.matrix_total(), "Historical matrix size")
    contracts.check_matrix_runs(old["runs"])
    historical, _ = audit(old)
    save(q.out / "historical.json", historical)
    if "--historical" in sys.argv:
        return
    base, variant = map(q.lookup, load(q.out / "precision.json"))
    check(
        variant["parent"] == base["id"] and variant["mode"] == "precision",
        "Wrong parent",
    )
    _, x = audit(base)
    _, y = audit(variant)
    stats = control_summary(variant)
    for i, (a, b, stat) in enumerate(zip(x, y, stats, strict=True)):
        check(
            base["runs"][i][::2] == ["410m", "openbookqa"] and len(a) == len(b) == 500,
            "Precision matrix",
        )
        check(
            stat["changed"] == sum(r[2] != s[2] for r, s in zip(a, b, strict=True)),
            "Precision changes",
        )
        check(
            stat["C"] - stat["B"]
            == sum(s[1] - r[1] for r, s in zip(a, b, strict=True)),
            "Delta",
        )
        print(stat["step"], {k: v for k, v in stat.items() if k != "details"})
    # GeoBench: the same frozen contract the generator used — one job per
    # historical family, three stages each, one shared item-set version.
    # Duplicates, missing or foreign families, wrong stages and mixed
    # item sets are rejected; the pilot stays out of the formal statistics.
    geo = list(map(q.lookup, load(q.out / "geo.json")))
    check(len(geo) == len(contracts.GEO_MODELS), "Model coverage")
    seen, versions = set(), set()
    for j in geo:
        model, version = contracts.check_geo_job(j)
        check(model not in seen, "Duplicate Geo family")
        seen.add(model)
        versions.add(version)
    check(seen == set(contracts.GEO_MODELS), "Geo family coverage")
    check(len(versions) == 1, "Dataset version")
    for j in geo:
        summary, _ = audit(j)
        check(
            j["total"] == contracts.GEO_FORMAL_SIZE * len(contracts.stages(j["runs"][0][0]))
            and sorted(c["n"] for c in summary[0]["categories"])
            == [contracts.GEO_PER_CATEGORY] * len(contracts.GEO_CATEGORY_NAMES),
            "Geo coverage",
        )
    pilot_file = q.out / "geo-pilot.json"
    if pilot_file.is_file():
        pilots = list(map(q.lookup, load(pilot_file)))
        check(len(pilots) == 1, "Geo pilot count")
        model, _ = contracts.check_geo_job(pilots[0])
        check(model == contracts.GEO_PILOT, "Geo pilot model")
        check(
            pilots[0]["total"] == contracts.GEO_PILOT_SIZE * len(contracts.stages(model)),
            "Geo pilot size",
        )
    print("Verified 3216 new predictions")


if __name__ == "__main__":
    verify(sys.argv[1])
