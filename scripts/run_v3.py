"""Run small checks before the full GPU experiments. Use with an idle queue."""

import sys
from pathlib import Path

from evalflow import jobs as q
from evalflow.cli import offline
from evalflow.core import check, digest, save
from evalflow.experiments import design, freeze_dataset, submit, validate
from evalflow.results import gap


def run(plan, mode="experiment", parent=None):
    key = digest([plan, mode, parent])
    job = submit(plan, key, mode, parent)
    print(job["id"], mode, plan["total"], job["status"], flush=True)
    if job["status"] == "queued":
        q.work(once=True)
    job = q.lookup(job["id"])
    check(job["status"] == "complete", job.get("error") or job["status"])
    print("complete", job["done"], flush=True)
    return job


def precision(historical):
    old = q.lookup(historical)
    idx = old["runs"].index(["410m", "step143000", "openbookqa"])
    _, rows = q.collect(q.folder(old) / str(idx))
    order = sorted(range(len(rows)), key=lambda i: gap(rows[i]))
    subset = sorted(order[:5] + order[-5:])
    for selected in [subset, None]:
        args = dict(
            model="410m",
            task="openbookqa",
            stages=list(q.models["410m"]),
            size=len(selected or rows),
            indices=selected,
        )
        baseline = run(design(**args))
        variant = run(design(**args, dtype="float32"), "precision", baseline["id"])
        save(
            q.out / ("pilot.json" if selected else "precision.json"),
            [baseline["id"], variant["id"]],
        )


def geo(path):
    lines = Path(path).read_text(encoding="utf8").splitlines()
    for size in [8, 24]:
        text = "\n".join(lines[:size])
        result = validate(text)
        check(result["size"] == size and not result["errors"], str(result["errors"]))
        d = freeze_dataset("GeoBench • " + str(size), text, result["version"])
        ids = []
        for model in ["410m"] if size == 8 else q.models:
            ids.append(
                run(design(model, d["version"], list(q.models[model]), size, shard=8))[
                    "id"
                ]
            )
        save(q.out / ("geo-pilot.json" if size == 8 else "geo.json"), ids)


if __name__ == "__main__":
    offline(False)
    {"precision": precision, "geo": geo}[sys.argv[1]](sys.argv[2])
