"""Replay frozen v3 plans in a separate locked environment."""

import random

from filelock import FileLock

from evalflow import experiments as exp
from evalflow import jobs as q
from evalflow.cli import offline
from evalflow.core import check, load, save
from evalflow.engine import infer
from evalflow.registry import model_for


def replay(job, k):
    import torch

    folder = q.folder(job) / str(k)
    original, rows = q.collect(folder)
    p, task = exp.prepare(job, k)
    check(original == p, "Plan drift")
    model, state = model_for(p)
    saved = load(folder / "model.json")
    check(
        all(state[key] == saved[key] for key in ("device", "tokenizer", "tensor")),
        "Model drift",
    )

    def sample(indices):
        diffs = []
        changed = []
        size = p["protocol"]["shard"]
        for offset in range(0, len(indices), size):
            subset = indices[offset : offset + size]
            for i, r in zip(
                subset,
                infer(task, model, [p["samples"][i] for i in subset]),
                strict=True,
            ):
                ref = rows[i]
                check(ref["id"] == r["id"], "Sample ID")
                if any(ref[f] != r[f] for f in ("prediction", "norm_prediction")):
                    changed.append(r["id"])
                diffs.extend(
                    abs(x[0] - y[0]) for x, y in zip(ref["raw"], r["raw"], strict=True)
                )
        result = dict(
            job=job["id"],
            condition=k,
            n=len(indices),
            max_error=max(diffs),
            changed=changed,
            indices=indices,
        )
        save(q.out / "reproduction" / job["id"] / f"{k}-{len(indices)}.json", result)
        print(job["id"], k, len(indices), max(diffs), changed, flush=True)
        return not changed and max(diffs) <= 1e-5

    if not sample(sorted(random.Random(42).sample(range(len(rows)), 10))):
        check(sample(list(range(len(rows)))), "Unresolved reproduction mismatch")
    model = None
    torch.cuda.empty_cache()


if __name__ == "__main__":
    offline(False)
    with FileLock(q.gpu):
        for group in ("precision", "geo"):
            for id in load(q.out / (group + ".json")):
                job = q.lookup(id)
                for k in range(len(job["runs"])):
                    replay(job, k)
