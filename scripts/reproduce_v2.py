"""Sample independently in a separate locked environment."""

import sys, random
from filelock import FileLock
from evalflow.cli import offline
from evalflow.registry import freeze, model_for, out, root, gpu
from evalflow.engine import infer
from evalflow.core import load, save, check
from evalflow.jobs import collect

offline(False)
job = load(root / sys.argv[1] / "job.json")
check(job["mode"] == "formal" and job["status"] == "complete", "Incomplete matrix")
with FileLock(str(gpu)):
    for k, (m, s, t) in enumerate(job["runs"]):
        plan, rows = collect(root / job["id"] / str(k))
        p, task = freeze(m, s, t, False)
        check(plan == p, "Plan drift")
        model, _ = model_for(p)
        indices = sorted(random.Random(42).sample(range(len(rows)), 10))

        def run(indices):
            actual = infer(task, model, [p["samples"][i] for i in indices])
            pairs = list(zip(actual, [rows[i] for i in indices], strict=True))
            diff = max(
                abs(r[0] - v[0]) for a, b in pairs for r, v in zip(a["raw"], b["raw"])
            )
            changed = [
                a["id"]
                for a, b in pairs
                if any(a[f] != b[f] for f in ("prediction", "norm_prediction"))
            ]
            result = dict(n=len(actual), diff=diff, changed=changed, rows=actual)
            save(out / "reproduction" / job["id"] / f"{k}-{len(actual)}.json", result)
            print(k, len(actual), diff, changed, flush=True)
            return diff <= 1e-5 and not changed

        if not run(indices):
            check(run(range(len(rows))), "Unresolved discrepancy")
        del model
