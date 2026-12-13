"""Local serial acceptance. Run alongside evalflow worker."""

from evalflow.cli import offline
from evalflow.jobs import listing, submit, spec
from evalflow.registry import tasks, models, dataset, out, root, freeze
from evalflow.core import digest, check, save, load
import time

offline(False)


def wait(j):
    while True:
        current = next(i for i in listing() if i["id"] == j["id"])
        if current["status"] == "complete":
            return current
        check(current["status"] in ("queued", "running", "validating"), str(current))
        time.sleep(5)


if __name__ == "__main__":
    protocol = dict(
        version=2,
        seed=42,
        draws=10000,
        absolute_tolerance=1e-5,
        primary=9,
        threshold=-0.01,
        alpha=0.05,
    )
    manifest = []
    for t in tasks:
        pilot = dataset(t, True)[1]
        formal = dataset(t, False)[1]
        check(
            not {x["content"] for x in pilot}.intersection(
                x["content"] for x in formal
            ),
            "Overlap",
        )
        for m, steps in models.items():
            a, b, c = list(steps)
            p, _ = freeze(m, a, t, False)
            manifest.append([m, t, p["manifest"], p["protocol"]])
    protocol["inputs"] = manifest
    protocol["models"] = models
    key = digest(protocol)
    save(out / (key + ".json"), protocol)
    for m, steps in models.items():
        a, b, c = list(steps)
        for t in tasks:
            j = wait(submit(key + m + t, spec(m, t, a, c)))
            print("pilot", m, t, j["id"], flush=True)
        wait(submit(key + m + "middle", spec(m, "arc_easy", a, b)))
    j = submit(key, spec(None, None, None, None, True), "formal")
    print("formal", j["id"], flush=True)
    wait(j)
    print("validated", j["id"])
