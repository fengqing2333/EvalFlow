"""Local serial acceptance. Run alongside evalflow worker."""

from evalflow import contracts
from evalflow.cli import offline
from evalflow.jobs import listing, submit, spec
from evalflow.registry import models, dataset, out, freeze
from evalflow.core import digest, check, save
import time

offline(False)


def wait(j):
    while True:
        current = next(i for i in listing() if i["id"] == j["id"])
        if current["status"] == "complete":
            return current
        check(current["status"] in ("queued", "running", "validating"), str(current))
        time.sleep(5)


def main():
    # The full matrix is the frozen v2 study: three families with three
    # stages each on three tasks. Precheck, protocol record, pilots and
    # the formal plan all read this one condition list, so a missing or
    # drifted contract condition fails here, before anything is queued,
    # and registrations outside the contract never join the run.
    contracts.validate()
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
    for t in contracts.MATRIX_TASKS:
        pilot = dataset(t, True)[1]
        formal = dataset(t, False)[1]
        check(
            not {x["content"] for x in pilot}.intersection(
                x["content"] for x in formal
            ),
            "Overlap",
        )
        for m in contracts.MATRIX_STAGES:
            first = contracts.stages(m)[0]
            p, _ = freeze(m, first, t, False)
            manifest.append([m, t, p["manifest"], p["protocol"]])
    protocol["inputs"] = manifest
    protocol["models"] = {m: dict(models[m]) for m in contracts.MATRIX_STAGES}
    key = digest(protocol)
    save(out / (key + ".json"), protocol)
    for m in contracts.MATRIX_STAGES:
        a, b, c = contracts.stages(m)
        for t in contracts.MATRIX_TASKS:
            j = wait(submit(key + m + t, spec(m, t, a, c)))
            print("pilot", m, t, j["id"], flush=True)
        wait(submit(key + m + "middle", spec(m, "arc_easy", a, b)))
    j = submit(key, spec(None, None, None, None, True), "formal")
    print("formal", j["id"], flush=True)
    wait(j)
    print("validated", j["id"])


if __name__ == "__main__":
    main()