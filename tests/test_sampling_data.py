import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ROOT / "examples/sampling_counts.json"


def test_public_counts():
    rows = json.loads(COUNTS.read_bytes())
    pythia = ("step10000", "step50000", "step143000")
    models = {"Pythia-410M": pythia, "Pythia-2.8B": pythia,
              "SmolLM2-1.7B": ("step-125000", "step-2500000", "step-5125000")}
    tasks = {"arc_easy": 2366, "hellaswag": 1000, "openbookqa": 500}
    expected = {(model, task, a, b) for model, steps in models.items()
                for task in tasks for a, b in combinations(steps, 2)}
    assert len(rows) == len(expected) == 27
    changes = {}
    for row in rows:
        assert set(row) == {"model", "task", "before", "after", "population",
                            "regressions", "improvements"}
        key = tuple(row[k] for k in ("model", "task", "before", "after"))
        expected.remove(key)
        n, b, c = (row[k] for k in ("population", "regressions", "improvements"))
        assert all(type(v) is int for v in (n, b, c))
        assert n == tasks[row["task"]] and min(b, c) >= 0 and b + c <= n
        changes[key] = c - b
    for model, (x, y, z) in models.items():
        for task in tasks:
            assert changes[model, task, x, z] == (
                changes[model, task, x, y] + changes[model, task, y, z])
