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


def cli(*args, check=True):
    import subprocess
    import sys
    return subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / "scripts/analyze_sampling.py"), *args],
        cwd=ROOT / "tests", check=check, capture_output=True, text=True)


def test_isolated_cli():
    import csv
    table = cli().stdout
    assert len(table.splitlines()) == 4 and "2.44%" in table and "20.72%" in table
    rows = json.loads(cli("--format", "json").stdout)
    assert [(r["regressions"], r["improvements"]) for r in rows] == [(169, 302), (127, 167)]
    output = cli("--all", "--sizes", "1", "1", "--format", "csv").stdout
    data = list(csv.DictReader(output.splitlines()))
    assert len(data) == 27 and all(r["sample_size"] == "1" for r in data)
    assert cli("--all", "--sizes", "501", check=False).returncode == 2
    assert cli("--sizes", "0", check=False).returncode == 2


def test_bad_data(tmp_path):
    import pytest
    from analyze_sampling import load_counts
    path = tmp_path / "counts.json"
    for change in ({"prompt": "private"}, {"population": 0}, {"improvements": True}):
        rows = json.loads(COUNTS.read_bytes())
        rows[0].update(change)
        path.write_text(json.dumps(rows))
        with pytest.raises((ValueError, TypeError)):
            load_counts(path)


def test_published_results():
    import csv
    import pytest
    published = (ROOT / "docs/sampling-results.csv").read_text(encoding="utf8")
    assert cli("--all", "--format", "csv").stdout == published
    rows = json.loads(cli("--all", "--format", "json").stdout)
    assert len(rows) == 126
    groups = {}
    for r, line in zip(rows, csv.DictReader(published.splitlines()), strict=True):
        assert line == {k: "" if v is None else str(v) for k, v in r.items()}
        key = (r["model"], r["task"], r["before"], r["after"], r["population"])
        groups.setdefault(key, set()).add(r["sample_size"])
        up, down, tie = r["p_increase"], r["p_decrease"], r["p_tie"]
        assert min(up, down, tie, r["mean_abs_error"]) >= 0
        assert up + down + tie == pytest.approx(1, abs=1e-12)
        delta = r["full_delta"]
        assert r["p_reverse"] == (None if delta == 0 else down if delta > 0 else up)
        if r["sample_size"] == r["population"]:
            assert r["mean_abs_error"] == 0
            assert (up, down, tie) == (delta > 0, delta < 0, delta == 0)
    assert len(groups) == 27
    assert all(sizes == {50, 100, 200, 500, key[-1]} for key, sizes in groups.items())
