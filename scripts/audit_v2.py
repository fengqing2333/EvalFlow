"""Independent numerical verification from raw log likelihoods, no production scorer."""

import json, sys, math
from pathlib import Path
from scipy.stats import binomtest
import numpy as np


def audit(folder):
    def load(p):
        return json.loads(p.read_bytes())

    job = load(folder / "job.json")
    assert job["status"] == "complete" and job["mode"] == "formal"
    assert len({tuple(v) for v in job["runs"]}) == 27
    scores = []
    for k, condition in enumerate(job["runs"]):
        run = folder / str(k)
        plan = load(run / "plan.json")
        assert [plan[f] for f in ("model", "step", "task")] == condition
        items = plan["samples"]
        assert len({x["id"] for x in items}) == len(items)
        result = []
        for i in range(0, len(items), 50):
            rows = load(run / f"{i}.json")
            for row, ref in zip(rows, items[i : i + 50], strict=True):
                assert all(row[a] == v for a, v in ref.items())
                values = np.array([x[0] for x in row["raw"]])
                assert np.isfinite(values).all()
                pred = int(np.argmax(values))
                norm = int(np.argmax(values / np.array(list(map(len, row["choices"])))))
                assert (pred, norm) == (row["prediction"], row["norm_prediction"])
                assert row["acc"] == row["correct"] == int(pred == row["gold"])
                assert (
                    row["acc_norm"] == row["norm_correct"] == int(norm == row["gold"])
                )
                result.append([row["correct"], row["norm_correct"], pred])
        scores.append((items, np.array(result)))
    assert sum(len(x) for _, x in scores) == 34794
    report = load(folder / "report.json")
    assert len(report) == 27
    main = []
    for i, d in enumerate(report):
        l, r = [(0, 2), (0, 1), (1, 2)][i % 3]
        assert (d["l"], d["r"]) == (i // 3 * 3 + l, i // 3 * 3 + r)
        left, x = scores[d["l"]]
        right, y = scores[d["r"]]
        assert left == right and len(x) == d["n"]
        a, b, c, e = counts = [
            int(((x[:, 0] == p) & (y[:, 0] == q)).sum()) for p in (1, 0) for q in (1, 0)
        ]
        assert counts == [d[k] for k in "ABCD"]
        assert d["delta"] == float(np.mean(y[:, 0] - x[:, 0]))
        assert d["norm_delta"] == float(np.mean(y[:, 1] - x[:, 1]))
        assert d["wrong_changed"] == int(
            ((x[:, 0] == 0) & (y[:, 0] == 0) & (x[:, 2] != y[:, 2])).sum()
        )
        p = binomtest(c, b + c).pvalue if b + c else 1
        assert math.isclose(p, d["p"])
        draws = np.random.default_rng(42).multinomial(
            len(x), np.array(counts) / len(x), 10000
        )
        assert np.allclose(
            np.percentile((draws[:, 2] - draws[:, 1]) / len(x), [2.5, 97.5]), d["ci"]
        )
        if i % 3 == 0:
            main.append((p, i))
        else:
            assert "holm" not in d
    previous = 0
    for k, (p, i) in enumerate(sorted(main)):
        previous = max(previous, min(1, p * (9 - k)))
        d = report[i]
        assert math.isclose(previous, d["holm"])
        assert (d["label"] == "退化告警") == bool(
            d["delta"] <= -0.01 and d["ci"][1] < 0 and previous < 0.05
        )
    print("Verified 34794 predictions, 9 primary and 18 exploratory comparisons")


if __name__ == "__main__":
    audit(Path("runs/v2") / sys.argv[1])
