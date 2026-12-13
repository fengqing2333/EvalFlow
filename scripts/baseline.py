"""Read-only historical acceptance check."""

from evalflow.core import ROOT, load, checksum, save, check
from evalflow.analysis import compare, adjust
from pathlib import Path

target = Path("artifacts/v2/baseline.json")
matrix = Path("artifacts/matrix/full.json")
groups = load(matrix)["experiments"]
files = {str(matrix): checksum(matrix)}
reports = []
for g in groups:
    for rid in g["ids"]:
        for p in (ROOT / rid).rglob("*.json"):
            files[str(p)] = checksum(p)
    reports.append(compare(*g["pairs"][0]))
adjust(reports)
check(
    sum(x["n"] for x in reports) * 3 == 20196
    and (reports[0]["B"], reports[0]["C"]) == (169, 302),
    "Regression",
)
if target.exists():
    check(load(target) == files, "Historical files changed")
else:
    save(target, files)
print(len(files), "files OK")
