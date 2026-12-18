"""Validated aggregate-only report and local release candidate."""

import json
import os
import subprocess
import sys
from pathlib import Path
from shutil import copyfile

from audit_v3 import verify
from export_v2 import demo, fixture, public

from evalflow import contracts
from evalflow import jobs as q
from evalflow.core import check, checksum, encode, load, save
from evalflow.diagnosis import control_summary, overview, traces
from evalflow.results import summarize

# Category names of the frozen GeoBench item set (contracts is the single
# source; the auditor and the generator check the same study).
GEO = set(contracts.GEO_CATEGORY_NAMES)


def summary(j, k):
    info = overview(traces(j, k))
    m, _, t = j["runs"][k]
    check(m in q.models, "Unknown model")
    check(
        all(
            c["name"] in (GEO if t not in q.tasks else {""}) for c in info["categories"]
        ),
        "Private label",
    )
    return dict(
        title=m + " / " + (t if t in q.tasks else "GeoBench · 24 题 · 探索"),
        summary=info,
    )


def payload(id):
    if id == "--fixture":
        return dict(
            report=fixture(),
            demo=demo(),
            research=[
                dict(
                    title="Synthetic",
                    summary=dict(
                        counts={format(k, "03b"): 1 for k in range(8)},
                        categories=[dict(name="", n=8, correct=[4, 4, 4])],
                    ),
                )
            ],
        )
    verify(id)
    matrix = q.lookup(id)
    original = load(q.folder(matrix) / "report.json")
    check(original == summarize(matrix), "Statistics changed")
    research = [summary(matrix, k) for k in range(0, len(matrix["runs"]), 3)]
    for jid in load(q.out / "geo.json"):
        research.append(summary(q.lookup(jid), 0))
    stats = control_summary(q.lookup(load(q.out / "precision.json")[1]))
    precision = []
    for s in stats:
        check(s["step"] in q.models["410m"], "Unknown step")
        fields = {
            k: s[k]
            for k in (
                "n",
                "B",
                "C",
                "delta",
                "changed",
                "norm_changed",
                "max_error",
                "ties",
                "seconds",
                "peak",
            )
        }
        check(
            all(
                type(v) in (int, float)
                for value in fields.values()
                for v in (value if isinstance(value, list) else [value])
            ),
            "Private metric",
        )
        precision.append(dict(step=s["step"], **fields))
    return dict(
        report=public(json.loads(encode(original))),
        demo=demo(),
        research=research,
        precision=precision,
    )


def build(id):
    data = payload(id)
    content = encode(data).decode().replace("<", "\\u003c")
    subprocess.run(
        [
            "npm.cmd" if os.name == "nt" else "npm",
            "exec",
            "--",
            "vite",
            "build",
            "--mode",
            "public",
            *(["--outDir","../artifacts/v3/fixture-v3"] if id == "--fixture" else []),
        ],
        cwd="web",
        check=True,
    )
    target = q.out / "public/index.html"
    if id == "--fixture":
        target=Path("artifacts/v3/fixture-v3/index.html")
    html = target.read_text(encoding="utf8").replace(
        '<html lang="zh-CN">',
        '<html lang="zh-CN"><script id="payload" type="application/json">'
        + content
        + "</script>",
    )
    check(
        html.count('id="payload"') == 1 and "sourceMappingURL=" not in html,
        "Invalid report",
    )
    target.write_text(html, encoding="utf8")
    if id == "--fixture":
        return
    save(target.with_name("receipt.json"), dict(sha256=checksum(target)))
    print("Verified report", target, checksum(target))


def package():
    report = q.out / "public/index.html"
    check(
        checksum(report) == load(report.with_name("receipt.json"))["sha256"],
        "Export mismatch",
    )
    release = Path("artifacts/release/v3.0.0")
    release.mkdir(parents=True, exist_ok=True)
    files = [
        release / ("EvalFlow-v3.0.0-" + name)
        for name in ("Report.html", "Validation.md")
    ]
    copyfile(report, files[0])
    copyfile("docs/validation-v3.md", files[1])
    (release / "SHA256SUMS").write_text(
        "".join(checksum(f) + "  " + f.name + "\n" for f in files), encoding="utf8"
    )


if __name__ == "__main__":
    if sys.argv[1] == "--package":
        package()
    else:
        build(sys.argv[1])
