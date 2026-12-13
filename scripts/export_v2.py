"""Generate an audited single-file demo from aggregate statistics only."""

import json, sys, subprocess, os
from pathlib import Path
from evalflow.core import check, load, encode
from evalflow.registry import root, out, models, tasks
from evalflow.results import summarize


def public(rows):
    fields = "A B C D n delta flip before after ci before_ci after_ci p wrong_changed norm_delta slices l r model task a b label holm".split()
    result = []
    for r in rows:
        check(set(r) <= set(fields), "Unknown public field")
        check(
            r["model"] in models
            and r["task"] in tasks
            and r["a"] in models[r["model"]]
            and r["b"] in models[r["model"]],
            "Unknown condition",
        )
        check(
            r["label"] in ["探索对照", "退化告警", "下降待观察", "未见整体下降"],
            "Invalid label",
        )

        def numeric(x):
            return (
                type(x) in (int, float) or isinstance(x, list) and all(map(numeric, x))
            )

        check(
            all(
                numeric(v)
                for k, v in r.items()
                if k not in ("a", "b", "task", "model", "label", "slices")
            ),
            "Private data",
        )
        for s in r["slices"]:
            check(
                set(s) == {"name", "n", "B", "C", "delta"}
                and s["name"]
                in ["归一化稳定", "归一化翻转"]
                + [f"{a} Q{i}" for a in ("分差", "题干", "选项") for i in range(1, 5)]
                and all(v is None or numeric(v) for k, v in s.items() if k != "name"),
                "Invalid slice",
            )
        result.append(r)
    return result


def demo():
    examples = []
    for i, q in enumerate(load("src/evalflow/demo.json")["questions"]):

        def row(correct):
            pred = (q["gold"] + int(not correct)) % len(q["options"])
            return dict(
                id=f"demo-{i + 1}",
                prompt=q["prompt"],
                choices=q["options"],
                gold=q["gold"],
                prediction=pred,
                raw=[
                    [-1 if j == pred else -3 - j / 10] for j in range(len(q["options"]))
                ],
            )

        examples.append(
            dict(group="ABCD"[i % 4], left=row(i % 4 < 2), right=row(i % 2 == 0))
        )
    return examples


def fixture():
    from evalflow.results import describe

    rows = demo()

    def sample(r):
        return dict(
            r,
            correct=int(r["gold"] == r["prediction"]),
            norm_correct=int(r["gold"] == r["prediction"]),
            norm_prediction=r["prediction"],
        )

    report = [
        dict(
            describe(*[[sample(x[k]) for x in rows] for k in ("left", "right")])[0],
            model="410m",
            task="arc_easy",
            a="step10000",
            b="step143000",
            l=0,
            r=1,
            label="探索对照",
        )
    ]
    return report


if __name__ == "__main__":
    if sys.argv[1] == "--fixture":
        report = fixture()
    else:
        from evalflow import jobs as q
        j = q.lookup(sys.argv[1])
        path = q.folder(j)
        check(j["status"] == "complete" and j["mode"] == "formal", "Formal only")
        report = summarize(j)
        check(load(path / "report.json") == report, "Changed statistics")
    payload = (
        encode(dict(report=public(json.loads(encode(report))), demo=demo()))
        .decode()
        .replace("<", "\\u003c")
    )
    subprocess.run(
        [
            "npm.cmd" if os.name == "nt" else "npm",
            "exec",
            "--",
            "vite",
            "build",
            "--mode",
            "offline",
            *(["--outDir","../artifacts/v3/fixture-v2"] if sys.argv[1] == "--fixture" else []),
        ],
        cwd="web",
        check=True,
    )
    target = out / "public/index.html"
    if sys.argv[1] == "--fixture":
        target=Path("artifacts/v3/fixture-v2/index.html")
    html = target.read_text(encoding="utf8")
    html = html.replace(
        '<html lang="zh-CN">',
        '<html lang="zh-CN"><script id="payload" type="application/json">'
        + payload
        + "</script>",
    )
    check('id="payload"' in html and "sourceMappingURL=" not in html, "Invalid bundle")
    target.write_text(html, encoding="utf8")
    if sys.argv[1] != "--fixture":
        from evalflow.core import save, checksum

        save(target.parent / "receipt.json", [j["id"], checksum(target)])
