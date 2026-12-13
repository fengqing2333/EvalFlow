"""Local-only v3 routes. All filesystem identities come from validated plans."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse
from filelock import FileLock
from pydantic import BaseModel, ConfigDict

from . import experiments as exp
from . import jobs as q
from .core import check, checksum, digest, load, save
from .diagnosis import control_summary, overview, traces

router = APIRouter(prefix="/api/v1")


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Data(Input):
    text: str


class Freeze(Data):
    version: str
    name: str


@router.get("/datasets")
def datasets():
    return [
        {k: d[k] for k in ("name", "size", "version")}
        for d in (
            exp.dataset(path.stem)
            for path in sorted((q.out / "datasets").glob("*.json"))
        )
    ]


@router.post("/datasets/validate")
def validate(data: Data):
    result = exp.validate(data.text)
    result["rows"] = result["rows"][:10]
    return result


@router.post("/datasets/freeze")
def freeze(data: Freeze):
    d = exp.freeze_dataset(data.name, data.text, data.version)
    return dict(version=d["version"], size=d["size"])


class Experiment(Input):
    model: str
    task: str
    stages: list[str]
    size: int
    seed: int = 42
    shard: int = 50
    dtype: str = "float16"
    key: str


class Submission(Experiment):
    preview: str


@router.post("/experiments/preview")
def preview(data: Experiment):
    from .server import ready

    plan = exp.design(**data.model_dump(exclude={"key", "preview"}))
    missing = [s for s in data.stages if not ready(data.model, s)]
    if data.task in q.tasks:
        # Check formal data files without requiring unrelated model families.
        from .core import HELLA
        from .registry import CACHE, base, extra

        file = {
            "arc_easy": (base["dataset_revision"], "test"),
            "hellaswag": (HELLA, "validation"),
            "openbookqa": (extra["dataset_revision"], "test"),
        }[data.task]
        if not (CACHE / file[0] / (file[1] + "-00000-of-00001.parquet")).is_file():
            missing.append(data.task)
    from .registry import SPECS, tokenizer_path

    tok = tokenizer_path(data.model)
    if tok and not (tok / "tokenizer.json").is_file():
        missing.append(
            SPECS[SPECS[data.model]["tokenizer"]["model"]]["name"] + " tokenizer"
        )
    return dict(**plan, preview=digest(plan), missing=missing)


@router.post("/experiments")
def create(data: Submission):
    p = preview(data)
    check(
        data.preview == p["preview"] and not p["missing"],
        "Preview changed or missing resources",
    )
    return exp.submit(p, data.key)


def review_file(j, start):
    return q.out / "reviews" / j["id"] / f"{start}.json"


def reviewed(j, start):
    path = review_file(j, start)
    return load(path) if path.exists() else []


@router.get("/jobs/{id}/trajectories")
def trajectories(
    id: str,
    start: int = 0,
    code: str = "",
    flag: str = "",
    category: str = "",
    page: int = 0,
    saved: bool = False,
    sample: str = "",
):
    j = q.lookup(id)
    records = traces(j, start)
    check(page >= 0, "Invalid page")
    chosen = reviewed(j, start)
    filtered = [
        r
        for r in records
        if (not code or r["code"] == code)
        and (not flag or flag in r["flags"])
        and (not category or category == r["category"])
        and (not saved or r["id"] in chosen)
        and (not sample or r["id"] == sample)
    ]
    rows = filtered[page * 10 : page * 10 + 10]
    task = j["runs"][start][2]
    if task not in q.tasks:
        annotations = {r["id"]: r for r in exp.dataset(task)["rows"]}
        for r in rows:
            r["annotation"] = annotations[r["id"]]
    return dict(**overview(records), reviews=chosen, total=len(filtered), rows=rows)


class Review(Input):
    start: int
    sample: str
    selected: bool


@router.post("/jobs/{id}/reviews")
def review(id: str, data: Review):
    j = q.lookup(id)
    ids = [r["id"] for r in traces(j, data.start)]
    check(data.sample in ids, "Unknown sample")
    path = review_file(j, data.start)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_suffix(".lock")):
        selected = set(reviewed(j, data.start))
        (selected.add if data.selected else selected.discard)(data.sample)
        rows = [i for i in ids if i in selected]
        save(path, rows)
    return rows


class Control(Input):
    key: str
    start: int = 0
    kind: str
    samples: list[str]


@router.post("/jobs/{id}/controls")
def control(id: str, data: Control):
    j = q.lookup(id)
    start = data.start
    check(
        j["status"] == "complete"
        and start >= 0
        and start % 3 == 0
        and start < len(j["runs"]) - 1,
        "Invalid condition",
    )
    group = j["runs"][start : start + 3]
    if len(group) == 3:
        traces(j, start)
    else:
        from .results import pair

        pair(j, start, start + 1)
    m, _, task = group[0]
    p, rows = q.collect(q.folder(j) / str(start))
    check(not p["pilot"], "Trial dataset cannot be used for this control")
    subset = set(data.samples)
    parent_indices = j["indices"] or list(range(len(rows)))
    indices = [parent_indices[i] for i, r in enumerate(rows) if r["id"] in subset]
    check(len(indices) == len(subset) == len(data.samples) > 0, "Invalid selection")
    check(data.kind in ("baseline", "precision", "repeat"), "Invalid control")
    if data.kind != "baseline":
        check(
            "config" in j and p["protocol"].get("experiment") == exp.fingerprint(),
            "协议不同，请先建立 v3 基线",
        )
        if data.kind == "precision":
            check(
                "float32" in exp.registry.SPECS[m]["dtypes"]
                and p["protocol"]["dtype"] == "float16",
                "Expected FP16 run of a float32-capable model",
            )
    plan = exp.design(
        m,
        task,
        [g[1] for g in group],
        len(indices),
        p["protocol"].get("seed", 42),
        p["protocol"]["shard"],
        "float32"
        if data.kind == "precision"
        else "float16"
        if data.kind == "baseline"
        else p["protocol"]["dtype"],
        indices,
    )
    return exp.submit(plan, data.key, data.kind, id)


@router.get("/jobs/{id}/controls")
def controls(id: str):
    j = q.lookup(id)
    check(j["status"] == "complete", "Incomplete")
    return control_summary(j)


@router.get("/archive/v1")
def archive():
    return FileResponse(Path("docs/report.html"))


@router.get("/exports")
def exports():
    path = q.out / "public/index.html"
    receipt = path.with_name("receipt.json")
    return dict(
        ready=path.is_file()
        and receipt.is_file()
        and checksum(path) == load(receipt)["sha256"]
    )


@router.get("/public")
def public():
    path = q.out / "public/index.html"
    receipt = path.with_name("receipt.json")
    check(
        path.is_file()
        and receipt.is_file()
        and checksum(path) == load(receipt)["sha256"],
        "No validated report",
    )
    return FileResponse(path, filename="EvalFlow-v3.0.0-Report.html")


@router.get("/jobs/{id}/evidence")
def evidence(id: str):
    from .results import summarize

    j = q.lookup(id)
    check(j["status"] == "complete", "Incomplete")
    stats = summarize(j)
    stored = load(q.folder(j) / "report.json")
    check(
        [{k: v for k, v in r.items() if k != "controls"} for r in stats]
        == [{k: v for k, v in r.items() if k != "controls"} for r in stored],
        "Report mismatch",
    )
    data = dict(
        local_only=True,
        id=id,
        mode=j["mode"],
        parent=j.get("parent"),
        runs=j["runs"],
        comparisons=stats,
        conditions=[],
    )
    for k in range(len(j["runs"])):
        path = q.folder(j) / str(k)
        plan, rows = q.collect(path)
        data["conditions"].append(
            dict(plan=plan, model=load(path / "model.json"), rows=rows)
        )
    if len(j["runs"]) % 3 == 0:
        data["trajectories"] = [
            dict(start=k, summary=overview(traces(j, k)), reviews=reviewed(j, k))
            for k in range(0, len(j["runs"]), 3)
        ]
    if j["mode"] in ("precision", "repeat"):
        data["controls"] = control_summary(j)
    return JSONResponse(
        data, headers={"Content-Disposition": f'attachment; filename="local-{id}.json"'}
    )
