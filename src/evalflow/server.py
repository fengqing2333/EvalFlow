import asyncio
import secrets
import threading
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from . import jobs as q
from .core import HELLA, load
from .registry import (
    CACHE,
    SPECS,
    base,
    extra,
    files,
    models,
    resources,
    size_check,
    tasks,
    tokenizer_path,
)
from .results import describe, gap, pair
from .supervisor import Monitor


@asynccontextmanager
async def lifespan(app):
    if not getattr(app.state, "supervise", False):
        yield
        return
    stop = threading.Event()
    app.state.monitor = Monitor(q.out, q.gpu)
    thread = threading.Thread(target=app.state.monitor.run, args=(stop,), daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
token = secrets.token_urlsafe()
api = "/api/v1"


@app.middleware("http")
async def local(req: Request, call_next):
    host = req.headers.get("host", "")
    if (
        host.split(":")[0] not in ("127.0.0.1", "localhost")
        or req.headers.get("origin", "http://" + host) != "http://" + host
    ):
        return JSONResponse({"detail": "Invalid origin"}, 403)
    if req.method != "GET" and not secrets.compare_digest(
        req.headers.get("x-token", ""), token
    ):
        return JSONResponse({"detail": "Invalid token"}, 403)
    return await call_next(req)


@app.exception_handler(ValueError)
async def invalid(req, err):
    return JSONResponse({"detail": str(err)}, 400)


def job(id):
    return q.lookup(id)


def ready(m, s):
    try:
        p, w = resources(m, s)
        ok = bool(w) and all((p / f).is_file() for f in [*files, *w])
        limit = size_check(m)
        if ok and limit:
            ok = (p / limit[0]).stat().st_size == limit[1]
        return ok
    except (ValueError, KeyError, OSError):
        return False


@app.get(api + "/health")
def health():
    monitor = getattr(app.state, "monitor", None) or Monitor(q.out, q.gpu)
    return monitor.status()


@app.get(api + "/catalog")
def catalog():
    return dict(
        token=token,
        models={m: list(stages) for m, stages in models.items()},
        dtypes={m: list(SPECS[m]["dtypes"]) for m in models},
        names={m: SPECS[m]["name"] for m in models},
        tasks=tasks,
        missing=[m + "/" + s for m in models for s in models[m] if not ready(m, s)],
    )


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    m: str
    t: str
    a: str
    b: str
    formal: bool = False
    key: str


@app.post(api + "/jobs/preview")
def preview(cfg: Config):
    runs = q.spec(cfg.m, cfg.t, cfg.a, cfg.b, cfg.formal)
    missing = sorted({m + "/" + s for m, s, t in runs if not ready(m, s)})
    for t, path in {
        "arc_easy": CACHE / base["dataset_revision"] / "test-00000-of-00001.parquet",
        "hellaswag": CACHE / HELLA / "validation-00000-of-00001.parquet",
    }.items():
        if any(v[2] == t for v in runs) and not path.is_file():
            missing.append(t)
    for m in sorted({v[0] for v in runs}):
        tok = tokenizer_path(m)
        if tok and not (tok / "tokenizer.json").is_file():
            missing.append(SPECS[SPECS[m]["tokenizer"]["model"]]["name"] + " tokenizer")
    if (
        any(t == "openbookqa" for _, _, t in runs)
        and not (
            CACHE
            / extra["dataset_revision"]
            / (
                "test-00000-of-00001.parquet"
                if cfg.formal
                else "validation-00000-of-00001.parquet"
            )
        ).exists()
    ):
        missing.append("OpenBookQA")
    return dict(
        runs=runs,
        total=sum(tasks[t] if cfg.formal else 10 for m, s, t in runs),
        missing=missing,
    )


@app.post(api + "/jobs")
def create(cfg: Config):
    p = preview(cfg)
    if p["missing"]:
        raise ValueError("Missing resources")
    return q.submit(cfg.key, p["runs"], "formal" if cfg.formal else "pilot")


app.get(api + "/jobs")(q.listing)
app.get(api + "/jobs/{id}")(job)


@app.get(api + "/jobs/{id}/events")
def events(id: str, request: Request):
    job(id)

    async def stream(seq):
        while True:
            with q.db() as c:
                rows = c.execute(
                    "select seq,data from events where id=? and seq>? order by seq limit 100",
                    (id, seq),
                ).fetchall()
            for seq, data in rows:
                yield f"id: {seq}\ndata: {data}\n\n"
            if not rows:
                yield ": ping\n\n"
            await asyncio.sleep(1)

    return StreamingResponse(
        stream(int(request.headers.get("last-event-id", 0))),
        media_type="text/event-stream",
    )


@app.get(api + "/jobs/{id}/report")
def report(id: str):
    j = job(id)
    if j["status"] != "complete":
        if j["mode"] != "formal":
            raise ValueError("Incomplete")
        return [
            partial(id, i, j["attempt"]) for i in range(0, j.get("current", 0) - 2, 3)
        ]
    rows = load(q.folder(j) / "report.json")
    if j["mode"] == "formal":
        from .registry import out

        path = out / "public/receipt.json"
        rows[0]["exported"] = path.is_file() and load(path)[0] == id
    if j["mode"] == "replay":
        parent = job(j["parent"])
        left, right = pair(j, 0, 1)
        deviations = []
        for k, records in enumerate((left, right)):
            original = parent["runs"].index(j["runs"][k])
            p, reference = q.collect(q.folder(parent) / str(original))
            new = load(q.folder(j) / str(k) / "plan.json")
            if any(
                new[key] != p[key]
                for key in ("protocol", "revision", "weights", "template", "files")
            ):
                raise ValueError("Replay protocol mismatch")
            matches = list(
                zip(records, [reference[i] for i in j["indices"]], strict=True)
            )
            if any(a["id"] != b["id"] for a, b in matches):
                raise ValueError("Replay ID mismatch")
            deviations.append(
                dict(
                    max_error=max(
                        abs(x[0] - y[0])
                        for a, b in matches
                        for x, y in zip(a["raw"], b["raw"], strict=True)
                    ),
                    changed=sum(
                        any(a[v] != b[v] for v in ("prediction", "norm_prediction"))
                        for a, b in matches
                    ),
                )
            )
        rows[0]["replay"] = deviations
    return rows


@lru_cache(maxsize=64)
def partial(id, i, attempt):
    j = job(id)
    m, a, t = j["runs"][i]
    b = j["runs"][i + 2][1]
    stats = describe(*pair(j, i, i + 2))[0]
    return dict(
        stats, l=i, r=i + 2, model=m, task=t, a=a, b=b, label="初步统计 · 待校正"
    )


@app.get(api + "/jobs/{id}/export")
def export(id: str):
    import hashlib

    from fastapi.responses import FileResponse

    from .registry import out

    file = out / "public/index.html"
    if job(id)["mode"] != "formal" or not (out / "public/receipt.json").exists():
        raise ValueError("No validated export")
    if load(out / "public/receipt.json") != [
        id,
        hashlib.sha256(file.read_bytes()).hexdigest(),
    ]:
        raise ValueError("Export not validated")
    return FileResponse(file, filename="EvalFlow-v2.html")


@app.get(api + "/jobs/{id}/samples")
def samples(id: str, index: int = 0, group: str = "", tag: str = "", page: int = 0):
    reports = report(id)
    if not 0 <= index < len(reports):
        raise ValueError("Invalid comparison")
    d = reports[index]
    if d.get("single"):
        raise ValueError("Single-model summary has no per-item pairing")
    x, y = pair(job(id), d["l"], d["r"])
    _, g, t = describe(x, y)
    rows = [
        dict(left=a, right=b, group=k)
        for a, b, k, tags in zip(x, y, g, t)
        if (not group or group == k) and (not tag or tag in tags)
    ]
    if page < 0:
        raise ValueError("Invalid page")
    j = job(id)
    provenance = []
    for k in (d["l"], d["r"]):
        folder = q.folder(j) / str(k)
        plan = load(folder / "plan.json")
        meta = load(folder / "model.json")
        provenance.append(
            dict(
                revision=plan["revision"],
                tokenizer=meta["tokenizer"],
                manifest=plan["manifest"],
                device=meta["device"],
                seconds=meta["seconds"],
            )
        )
    return dict(
        total=len(rows), rows=rows[page * 10 : page * 10 + 10], provenance=provenance
    )


from .routes import router

app.include_router(router)


@app.post(api + "/jobs/{id}/{action}")
def change(id: str, action: str, index: int = 0):
    if action not in ("replay", "stop", "resume"):
        raise ValueError("Invalid action")
    if action != "replay":
        return q.control(id, action)
    j = job(id)
    if j["mode"] != "formal" or j["status"] != "complete":
        raise ValueError("Formal runs only")
    reports = report(id)
    if not 0 <= index < len(reports):
        raise ValueError("Invalid comparison")
    d = reports[index]
    x, y = pair(j, d["l"], d["r"])
    _, g, _ = describe(x, y)
    ids = sorted(range(len(x)), key=lambda i: (g[i] != "B", gap(x[i])))[:5]
    ids += sorted(
        (i for i in range(len(x)) if i not in ids and g[i] in "AD"),
        key=lambda i: -gap(x[i]),
    )[:5]
    if j.get("legacy"):
        from .experiments import design, submit

        plan = design(
            d["model"], d["task"], [d["a"], d["b"]], len(ids), indices=sorted(ids)
        )
        return submit(plan, secrets.token_hex(), "baseline", id)
    return q.submit(
        secrets.token_hex(),
        [j["runs"][k] for k in (d["l"], d["r"])],
        "replay",
        id,
        sorted(ids),
    )


app.mount("/", StaticFiles(directory="web/dist", html=True, check_dir=False))
