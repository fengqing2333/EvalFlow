"""Durable local jobs. Only a single worker owns the execution lock."""

import sqlite3, time, uuid, threading, traceback
from pathlib import Path
from .supervisor import heartbeat
from contextlib import contextmanager
from filelock import FileLock
from .contracts import matrix_runs
from .registry import root as legacy, gpu, models, tasks, freeze, model_for
from .core import load, save, checksum, digest, check, encode
from .engine import infer, validate_rows


root = Path("runs/v3")
out = Path("artifacts/v3")


def folder(j):
    return (legacy if j.get("legacy") else root) / j["id"]


def history():
    if root != Path("runs/v3"):
        return []
    result = []
    for path in legacy.glob("*/job.json"):
        j = load(path)
        if path.parent.name == j["id"] and j["status"] == "complete":
            result.append(dict(j, legacy=True))
    return sorted(result, key=lambda j: j["created"], reverse=True)


def lookup(id):
    if (
        root == Path("runs/v3")
        and len(id) == 32
        and all(c in "0123456789abcdef" for c in id)
    ):
        path = legacy / id / "job.json"
        if path.is_file():
            j = load(path)
            check(j["id"] == id and j["status"] == "complete", "Incomplete archive")
            return dict(j, legacy=True)
    with db() as c:
        return read(c, id)


@contextmanager
def db():
    out.mkdir(exist_ok=True, parents=True)
    c = sqlite3.connect(out / "jobs.sqlite3", timeout=20)
    c.row_factory = sqlite3.Row
    try:
        c.execute("begin immediate")
        c.execute(
            "create table if not exists jobs(id text primary key, request text unique, data text)"
        )
        c.execute(
            "create table if not exists events(seq integer primary key, id text, data text)"
        )
        c.execute(
            "create table if not exists shards(id text, run int, n int, hash text, primary key(id,run,n))"
        )
        yield c
        c.commit()
    finally:
        c.close()


def put(c, j):
    s = encode(j).decode()
    c.execute(
        "insert into jobs values(?,?,?) on conflict(id) do update set data=excluded.data",
        (j["id"], j["request"], s),
    )
    c.execute("insert into events(id,data) values(?,?)", (j["id"], s))


def read(c, id):
    import json

    row = c.execute("select data from jobs where id=?", (id,)).fetchone()
    check(row, "Unknown job")
    return json.loads(row[0])


def listing():
    with db() as c:
        return [
            read(c, r[0]) for r in c.execute("select id from jobs order by rowid desc")
        ] + history()


def spec(m, t, a, b, formal=False):
    if formal:
        # The full matrix is the frozen v2 historical study (contracts):
        # three families with three stages each on three tasks. The
        # condition list is versioned code, shared with the CLI, the
        # protocol record and the auditors; registrations outside the
        # contract — single-stage final-release models included — never
        # join it, they run through the v3 experiment route instead.
        return matrix_runs()
    check(
        m in models
        and t in tasks
        and a in models[m]
        and b in models[m]
        and list(models[m]).index(a) < list(models[m]).index(b),
        "Invalid model, task or stage order",
    )
    return [[m, a, t], [m, b, t]]


def submit(key, runs, mode="pilot", parent=None, indices=None, config=None):
    check(0 < len(key) <= 100, "Invalid key")
    with db() as c:
        row = c.execute("select id from jobs where request=?", (key,)).fetchone()
        args = dict(runs=runs, mode=mode, parent=parent, indices=indices)
        if config is not None:
            args["config"] = config
        if row:
            j = read(c, row[0])
            check(all(j[k] == v for k, v in args.items()), "Request conflict")
            return j
        j = dict(
            id=uuid.uuid4().hex,
            request=key,
            status="queued",
            created=time.time(),
            attempt=0,
            history=[],
            done=0,
            total=sum(
                config["size"]
                if config
                else len(indices)
                if indices
                else 10
                if mode == "pilot"
                else tasks[t]
                for m, s, t in runs
            ),
            **args,
        )
        put(c, j)
        return j


def control(id, action):
    with db() as c:
        j = read(c, id)
        if action == "stop":
            check(j["status"] in ("running", "queued"), "Cannot stop")
            j.update(status="stopped" if j["status"] == "queued" else "stopping")
        else:
            check(
                action == "resume"
                and j["status"] in ("failed", "interrupted", "stopped"),
                "Cannot resume",
            )
            j.update(status="queued", error=None)
        put(c, j)
        return j


def claim(recover=False):
    with db() as c:
        for row in c.execute("select id from jobs order by rowid").fetchall():
            j = read(c, row[0])
            if (
                j["status"] in ("running", "validating", "stopping")
                and j["lease"] < time.time()
            ):
                stopping = j["status"] == "stopping"
                j["history"][-1].update(end=time.time(), status="interrupted")
                if recover and not stopping and not j.get("recovered"):
                    j.update(status="queued", recovered=True, phase="recovering")
                else:
                    j.update(status="stopped" if stopping else "interrupted")
                put(c, j)
            if j["status"] == "queued":
                j.update(
                    status="running",
                    attempt=j["attempt"] + 1,
                    lease=time.time() + 60,
                    done=0,
                )
                j["history"].append(dict(start=time.time()))
                put(c, j)
                return j


class Stop(Exception):
    pass


def update(j, **kw):
    with db() as c:
        current = read(c, j["id"])
        check(
            current["attempt"] == j["attempt"]
            and current["status"] in ("running", "stopping", "validating")
            and current["lease"] >= time.time(),
            "Expired worker",
        )
        if current["status"] == "stopping" and kw.get("status") != "stopped":
            raise Stop
        if "done" in kw:
            current["progress_at"] = time.time()
        current.update(kw, lease=time.time() + 60)
        if kw.get("status") in ("complete", "stopped", "failed"):
            current["history"][-1].update(end=time.time(), status=kw["status"])
        put(c, current)
        return current


def shard(folder, plan, i):
    return read_shard(folder, plan, i, digest(plan))


def read_shard(folder, plan, i, identity):
    """Rows of one validated shard. identity is digest(plan) for this plan."""
    size = plan["protocol"]["shard"]
    expected = plan["samples"][i : i + size]
    path = folder / f"{i}.json"
    receipt = load(folder / f"{i}.ok")
    check(receipt == [identity, checksum(path)], "Bad shard receipt")
    rows = load(path)
    validate_rows(expected, rows)
    check([r["id"] for r in expected] == [r["id"] for r in rows], "Order changed")
    return rows


def collect(folder):
    p = load(folder / "plan.json")
    check(digest(p["samples"]) == p["manifest"], "Manifest mismatch")
    # Hashing the whole plan costs more than checking one shard: once per run.
    identity = digest(p)
    rows = []
    for i in range(0, len(p["samples"]), p["protocol"]["shard"]):
        rows.extend(read_shard(folder, p, i, identity))
    return p, rows


def execute(j):
    import torch

    base = root / j["id"]
    save(base / "job.json", j)
    done = 0
    for k, (m, s, t) in enumerate(j["runs"]):
        folder = base / str(k)
        update(j, current=k, phase="checking")
        start = time.time()
        if "config" in j:
            from .experiments import prepare

            p, task = prepare(j, k)
        else:
            p, task = freeze(m, s, t, j["mode"] == "pilot", j["indices"])
        path = folder / "plan.json"
        if path.exists():
            check(load(path) == p, "Plan changed")
        else:
            save(path, p)
        update(j, phase="loading")
        model, state = model_for(p)
        update(j, phase="inference")
        state.update(load=time.time() - start, plan=digest(p))
        save(folder / "model.json", state)
        size = p["protocol"]["shard"]
        for i in range(0, len(p["samples"]), size):
            update(j)
            f = folder / f"{i}.json"
            try:
                rows = shard(folder, p, i)
            except (ValueError, OSError, KeyError, TypeError, IndexError):
                if f.exists():
                    f.replace(folder / f"{i}.{j['attempt']}.bad")
                rows = infer(task, model, p["samples"][i : i + size])
                update(j)
                save(f, rows)
                validate_rows(p["samples"][i : i + size], load(f))
                save(folder / f"{i}.ok", [digest(p), checksum(f)])
            done += len(rows)
            with db() as c:
                c.execute(
                    "insert or replace into shards values(?,?,?,?)",
                    (j["id"], k, i, checksum(f)),
                )
            update(j, done=done, peak=round(torch.cuda.max_memory_allocated() / 2**20))
        state["peak"] = round(torch.cuda.max_memory_allocated() / 2**20)
        del model
        torch.cuda.empty_cache()
        collect(folder)
        state.update(seconds=time.time() - start)
        save(folder / "model.json", state)
    update(j, status="validating", phase="validating")
    check(done == j["total"], "Coverage")
    from .results import summarize

    save(base / "report.json", summarize(j))
    save(base / "job.json", update(j, status="complete"))


def work(once=False):
    from .cli import offline

    offline(False)
    root.mkdir(exist_ok=True, parents=True)
    with FileLock(str(out.parent / "worker.lock"), timeout=0), heartbeat(out) as state:
        while True:
            state["phase"] = "waiting_gpu"
            with FileLock(str(gpu)):
                j = claim(recover=True)
                state["phase"] = "working" if j else "idle"
                if j:
                    end = threading.Event()

                    def beat(job, event):
                        while not event.wait(12):
                            try:
                                update(job)
                            except Stop:
                                return

                    thread = threading.Thread(target=beat, args=(j, end), daemon=True)
                    thread.start()
                    try:
                        execute(j)
                    except Stop:
                        update(j, status="stopped")
                    except Exception as exc:
                        traceback.print_exc()
                        update(j, status="failed", error=str(exc)[:300])
                    finally:
                        end.set()
                        thread.join()
            if once:
                return
            time.sleep(1)


def rebuild():
    with FileLock(str(out.parent / "worker.lock"), timeout=0), db() as c:
        for path in root.glob("*/job.json"):
            j = load(path)
            check(path.parent.name == j["id"], "Foreign job")
            if j["status"] != "complete":
                j["status"] = "interrupted"
            j["done"] = 0
            for k in range(len(j["runs"])):
                folder = path.parent / str(k)
                try:
                    p, rows = collect(folder)
                    j["done"] += len(rows)
                    for i in range(0, len(rows), p["protocol"]["shard"]):
                        c.execute(
                            "insert or replace into shards values(?,?,?,?)",
                            (j["id"], k, i, checksum(folder / f"{i}.json")),
                        )
                except (ValueError, OSError):
                    j["status"] = "interrupted"
            put(c, j)
