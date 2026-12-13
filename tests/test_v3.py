import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from filelock import FileLock

from evalflow import experiments as exp
from evalflow import jobs as q
from evalflow import supervisor as sup
from evalflow.core import load, save
from evalflow.diagnosis import CODES, overview, traces
from evalflow.server import app


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "out", tmp_path / "artifacts/v3")
    monkeypatch.setattr(q, "root", tmp_path / "runs/v3")
    monkeypatch.setattr(q, "gpu", tmp_path / "runs/gpu.lock")
    q.root.mkdir(parents=True)
    q.out.mkdir(parents=True)
    return dict(
        id="a",
        question="Which?",
        options=["x", "y"],
        answer=1,
        source="demo",
        license="original",
        review_status="approved",
        category="example",
        explanation="y",
    )


@pytest.mark.parametrize(
    "patch",
    [
        {"answer": True},
        {"answer": 2},
        {"answer": -1},
        {"review_status": "draft"},
        {"options": ["yes", "YES"]},
        {"question": " "},
        {"id": ""},
        {"question": "A" * 2048},
        {"source": None},
        {"options": [1, 2]},
    ],
)
def test_invalid(local, patch):
    text = json.dumps(dict(local, **patch))
    r = exp.validate(text)
    assert r["errors"][0]["line"] == 1
    with pytest.raises(ValueError):
        exp.freeze_dataset("bad", text, r["version"])


def test_freezing(local):
    text = json.dumps(local)
    for r in [dict(local, id="b", answer=0), dict(local, question="new")]:
        assert exp.validate(text + "\n" + json.dumps(r))["errors"][0]["line"] == 2
    v = exp.validate(text)["version"]
    with pytest.raises(ValueError):
        exp.freeze_dataset("bad", text, "old")
    exp.freeze_dataset("ok", text, v)
    assert exp.dataset(v)["size"] == 1
    with pytest.raises(ValueError):
        exp.dataset("../bad")
    path = q.out / "datasets" / (v + ".json")
    save(path, dict(load(path), rows=[]))
    with pytest.raises(ValueError):
        exp.dataset(v)


def test_plans(local):
    stages = list(q.models["410m"])
    plan = exp.design("410m", "openbookqa", stages, 22)
    assert plan["total"] == 66 and plan["indices"] == sorted(plan["indices"])
    assert exp.submit(plan, "once") == exp.submit(plan, "once")
    with pytest.raises(ValueError):
        exp.submit(exp.design("410m", "openbookqa", stages, 22, 43), "once")
    with pytest.raises(ValueError):
        exp.design("410m", "arc_easy", stages[::-1], 22)
    with pytest.raises(ValueError):
        exp.design("2.8b", "arc_easy", stages, 22, dtype="float32")
    with pytest.raises(ValueError):
        exp.design("410m", "openbookqa", stages, 501)


def test_routes(local, monkeypatch):
    async def check_api():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost/api/v1/"
        ) as c:
            c.headers["x-token"] = (await c.get("catalog")).json()["token"]
            assert (await c.get("health")).json()["api"]
            data = dict(text=json.dumps(local))
            data["version"] = (await c.post("datasets/validate", json=data)).json()[
                "version"
            ]
            assert (
                await c.post("datasets/freeze", json=dict(name="demo", **data))
            ).is_success
            assert (await c.get("datasets")).json()[0]["size"] == 1
            cfg = dict(
                key="k",
                model="410m",
                task=data["version"],
                stages=list(q.models["410m"]),
                size=1,
            )
            preview = (await c.post("experiments/preview", json=cfg)).json()
            assert preview["total"] == 3
            assert (
                await c.post("experiments", json=dict(cfg, preview="stale"))
            ).status_code == 400
            if not preview["missing"]:
                assert (
                    await c.post(
                        "experiments", json=dict(cfg, preview=preview["preview"])
                    )
                ).json()["total"] == 3
            assert (await c.post("jobs/foo/reviews", json={})).status_code == 422

    asyncio.run(check_api())


def test_patterns(monkeypatch):
    groups = [
        [
            dict(
                id=str(i),
                prompt="q",
                choices=["a", "b"],
                gold=1,
                correct=int(code[k]),
                prediction=int(code[k]),
                norm_prediction=1,
                raw=[[-1], [-1]],
            )
            for i, code in enumerate(CODES)
        ]
        for k in range(3)
    ]
    monkeypatch.setattr(
        "evalflow.diagnosis.pair", lambda j, l, r: (groups[l], groups[r])
    )
    j = dict(status="complete", runs=[1, 2, 3])
    r = traces(j, 0)
    assert overview(r)["counts"] == dict.fromkeys(CODES, 1)
    assert all("并列" in row["flags"] for row in r)
    groups[1][2]["choices"] = ["b", "a"]
    with pytest.raises(ValueError):
        traces(j, 0)


def test_expired(local):
    q.submit("job", q.spec("410m", "arc_easy", "step10000", "step143000"))
    a = q.claim()
    with q.db() as c:
        q.put(c, dict(a, lease=0))
    b = q.claim(recover=True)
    assert b["id"] == a["id"] and b["attempt"] == 2
    with pytest.raises(ValueError):
        q.update(a, done=90)
    with q.db() as c:
        q.put(c, dict(b, lease=0))
    assert q.claim(recover=True) is None
    assert q.lookup(a["id"])["status"] == "interrupted"


def test_backoff(local, monkeypatch):
    m = sup.Monitor(q.out, q.gpu)

    def fail(_):
        raise OSError("launch")

    monkeypatch.setattr(sup, "launch", fail)
    for i in range(4):
        m.next_try = 0
        with pytest.raises(OSError):
            m.tick()
        m.tick()
    m.next_try = 0
    m.tick()
    assert m.status()["phase"] == "offline"
    with FileLock(q.out.parent / "worker.lock"):
        assert m.status()["phase"] == "unresponsive"


def until(fn, timeout=30):
    limit = time.time() + timeout
    while time.time() < limit:
        if fn():
            return
        time.sleep(0.1)
    raise AssertionError("Timed out waiting for " + repr(fn))


def test_process(local, monkeypatch):
    # A real child and real SQLite/locks. Only the inference backend is synthetic.
    script = """
import sys,os,types
from pathlib import Path
from evalflow import jobs as q, results
from evalflow.core import digest
os.chdir(sys.argv[1])
sys.modules["torch"]=types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda:None,max_memory_allocated=lambda:1))
def freeze(m,s,t,pilot,indices):
    rows=[dict(id=str(i),gold=1,choices=["x","y"],prompt="q") for i in range(10)]
    return dict(model=m,step=s,task=t,pilot=True,revision=s,weights=s,template="a",samples=rows,manifest=digest(rows),protocol=dict(shard=2)),None
q.freeze=freeze
q.model_for=lambda p:(None,dict(tokenizer="tok",tensor=p["step"],device="cpu"))
def infer(task,model,rows):
    if Path("crash").exists() and rows[0]["id"]=="2":
        Path("crash").unlink()
        os._exit(42)
    with open("calls","a") as f:f.write(rows[0]["id"])
    return [dict(r,prediction=1,norm_prediction=1,correct=1,norm_correct=1,acc=1,acc_norm=1,raw=[[-2],[-1]]) for r in rows]
q.infer=infer
import threading,time
def close_window():
    while not Path("exit").exists():time.sleep(.05)
    Path("exit").unlink()
    if os.name=="nt" and not Path("closed").exists():
        import ctypes
        hwnd=ctypes.windll.kernel32.GetConsoleWindow()
        assert hwnd and ctypes.windll.user32.PostMessageW(hwnd,0x0010,0,0)
        Path("closed").touch()
        time.sleep(4)
    os._exit(20)
threading.Thread(target=close_window,daemon=True).start()
q.work()
"""
    children = []
    base = q.out.parent.parent

    # Keep production lock paths relative to the isolated child directory.
    def spawn(_):
        startup = None
        if os.name == "nt":
            startup = subprocess.STARTUPINFO()
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow = subprocess.SW_HIDE
        proc = subprocess.Popen(
            [sys.executable, "-c", script, str(base)],
            env=dict(os.environ, PYTHONPATH=str(Path("src").resolve())),
            startupinfo=startup,
            creationflags=subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0,
        )
        children.append(proc)
        return proc

    monkeypatch.setattr(sup, "launch", spawn)
    m = sup.Monitor(q.out, q.gpu)
    try:
        with FileLock(q.gpu):
            m.tick()
            until(lambda: m.status()["phase"] == "waiting_gpu")
            sup.Monitor(q.out, q.gpu).tick()
            assert len(children) == 1
        until(lambda: m.status()["phase"] == "idle")
        (base / "exit").touch()
        code = children[0].wait(timeout=12)
        if os.name == "nt":
            assert code != 20
        until(lambda: not m.status()["worker_locked"])
        j = q.submit("req", q.spec("410m", "arc_easy", "step10000", "step143000"))
        m.next_try = 0
        m.tick()
        until(lambda: q.lookup(j["id"])["status"] == "complete")
        assert q.lookup(j["id"])["done"] == 20 and len(children) == 2
        (base / "crash").touch()
        j = q.submit("new", j["runs"])
        assert children[1].wait(timeout=30) == 42
        with q.db() as c:
            q.put(c, dict(q.read(c, j["id"]), lease=0))
        m.next_try = 0
        m.tick()
        until(lambda: q.lookup(j["id"])["status"] == "complete")
        assert q.lookup(j["id"])["attempt"] == 2
        assert (base / "calls").read_text() == "02468" * 4
    finally:
        for child in children:
            if child.poll() is None:
                (base / "exit").touch()
            child.wait(timeout=10)
