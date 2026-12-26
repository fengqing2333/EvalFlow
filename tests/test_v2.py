import asyncio
import pytest
from evalflow import jobs as q
from evalflow.results import alert, describe
from evalflow.server import app
import httpx


@pytest.mark.parametrize(
    "d,u,p,expected",
    [
        (-0.01, -1e-12, 0.049, True),
        (-0.0099999, -1, 0.049, False),
        (-0.01, 0, 0.049, False),
        (-0.01, -1, 0.05, False),
        (-1, -1, 0.049, True),
        (0, -1, 0.049, False),
    ],
)
def test_alert_boundaries(d, u, p, expected):
    assert alert(d, u, p) is expected


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "out", tmp_path / "data")
    monkeypatch.setattr(q, "root", tmp_path / "runs")


def test_queue(isolated):
    args = q.spec("410m", "arc_easy", "step10000", "step50000")
    j = q.submit("id", args)
    assert q.submit("id", args) == j
    with pytest.raises(ValueError):
        q.submit("id", args[::-1])
    old = q.claim()
    assert not q.claim()
    q.control(j["id"], "stop")
    with pytest.raises(q.Stop):
        q.update(old)
    q.update(old, status="stopped")
    q.control(j["id"], "resume")
    current = q.claim()
    with pytest.raises(ValueError):
        q.update(old, done=999)
    with q.db() as c:
        q.put(c, dict(current, lease=0))
    assert not q.claim()
    assert q.listing()[0]["status"] == "interrupted"
    with pytest.raises(ValueError):
        q.spec("410m", "arc_easy", "step50000", "step10000")


def test_api(isolated):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost"
        ) as c:
            path = "/api/v1/jobs"
            assert (await c.get(path, headers={"host": "outside"})).status_code == 403
            assert (await c.post(path)).status_code == 403
            token = (await c.get("/api/v1/catalog")).json()["token"]
            headers = {"x-token": token}
            assert (
                await c.post(path, headers=dict(headers, origin="https://outside"))
            ).status_code == 403
            cfg = dict(m="410m", a="step10000", b="step143000", t="unknown", key="abc")
            assert (await c.post(path, headers=headers, json=cfg)).status_code == 400

    asyncio.run(run())


def test_catalog_matches_specs_and_samples_guard(isolated):
    """Catalog exposes registry-declared dtypes/names; samples refuses single."""
    import asyncio

    from evalflow import jobs as q
    from evalflow import registry
    from evalflow.core import save

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost"
        ) as c:
            cat = (await c.get("/api/v1/catalog")).json()
            assert cat["dtypes"] == {
                m: list(registry.SPECS[m]["dtypes"]) for m in registry.models
            }
            assert cat["names"] == {
                m: registry.SPECS[m]["name"] for m in registry.models
            }
            jid = "f" * 32
            job = dict(
                id=jid,
                request="k",
                status="complete",
                created=0,
                attempt=1,
                history=[],
                done=10,
                total=10,
                runs=[["410m", "step143000", "arc_easy"]],
                mode="experiment",
            )
            with q.db() as conn:
                q.put(conn, job)
            folder = q.root / jid
            folder.mkdir(parents=True)
            save(
                folder / "report.json",
                [dict(single=True, l=0, r=0, model="410m", task="arc_easy",
                      a="step143000", b="step143000", n=10, correct=5,
                      acc=0.5, acc_norm=0.5, flips=10, label="单模型摘要")],
            )
            token = cat["token"]
            headers = {"x-token": token}
            rep = await c.get(f"/api/v1/jobs/{jid}/report", headers=headers)
            assert rep.is_success and rep.json()[0]["single"] is True
            bad = await c.get(f"/api/v1/jobs/{jid}/samples", headers=headers)
            assert bad.status_code == 400

    asyncio.run(run())


def test_reversed_pair():
    def row(i):
        return dict(
            correct=i,
            norm_correct=i,
            prediction=i,
            norm_prediction=i,
            raw=[[-1], [-2]],
            prompt="q",
            choices=["a", "b"],
        )

    x = [row(1)] * 200
    y = [row(0)] * 200
    a = describe(x, y)[0]
    b = describe(y, x)[0]
    assert a["B"] == b["C"] == 200 and a["delta"] == -b["delta"]
    assert alert(a["delta"], a["ci"][1], a["p"] * 9)
    assert describe(x, x)[0]["p"] == 1


def test_shard_corruption_and_reconstruction(isolated, tmp_path):
    from evalflow.core import checksum, save, digest
    import json

    j = q.submit("a", q.spec("410m", "arc_easy", "step10000", "step50000"))
    base = q.root / j["id"]
    save(base / "job.json", dict(j, status="running"))
    ref = dict(id="a", choices=["x", "y"], gold=1)
    plan = dict(protocol=dict(shard=1), samples=[ref], manifest=digest([ref]))
    row = dict(
        ref,
        prediction=1,
        norm_prediction=1,
        correct=1,
        norm_correct=1,
        acc=1,
        acc_norm=1,
        raw=[[-2], [-1]],
    )
    folder = base / "0"
    save(folder / "plan.json", plan)
    save(folder / "0.json", [row])
    save(folder / "0.ok", [digest(plan), checksum(folder / "0.json")])
    assert q.collect(folder)[1] == [row]
    with q.db() as c:
        c.execute("delete from jobs")
    q.rebuild()
    assert q.listing()[0]["status"] == "interrupted"
    assert q.listing()[0]["done"] == 1
    save(folder / "0.json", [dict(row, acc=0)])
    with pytest.raises(ValueError, match="receipt"):
        q.collect(folder)
    save(folder / "0.ok", [digest(plan), checksum(folder / "0.json")])
    with pytest.raises(ValueError, match="Score"):
        q.collect(folder)


def test_collect_rejects_shards_of_a_replaced_plan(isolated, monkeypatch):
    """A plan swap with its own valid manifest cannot adopt the old shards."""
    from evalflow.core import checksum, digest, save

    base = q.root / "job"

    def write(samples):
        plan = dict(protocol=dict(shard=1), samples=samples, manifest=digest(samples))
        save(base / "plan.json", plan)
        return plan

    rows = [dict(id=str(i), choices=["x", "y"], gold=1, prompt="q") for i in range(4)]
    plan = write(rows)
    for i in range(4):
        scored = dict(
            rows[i],
            prediction=1,
            norm_prediction=1,
            correct=1,
            norm_correct=1,
            acc=1,
            acc_norm=1,
            raw=[[-2], [-1]],
        )
        save(base / f"{i}.json", [scored])
        save(base / f"{i}.ok", [digest(plan), checksum(base / f"{i}.json")])
    # The whole plan is hashed once per run (manifest and identity), not per shard.
    calls = []
    monkeypatch.setattr(q, "digest", lambda value: calls.append(1) or digest(value))
    assert [r["id"] for r in q.collect(base)[1]] == ["0", "1", "2", "3"]
    assert len(calls) == 2
    write([dict(r, prompt="changed") for r in rows])
    with pytest.raises(ValueError, match="receipt"):
        q.collect(base)


def test_family(monkeypatch):
    from evalflow import results

    runs = q.spec(None, None, None, None, True)
    job = dict(runs=runs, mode="formal")

    def row(i):
        return dict(
            correct=i,
            norm_correct=i,
            prediction=i,
            norm_prediction=i,
            raw=[[-1], [-2]],
            prompt="q",
            choices=["a", "b"],
        )

    monkeypatch.setattr(
        results,
        "pair",
        lambda j, l, r: ([row(1)] * 100, [row(int(l != 0 or r != 2))] * 100),
    )
    reports = results.summarize(job)
    assert sum("holm" in d for d in reports) == 9
    assert sum(d["label"] == "退化告警" for d in reports) == 1
    assert reports[1]["label"] == "探索对照"
    with pytest.raises(ValueError):
        results.summarize(dict(job, runs=runs[:-1]))


def test_single_run_summary(monkeypatch):
    """A one-condition experiment reports an accuracy summary, not nothing."""
    from pathlib import Path

    from evalflow import results

    rows = [
        dict(
            correct=i % 2,
            acc=i % 2,
            acc_norm=1 - i % 2,
            prediction=i % 2,
            norm_prediction=1 - i % 2,
        )
        for i in range(10)
    ]
    plan = dict(model="410m", step="step143000", task="arc_easy")
    from evalflow.core import digest

    monkeypatch.setattr(results, "collect", lambda folder: (plan, rows))
    monkeypatch.setattr(results, "location", lambda j: Path("."))
    monkeypatch.setattr(results, "load", lambda path: {"plan": digest(plan)})
    job = dict(runs=[["410m", "step143000", "arc_easy"]], mode="experiment")
    reports = results.summarize(job)
    assert len(reports) == 1
    r = reports[0]
    assert r["single"] is True and r["label"] == "单模型摘要"
    assert r["n"] == 10 and r["correct"] == 5
    assert r["acc"] == 0.5 and r["acc_norm"] == 0.5 and r["flips"] == 10
    # Run identity is enforced.
    bad = dict(runs=[["smol", "step-125000", "arc_easy"]], mode="experiment")
    with pytest.raises(ValueError):
        results.summarize(bad)


def test_public():
    from export_v2 import public

    with pytest.raises(ValueError):
        public([{"raw": []}])


def test_crash_recovery(tmp_path):
    """A process dies during inference following a durable receipt."""
    import subprocess
    import sys
    import os
    from pathlib import Path

    script = """
import os,sys,types
from pathlib import Path
from filelock import FileLock
from evalflow import jobs as q,results
from evalflow.core import load,digest
q.root=results.root=Path("runs")
q.out=Path("output")
q.root.mkdir(exist_ok=True)
sys.modules['torch']=types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda:None,max_memory_allocated=lambda:1))
def freeze(m,s,t,pilot,indices):
    rows=[dict(id=str(i),gold=1,choices=['x','y'],prompt='q') for i in range(10)]
    return dict(model=m,step=s,task=t,pilot=True,revision=s,weights=s,template='a',samples=rows,manifest=digest(rows),protocol=dict(shard=2)),None
q.freeze=freeze
q.model_for=lambda p:(None,dict(tokenizer='tok',tensor=p['step'],device='cpu'))
def infer(task,model,rows):
    if sys.argv[1]=='crash' and rows[0]['id']=='2':
        os._exit(42)
    with open("calls","a") as f:f.write(rows[0]['id'])
    return [dict(r,prediction=1,norm_prediction=1,correct=1,norm_correct=1,acc=1,acc_norm=1,raw=[[-2],[-1]]) for r in rows]
q.infer=infer
with FileLock('gpu.lock',timeout=0):
    j=q.submit('key',q.spec('410m','arc_easy','step10000','step143000'))
    if sys.argv[1]=='recover':
        with q.db() as c:q.put(c,dict(j,lease=0))
        assert q.claim() is None
        q.control(j['id'],'resume')
    q.execute(q.claim())
    j=q.listing()[0]
    assert j['status']=='complete' and j['done']==20
"""
    env = dict(os.environ, PYTHONPATH=str(Path("src").resolve()))
    script = script.replace(
        "q.root=results.root", "os.chdir(sys.argv[2])\nq.root=results.root"
    )
    for mode, code in [("crash", 42), ("recover", 0)]:
        assert (
            subprocess.run(
                [sys.executable, "-c", script, mode, str(tmp_path)], env=env, timeout=60
            ).returncode
            == code
        )
    assert (tmp_path / "calls").read_text() == "0246802468"
