"""End-to-end API test using a CPU scoring double and real shard receipts."""

import asyncio
import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from evalflow import jobs as q, experiments as exp, server
from evalflow.core import digest, load, save
from evalflow.diagnosis import control_summary


def test_create_review_repeat_and_precision(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "root", tmp_path / "runs")
    monkeypatch.setattr(q, "out", tmp_path / "out")
    monkeypatch.setattr(server, "ready", lambda *_: True)
    monkeypatch.setattr(exp.registry, "CACHE", tmp_path)
    path = tmp_path / q.models["410m"]["step143000"] / "tokenizer.json"
    path.parent.mkdir(parents=True)
    path.touch()
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(
                max_memory_allocated=lambda: 0, empty_cache=lambda: None
            )
        ),
    )

    def prepare(j, k):
        m, s, t = j["runs"][k]
        rows = [
            dict(id=str(i), index=i, gold=1, choices=["a", "b"], prompt="Q" + str(i))
            for i in j["indices"]
        ]
        cfg = j["config"]
        p = dict(
            model=m,
            step=s,
            task=t,
            pilot=False,
            revision=s,
            weights=s,
            template="a",
            samples=rows,
            manifest=digest(rows),
            protocol=dict(
                shard=cfg["shard"],
                seed=cfg["seed"],
                dtype=cfg["dtype"],
                experiment=cfg["protocol"],
            ),
        )
        return p, None

    def infer(_, model, rows):
        i = int(model == "float16")
        return [
            dict(
                r,
                prediction=i,
                norm_prediction=i,
                correct=i,
                norm_correct=i,
                acc=i,
                acc_norm=i,
                raw=[[-2], [-1]] if i else [[-1], [-2]],
            )
            for r in rows
        ]

    monkeypatch.setattr(exp, "prepare", prepare)
    monkeypatch.setattr(
        q,
        "model_for",
        lambda p: (
            p["protocol"]["dtype"],
            dict(tokenizer="t", tensor=p["step"], device="cpu"),
        ),
    )
    monkeypatch.setattr(q, "infer", infer)

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app),
            base_url="http://localhost/api/v1/",
        ) as c:
            c.headers["x-token"] = (await c.get("catalog")).json()["token"]
            text = "\n".join(
                json.dumps(
                    dict(
                        id=str(i),
                        question="Q" + str(i),
                        options=["a", "b"],
                        answer=1,
                        category="g",
                        explanation="e",
                        source="s",
                        license="l",
                        review_status="approved",
                    )
                )
                for i in range(6)
            )
            d = (await c.post("datasets/validate", json=dict(text=text))).json()
            v = d["version"]
            assert (
                await c.post(
                    "datasets/freeze", json=dict(name="demo", version=v, text=text)
                )
            ).is_success
            cfg = dict(
                model="410m",
                stages=list(q.models["410m"]),
                task=v,
                size=4,
                shard=2,
                key="demo",
            )
            p = (await c.post("experiments/preview", json=cfg)).json()
            cfg["preview"] = p["preview"]
            j = (await c.post("experiments", json=cfg)).json()
            assert (await c.post("experiments", json=cfg)).json() == j
            q.execute(q.claim())
            base = "jobs/" + j["id"] + "/"
            records = (await c.get(base + "trajectories?code=111")).json()
            assert records["total"] == 4
            ids = [records["rows"][i]["id"] for i in (3, 1)]
            for sample in ids:
                assert (
                    await c.post(
                        base + "reviews",
                        json=dict(start=0, sample=sample, selected=True),
                    )
                ).is_success
            assert (await c.get(base + "trajectories?saved=true")).json()[
                "reviews"
            ] == ids[::-1]
            assert (await c.get(base + "evidence")).json()["local_only"]
            for kind in ("repeat", "precision"):
                child = (
                    await c.post(
                        base + "controls", json=dict(kind=kind, key=kind, samples=ids)
                    )
                ).json()
                assert child["indices"] == list(map(int, ids[::-1]))
                q.execute(q.claim())
                stats = (await c.get("jobs/" + child["id"] + "/controls")).json()
                assert all(
                    r["changed"] == r["B"] == (2 if kind == "precision" else 0)
                    for r in stats
                )
            folder = q.folder(child) / "0"
            meta = load(folder / "model.json")
            save(folder / "model.json", dict(meta, device="other"))
            with pytest.raises(ValueError, match="Runtime drift"):
                control_summary(child)

    asyncio.run(scenario())
