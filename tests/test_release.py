import json
import re
import tomllib
from pathlib import Path

import pytest
from evalflow import reporting, engine
from evalflow.core import digest, save, load, checksum
from evalflow.analysis import paired
from evalflow.audit import panel_results

def payload():
    page=Path("docs/report.html").read_text(encoding="utf8")
    return json.JSONDecoder().raw_decode(page.split("const db=")[1])[0]


def test_public_page():
    db=payload()
    reporting.verify_public(db)
    assert len(db["demo"]["questions"])==8
    assert sum(d["config"]["size"]*len(d["stages"]) for d in db["datasets"])==20196
    assert db["extra"]["vision"]["total"]["count"]==100
    assert "independent" not in db["extra"]["panel"]
    for d in db["datasets"]:
        assert len(d["pairs"])==3
        for r in d["pairs"]:
            assert sum(r[k] for k in "ABCD")==r["n"]
            assert (r["C"]-r["B"])/r["n"]==r["delta"]


@pytest.mark.parametrize("key",["note","cases","answer","prompt","scores","raw"])
def test_private_fields_blocked(key):
    db=payload()
    db["extra"]["panel"][key]="hidden"
    with pytest.raises(ValueError):
        reporting.verify_public(db)


def test_bad_measurement():
    with pytest.raises(ValueError):
        paired([0.7],[1])


def test_bad_receipt(tmp_path,monkeypatch):
    monkeypatch.setattr(engine,"ROOT",tmp_path)
    folder=tmp_path/"r"/"0"
    save(folder/"valid.json",dict(run="r",n=0,file="../other.json"))
    with pytest.raises(ValueError,match="path"):
        engine.accepted("r",0,[])


def test_unbound_review(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    save(Path("artifacts/judge/panel/reviewed-summary.json"),{})
    with pytest.raises(ValueError,match="Reimport"):
        panel_results()


def test_links_and_version():
    for file in [Path("README.md"),*Path("docs").glob("*.md")]:
        for link in re.findall(r'\]\(([^)]+)\)',file.read_text(encoding="utf8")):
            if "://" not in link and not link.startswith("#"):
                assert (file.parent/link.split("#")[0]).exists(),link
    project=tomllib.loads(Path("pyproject.toml").read_text())["project"]
    locked=tomllib.loads(Path("uv.lock").read_text(encoding="utf8"))
    assert project["version"]==next(p["version"] for p in locked["package"] if p["name"]=="evalflow")


def test_mini_report(tmp_path,monkeypatch):
    monkeypatch.setattr(reporting,"OUT",tmp_path)
    base=payload()
    base.update(performance={},extra={},datasets=[])
    for name in ["alpha","beta"]:
        cfg=dict(task="demo",model=name,size=2)
        record=paired([1,0],[1,1])
        stages=[dict(step="step10",correct=1,acc=.5,ci=[0,1],norm=.5,norm_ci=[0,1],sensitive=0),
                dict(step="step20",correct=2,acc=1,ci=[1,1],norm=1,norm_ci=[1,1],sensitive=0)]
        base["datasets"].append(dict(label=name,config=cfg,stages=stages,data={},pairs=[dict(record,i=0,j=1,changed=1)]))
    reporting.render(base,["# Fixture"])
    assert 'const db=' in (tmp_path/"public.html").read_text(encoding="utf8")
