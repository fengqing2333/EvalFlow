import json
import pytest

import panel
from evalflow import review
from evalflow.core import save, digest


def samples():
    return [dict(id=i, category=("writing","reasoning","math")[i//10],
                 fields=panel.FIELDS[1:] if i<10 else panel.FIELDS,
                 prompt=f"question {i}", answer="response"*j, anchor="hint",
                 source="hidden")
            for j in (1,2) for i in range(30)]


def judges(items):
    return {str(s):[dict({k:s for k in row["fields"]},reason="<script>reason</script>")
                    for row in items] for s in (1,3,5)}


def test_split_by_question():
    data=samples()
    plan=panel.split(data)
    assert plan==panel.split(data)
    blind={data[i]["id"] for i in plan["blind"]}
    rest={data[i]["id"] for i in plan["assisted"]}
    assert len(blind)==10 and len(rest)==20 and not blind & rest
    assert sum(data[i]["category"]=="math" for i in plan["blind"])==8
    groups=list(panel.batches(data))
    assert sorted(i for g in groups for i in g)==list(range(60))
    assert all(len({data[i]["id"] for i in g})==6 for g in groups)


def test_anonymous_request_and_cache(tmp_path,monkeypatch):
    data=samples()
    monkeypatch.chdir(tmp_path)
    calls=[]
    def fake(blocks,system,model,timeout):
        rows=json.loads(blocks[0]["text"])
        assert all(set(r)=={"answer","prompt","fields","anchor","id"} for r in rows)
        calls.append(model)
        return [dict(id=r["id"],reason="ok",**{k:4 for k in r["fields"]}) for r in rows]
    monkeypatch.setattr(panel,"invoke",fake)
    monkeypatch.setattr(panel,"digest",lambda x:digest(x)[:12])
    actual=panel.collect("mock",data,True)
    assert len(calls)==10 and actual==panel.collect("mock",data)
    for invalid in [dict(id=1),dict(id=0,表达=True),dict(id=0,表达=6),dict(id=0,reason=" ")]:
        with pytest.raises(ValueError):
            panel.validate([{**actual[0],**invalid}],[0],data)


def test_separate_forms(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    items=samples()
    plan=panel.split(items)
    ratings=judges(items)
    blind=panel.review_rows(items,plan["blind"])
    assisted=panel.review_rows(items,plan["assisted"],ratings)
    assert all(set(r)=={"prompt","answer","fields"} for r in blind)
    review.form("judge-blind",blind)
    review.form("judge-assisted",assisted)
    html=(review.DIR/"judge-assisted.html").read_text(encoding="utf8")
    assert "<script>reason" not in html and "&lt;script&gt;reason" in html
    assert all(set(r["median"].values())=={3} for r in assisted)
    export=tmp_path/"export.json"
    save(export,dict(key="judge-blind-"+digest(blind)[:16],
                     rows=[dict(scores={k:"3" for k in r["fields"]}) for r in blind]))
    people=panel.import_scores("judge-blind",export,blind,plan["blind"])
    with pytest.raises(ValueError,match="review method"):
        panel.summarize(items,ratings,plan,people)
    assisted_report=panel.summarize(items,ratings,plan,people,method="ai-reviewed")
    assert "independent" not in assisted_report
    report=panel.summarize(items,ratings,plan,people,method="independent")
    assert assisted_report["ai-reviewed"]==report["independent"]
    assert report["large_gap"]==60 and report["assisted_gap"]==40
    assert report["independent"]["3"]["正确性"]["n"]==14
    assert report["independent"]["3"]["表达"]["exact"]==1
    assert report["pairs"]["1 / 5"]["完整"]["mae"]==4
    with pytest.raises(ValueError):
        panel.import_scores("judge-assisted",export,assisted,plan["assisted"])
    with pytest.raises(ValueError):
        panel.summarize(items,ratings,plan,{**people,plan["assisted"][0]:{}},method="independent")


def test_glm_small_batches_and_invalid_response(tmp_path,monkeypatch):
    data=samples()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(panel,"digest",lambda x:digest(x)[:12])
    calls=[]
    def fake(blocks,system,model,timeout):
        rows=json.loads(blocks[0]["text"])
        assert model=="glm-5.4" and "模板" in system
        calls.append(len(rows))
        if len(calls)<=2:
            return []
        return [dict(id=r["id"],reason="ok",**{k:3 for k in r["fields"]}) for r in rows]
    monkeypatch.setattr(panel,"invoke",fake)
    results=panel.collect("glm-5.4",data,True)
    assert calls==[3,3,1,1,1]+[3]*19
    assert len(results)==60
    assert results==panel.collect("glm-5.4",data)
    with pytest.raises(ValueError,match="extra fields"):
        panel.validate([dict(results[0],id=0,正确性=1)],[0],data)
