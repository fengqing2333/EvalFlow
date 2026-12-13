import pytest

import annotate
from evalflow.core import digest, save
from evalflow import review


def test_separate_inputs_and_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(annotate, "digest", lambda data: digest(data)[:12])
    calls = []

    def fake(blocks):
        calls.append(blocks)
        return [dict(id=0, label="T", reason="known fact")]

    monkeypatch.setattr(annotate, "invoke", fake)
    items = [dict(prompt="test\nAnswer with only the correct option letter.",
                  image="data:image/png;base64,AA==", gold="secret")]
    for visual in (True, False, True):
        assert annotate.batch(items, visual) == ["文字足够"]
    assert len(calls) == 2
    assert calls[1] == [dict(type="text", text="Item id=0\ntest")]
    assert calls[0][1]["type"] == "image"
    monkeypatch.setattr(annotate, "invoke", lambda b: [])
    with pytest.raises(ValueError):
        annotate.batch([dict(prompt="other")], False)


def test_blind_audit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = list(range(30))
    items = [dict(prompt=str(i), fields=["依赖"], image="data:image/png;base64,AA==") for i in rows]
    save(review.DIR/"vision-items.json", items)
    t,v,u = "文字足够","必须看图","无法确定"
    text, image = [v,u]+[t]*28, [t,u]+[t]*28
    plan = annotate.select(text, image)
    assert plan["conflicts"] == [0,1]
    assert len(plan["sample"]) == 20
    save(annotate.OUT/"plan.json", dict(**plan, source=digest(rows), protocol=digest(annotate.SYSTEM),
                                       route=annotate.MODEL, text=text, image=image))
    subset = [items[i] for i in plan["order"]]
    review.form("vision-audit", subset)
    export = tmp_path/"test.json"
    save(export, dict(key="vision-audit-"+digest(subset)[:16],
                      rows=[dict(scores={"依赖":v if i==0 else t}) for i in plan["order"]]))
    labels, stats = annotate.merge(rows, export)
    assert labels == [v]+[t]*29
    assert stats["matches"] == 20 and stats["machine_only"] == 8
    with pytest.raises(ValueError):
        annotate.merge(rows[::-1], export)
    save(review.DIR/"vision-audit-items.json", subset[::-1])
    with pytest.raises(ValueError):
        annotate.merge(rows, export)
