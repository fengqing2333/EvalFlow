import pytest
from evalflow import review
from evalflow.core import load,save,digest
from evalflow.engine import recompute
from judge import agreement
from vision import parse


def test_vision_strict():
    assert parse(" Answer: C",3)=="C"
    assert parse("(B)",2)=="B"
    for bad in ["D","A or B","Answer: B because ...","(A",""]:
        assert parse(bad,3) is None


def test_blinded_review(tmp_path,monkeypatch):
    monkeypatch.setattr(review,"DIR",tmp_path)
    items=[dict(prompt="<script>not code</script>",answer="response",fields=["表达"])]
    review.form("judge",items)
    assert "&lt;script&gt;" in (tmp_path/"judge.html").read_text(encoding="utf8")
    file=tmp_path/"human.json"
    save(file,dict(key="judge-"+digest(items)[:16],rows=[dict(scores={"表达":"4"})]))
    assert review.read_review("judge",file)[0]["scores"]["表达"]=="4"
    for rows in [[],[dict(scores={"表达":"7"})],[dict(scores={})]]:
        save(file,dict(load(file),rows=rows))
        with pytest.raises(ValueError):
            review.read_review("judge",file)


def test_consistency():
    result=agreement([1,2,4],[1,2,4],[1,1,2])
    assert result["exact"]==1 and result["kappa"]==1
    assert agreement([1],[1],[1])["kappa"] is None

def test_shard_receipt(tmp_path,monkeypatch):
    from evalflow import engine
    from evalflow.core import checksum
    monkeypatch.setattr(engine,"ROOT",tmp_path)
    expected=[dict(id="x",choices=["a","bb"],gold=0)]
    row=dict(expected[0],raw=[[-1,False],[-3,False]],acc=1,acc_norm=1,
             **recompute([-1,-3],["a","bb"],0))
    file=tmp_path/"left"/"0"/"attempt.json"
    save(file,[row])
    receipt=dict(run="left",n=0,file=file.name,sha256=checksum(file))
    save(file.parent/"valid.json",receipt)
    assert engine.accepted("left",0,expected)==[row]
    save(file.parent/"valid.json",dict(receipt,run="other"))
    with pytest.raises(ValueError,match="Foreign"):
        engine.accepted("left",0,expected)
    save(file.parent/"valid.json",receipt)
    save(file,[dict(row,acc=0)])
    with pytest.raises(ValueError,match="Damaged"):
        engine.accepted("left",0,expected)


def test_comparison_protocol(monkeypatch,tmp_path):
    from evalflow import analysis
    monkeypatch.setattr(analysis,"ROOT",tmp_path)
    base=dict(config=dict(step="step10000",dtype="float16"),template="t",manifest="v",dataset="d",
              framework="f",lock="l",engine="e",adapter="a",weight="w",commit="c")
    plans={"a":base,"b":dict(base,config=dict(step="step50000",dtype="float16"),weight="w2",commit="c2")}
    monkeypatch.setattr(analysis,"read_plan",plans.get)
    for rid in plans:
        save(tmp_path/rid/"status.json",dict(run=rid,status="complete",tensor="same",device="gpu",tokenizer="t",architecture="test"))
    with pytest.raises(ValueError,match="embedding"):
        analysis.compare("a","b")
    for key in ["template","dataset","manifest","engine"]:
        plans["b"][key]="different"
        with pytest.raises(ValueError,match="Incompatible"):
            analysis.compare("a","b")
        plans["b"][key]=base[key]
