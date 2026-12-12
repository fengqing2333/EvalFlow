import pytest
from evalflow.analysis import paired, stability, adjust
from evalflow.engine import recompute, validate_rows


def test_flip():
    r=paired([1,0,1,0],[1,1,0,0])
    assert (r["A"],r["B"],r["C"],r["D"],r["delta"],r["flip"])==(1,1,1,1,0,.5)
    assert paired([1]*6,[0]*6)["p"]==.03125
    for value in [1,0]:
        assert paired([value],[value])["ci"]==[0,0]
    with pytest.raises(ValueError):
        paired([],[])
    a=[dict(p=p) for p in [.01,.06,.4,1]]
    adjust(a)
    assert a[0]["p_holm"]==.04
    assert stability([0]*50)["50"]["reversed"] is None


def test_integrity():
    sample=dict(id="x",choices=["a","bbb"],gold=0)
    row=dict(sample,raw=[[-1,True],[-2,False]],acc=1,acc_norm=0,**recompute([-1,-2],sample["choices"],0))
    validate_rows([sample],[row])
    for bad in [[],[row,row],[dict(row,gold=1)],[dict(row,acc=0)],[dict(row,raw=[[float("inf"),False]])]]:
        with pytest.raises(ValueError):
            validate_rows([sample],bad)
