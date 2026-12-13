"""Paired comparisons. Results are conditional on these items, not training seeds."""
import numpy as np
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

from .core import ROOT,check,load,read_plan
from .engine import collect


def paired(a,b):
    a,b=np.asarray(a),np.asarray(b)
    check(a.shape==b.shape and a.ndim==1 and len(a)>0,"No aligned observations")
    check(np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all(),"Not binary")
    a,b=a.astype(int),b.astype(int)
    code=2*(1-a)+(1-b)
    counts=np.bincount(code,minlength=4)
    A,B,C,D=counts.tolist()
    rng=np.random.default_rng(42)
    # Multinomial draws over the four paired outcomes equal bootstrapping rows.
    x,y,z,_=rng.multinomial(len(a),counts/len(a),size=10000).T
    def ci(values):
        return np.percentile(values/len(a),[2.5,97.5]).tolist()
    return dict(A=A,B=B,C=C,D=D,n=len(a),delta=(C-B)/len(a),flip=(B+C)/len(a),
                before=float(a.mean()),after=float(b.mean()),ci=ci(z-y),
                before_ci=ci(x+y),after_ci=ci(x+z),
                p=binomtest(B,B+C).pvalue if B+C else 1.0)


def stability(diff):
    diff=np.array(diff)
    rng=np.random.default_rng(42)
    out={}
    for n in (50,100,200,500,1000):
        if n>len(diff):
            continue
        means=np.array([rng.choice(diff,size=n,replace=False).mean() for _ in range(1000)])
        out[str(n)]=dict(interval=np.percentile(means,[2.5,97.5]).tolist(),
                         mean_abs_error=float(np.mean(abs(means-diff.mean()))),
                         reversed=float(np.mean(means*diff.mean()<0)) if diff.mean()!=0 else None,
                         ties=float(np.mean(means==0)))
    return out


def compare(left,right):
    plans=[read_plan(r) for r in (left,right)]
    states=[load(ROOT/r/"status.json") for r in (left,right)]
    for p,s,r in zip(plans,states,(left,right)):
        check(s["status"]=="complete" and s["run"]==r and p["config"]["step"] in
              ("step10000","step50000","step143000"),"Invalid stage")
    def protocol(p,s):
        return ({k:v for k,v in p["config"].items() if k!="step"},
                [p[k] for k in ("dataset","template","manifest","framework","lock","engine","adapter")],
                s["tokenizer"],s["device"],s["architecture"])
    check(protocol(plans[0],states[0])==protocol(plans[1],states[1]),"Incompatible protocol")
    for field in ("commit","weight"):
        check(plans[0][field]!=plans[1][field],"Duplicate "+field)
    check(states[0]["tensor"]!=states[1]["tensor"],"Identical embedding probe")
    a,b=[{row["id"]:row for row in collect(r)} for r in (left,right)]
    check(a.keys()==b.keys(),"Missing records")
    ids=sorted(a)
    x,y=[[rows[k]["correct"] for k in ids] for rows in (a,b)]
    report=paired(x,y)
    report.update(left=left,right=right,changed=sum(a[k]["prediction"]!=b[k]["prediction"] for k in ids),
                  groups={k:"ABCD"[2*(1-a[k]["correct"])+1-b[k]["correct"]] for k in ids})
    if len(ids)>=1000:
        report["stability"]=stability(np.subtract(y,x))
    return report


def adjust(reports):
    check(len(reports)==4,"Four primary tests required")
    for item,p in zip(reports,multipletests([r["p"] for r in reports],method="holm")[1]):
        item["p_holm"]=float(p)
