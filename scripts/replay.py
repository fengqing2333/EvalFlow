from pathlib import Path
import os, sys, subprocess, random
from evalflow import core, engine
from evalflow.core import load, save, digest, check

os.environ.update(HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",HF_HOME=str(Path(".cache/hf").resolve()),TOKENIZERS_PARALLELISM="false")
out=Path("artifacts/validation/v1")
matrix=Path("artifacts/matrix")
jobs={rid:10 for e in load(matrix/"full.json")["experiments"] for rid in e["ids"]}
for model in ("410m","2.8b"):
    for k,v in load(matrix/(model+"-performance.json")).items():
        if k.isdigit():
            jobs[v]=20


def text_job(rid,n):
    old=core.read_plan(rid)
    baseline=engine.collect(rid)
    plan=core.freeze(old["config"])
    for key in ("samples","template","manifest","commit","weight","files","dataset","framework"):
        check(plan[key]==old[key],"Changed "+key)
    idx=sorted(random.Random(42).sample(range(len(baseline)),n))
    plan["samples"]=[plan["samples"][i] for i in idx]
    plan["config"]["size"]=n
    plan["manifest"]=digest(plan["samples"])
    plan["parent"]=rid
    run=digest(plan)[:24]
    core.ROOT=engine.ROOT=out/"runs"
    save(core.ROOT/run/"plan.json",plan)
    state=engine.execute(run)
    check(not state["reused"],"Use an empty validation workspace")
    actual=engine.collect(run)
    pairs=list(zip([baseline[i] for i in idx],actual,strict=True))
    changed=[i for i,(x,y) in zip(idx,pairs) if any(x[k]!=y[k] for k in ("prediction","norm_prediction"))]
    diff=max(abs(u[0]-v[0]) for x,y in pairs for u,v in zip(x["raw"],y["raw"],strict=True))
    return dict(n=n,run=run,changed=changed,max_error=diff,seconds=state["score_seconds"])


def extension(name):
    import judge,vision
    if name=="vision":
        rows,images=vision.prepare()
        rows=random.Random(42).sample(rows[10:],10)
        results=vision.trial(rows,images,out/"vision")
        return dict(n=30,changed=[r["index"] for r,x in zip(rows,results) if x!=load(vision.OUT/"formal"/f'{r["index"]}.json')])
    base=judge.OUT
    judge.OUT=out/"judge"
    ids=[81,101,111]
    if name=="grade":
        samples=[x for x in load(base/"map.json") if x["id"] in ids]
        save(judge.OUT/"map.json",samples)
        judge.grade(range(6))
        changed=[]
        for i,x in enumerate(samples):
            j=load(base/"map.json").index(x)
            a,b=[load(folder/"ratings"/f"0-{k}.json")["rating"] for folder,k in [(base,j),(judge.OUT,i)]]
            if any(a[f]!=b[f] for f in x["fields"]):
                changed.append(j)
        return dict(n=6,changed=changed)
    judge.generate(name,ids)
    return dict(n=3,changed=[i for i in ids if load(base/name/f"{i}.json")!=load(judge.OUT/name/f"{i}.json")])


def expand(rid):
    global out
    base=out
    check(rid in jobs,"Unknown replay run")
    n=jobs[rid]
    out=base/"repeat"
    sample=text_job(rid,n)
    core.ROOT=engine.ROOT=Path("runs/flow")
    out=base/"expanded"
    # All 200 items preserve batch composition for the performance experiment.
    full=text_job(rid,min(200,len(core.read_plan(rid)["samples"])))
    print(sample,full)
    save(base/"check"/(rid+".json"),dict(sample=sample,expanded=full))


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--expand":
        expand(sys.argv[2])
    elif len(sys.argv)==1:
        for key in [*jobs,"vision","1.5B","3B","grade"]:
            if not (out/(key+".json")).exists():
                subprocess.run([sys.executable,__file__,key],check=True)
    else:
        key=sys.argv[1]
        result=text_job(key,jobs[key]) if key in jobs else extension(key)
        print(key,result,flush=True)
        save(out/(key+".json"),result)
