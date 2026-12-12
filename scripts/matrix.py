"""Serial GPU experiments, indexed for safe restart from validated receipts."""
import os
from pathlib import Path
import argparse
import yaml

os.environ.update(HF_HOME=str(Path(".cache/hf").resolve()), HF_HUB_OFFLINE="1",
                  HF_DATASETS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
from evalflow.core import ROOT, prepare, load, save, check
from evalflow.engine import collect, execute
from evalflow.analysis import compare, adjust

OUT=Path("artifacts/matrix")
STEPS=("step10000","step50000","step143000")


def one(cfg):
    rid=prepare(cfg)
    print("Run",rid,cfg,flush=True)
    status=ROOT/rid/"status.json"
    if not status.exists() or load(status)["status"]!="complete":
        execute(rid)
    rows=collect(rid)
    print("OK",rid,len(rows),sum(r["correct"] for r in rows),flush=True)
    return rid


def matrix(model,task):
    cfg=yaml.safe_load(Path(f"configs/experiments/{task}.yaml").read_bytes())
    cfg.update(model=model,dtype="float16")
    ids=[]
    for smoke in (True,False):
        ids=[]
        for step in STEPS:
            ids.append(one(dict(cfg,step=step,smoke=smoke,size=10 if smoke else (2366 if task=="arc" else 1000))))
        pairs=[(ids[0],ids[2]),(ids[0],ids[1]),(ids[1],ids[2])]
        results=[compare(a,b) for a,b in pairs]
        save(OUT/f"{model}-{task}-{'smoke' if smoke else 'full'}.json",dict(ids=ids,pairs=pairs,results=results))


def perf(model):
    cfg=yaml.safe_load(Path("configs/experiments/arc.yaml").read_bytes())
    cfg.update(model=model,dtype="float16")
    ids={}
    for batch in [1,2,4,8]:
        try:
            ids[str(batch)]=one(dict(cfg,batch=batch))
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            ids["oom"]=batch
            break
    ids["prompt"]=one(dict(cfg,alt=True))
    if model=="410m":
        ids["fp32"]=one(dict(cfg,dtype="float32"))
    save(OUT/f"{model}-performance.json",ids)


def summarize():
    data=[load(OUT/f"{m}-{t}-full.json") for m in ("410m","2.8b") for t in ("arc","hella")]
    for i in (0,1):
        from evalflow.core import read_plan
        for left,right in zip(data[i]["ids"],data[i+2]["ids"],strict=True):
            a,b=read_plan(left),read_plan(right)
            for field in ("manifest","template","engine","adapter","dataset","lock","framework"):
                check(a[field]==b[field],"Scale comparison mismatch: "+field)
            for field in ("step","dtype","batch","task","seed","size"):
                check(a["config"][field]==b["config"][field],"Scale setup mismatch")
            check(load(ROOT/left/"status.json")["tokenizer"]==load(ROOT/right/"status.json")["tokenizer"],"Tokenizer mismatch")
    adjust([d["results"][0] for d in data])
    save(OUT/"full.json",dict(pairs=[p for d in data for p in d["pairs"]],experiments=data))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=["410m","2.8b","summary"])
    args=p.parse_args()
    if args.model=="summary":
        summarize()
    else:
        for task in ("arc","hella"):
            matrix(args.model,task)
        perf(args.model)
