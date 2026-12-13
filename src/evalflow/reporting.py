"""Revalidate raw receipts before building a portable offline comparison."""
from pathlib import Path
from jinja2 import Environment
from .core import ROOT,check,load,save,read_plan,digest
from .engine import collect
from .analysis import compare, adjust, paired

OUT=Path("artifacts/reports")


def performance(path):
    ids=load(path)
    rows=[]
    baseline=collect(ids["1"])
    base=read_plan(ids["1"])
    for name,rid in ids.items():
        if name=="oom":
            continue
        state=load(ROOT/rid/"status.json")
        plan=read_plan(rid)
        check(state["run"]==rid and state["status"]=="complete","Stale performance state")
        check(all(base[k]==plan[k] for k in ("commit","weight","framework","lock","engine","adapter","dataset","template")),"Different performance evidence")
        cfg=dict(base["config"])
        if name.isdigit(): cfg["batch"]=int(name)
        elif name=="prompt": cfg["alt"]=True
        elif name=="fp32": cfg["dtype"]="float32"
        else: raise ValueError("Unknown performance variant")
        check(cfg==plan["config"],"Performance configuration changed")
        result=collect(rid)
        check(all((x["choices"],x["gold"])==(y["choices"],y["gold"]) for x,y in zip(baseline,result,strict=True)),"Performance targets changed")
        check([r["id"] for r in baseline]==[r["id"] for r in result],"Performance input mismatch")
        elapsed=state["score_seconds"]
        check(state["scored"]==len(result) and elapsed>0,"Incomplete timing")
        rows.append(dict(name=name,load=round(state["load_seconds"],2),wall=round(state["seconds"],2),
                         sec=round(elapsed,2),peak=round(state["peak_mib"]),
                         speed=round(len(result)/elapsed,2),options=round(sum(len(r["choices"]) for r in result)/elapsed,2),
                         correct=state["correct"],changed=sum(x["prediction"]!=y["prediction"] for x,y in zip(baseline,result))))
    return rows


def pack(ids,public):
    steps=[read_plan(r)["config"]["step"] for r in ids]
    check(len(steps) in (2,3) and steps==sorted(set(steps),key=lambda x:int(x[4:])),"Stage order")
    stages=[]
    data={}
    for rid in ids:
        p=read_plan(rid)
        cfg=p["config"]
        rows=collect(rid)
        scores=[r["correct"] for r in rows]
        norms=[r["norm_correct"] for r in rows]
        sensitivity=paired(scores,norms)
        stages.append(dict(run=rid,step=cfg["step"],correct=sum(scores),acc=sensitivity["before"],
                           norm=sensitivity["after"],sensitive=sum(x["prediction"]!=x["norm_prediction"] for x in rows),
                           ci=sensitivity["before_ci"],norm_ci=sensitivity["after_ci"],
                           revision=p["commit"],weight=p["weight"],scoring=sensitivity))
        if not public:
            for i,r in enumerate(rows):
                entry=data.setdefault(r["id"],dict(prompt=r["prompt"],options=r["choices"],gold=r["gold"],
                                                    index=r["index"],shard=i//cfg["shard"],points=[]))
                entry["points"].append(dict(pred=r["prediction"],norm=r["norm_prediction"],
                                           scores=[round(v[0],6) for v in r["raw"]]))
    pairs=[]
    for i,j in [(0,len(ids)-1)]+([(0,1),(1,2)] if len(ids)==3 else []):
        item=compare(ids[i],ids[j])
        if public:
            item.pop("groups")
        pairs.append(dict(item,i=i,j=j))
    return dict(label=cfg["model"]+" / "+cfg["task"],config=cfg,manifest=p["manifest"],dataset=p["dataset"],
                framework=p["framework"],stages=stages,pairs=pairs,data=data)


def extras(public):
    result={}
    from .audit import extensions
    panel,vision=extensions()
    if panel:
        result["panel"]=panel
    for key,path in [("judge","judge/agreement"),("stability","judge/stability"),("vision","vision/report"),
                     ("pilot","vision/smoke-v2")]:
        f=Path("artifacts")/(path+".json")
        if f.exists():
            data=load(f)
            if key in ("judge","stability"):
                data.pop("controls",None)
                for value in data.values():
                    if public:
                        value.pop("disputes",None)
            result[key]=data
    if not public and "vision" in result:
        samples=load(Path("artifacts/review/vision-items.json"))
        lookup={row["image"]:sample["image"] for row,sample in zip(load(Path("artifacts/vision/plan.json")),samples,strict=True)}
        result["cases"]=[]
        for row,case in zip(load(Path("artifacts/vision/plan.json")),vision,strict=True):
            check(case["source"]==row,"Vision input mismatch")
            result["cases"].append(dict(case,picture=lookup[row["image"]],noise=lookup[row["wrong"]]))
    return result


def build(experiment,public=False):
    spec=load(experiment)
    datasets=[pack(e["ids"],public) for e in spec.get("experiments",[spec])]
    if len(datasets)==4:
        check({d["label"] for d in datasets}=={m+" / "+t for m in ("410m","2.8b") for t in ("arc_easy","hellaswag")},"Incorrect comparison family")
        for d in datasets:
            check(len({e["manifest"] for e in datasets if d["config"]["task"]==e["config"]["task"]})==1,"Different manifests")
        adjust([d["pairs"][0] for d in datasets])
    perf={}
    lines=["# EvalFlow · 训练阶段对照","","|模型与任务|有效题|阶段|正确|acc|acc_norm|","|---|---:|---|---:|---:|---:|"]
    for d in datasets:
        model=d["config"]["model"]
        f=experiment.parent/(model+"-performance.json")
        if f.exists():
            perf[model]=performance(f)
        for s in d["stages"]:
            lines.append(f"|{d['label']}|{d['config']['size']}|{s['step']}|{s['correct']}|{s['acc']:.2%}|{s['norm']:.2%}|")
    lines+=["","|模型与任务|阶段|A|B|C|D|净变化 pp|95% CI (pp)|p|Holm p|","|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for d in datasets:
        for r in d["pairs"]:
            x,y=[d["stages"][r[k]]["step"] for k in ("i","j")]
            lines.append(f"|{d['label']}|{x} → {y}|{r['A']}|{r['B']}|{r['C']}|{r['D']}|{100*r['delta']:+.2f}|"
                         f"{100*r['ci'][0]:.2f} … {100*r['ci'][1]:.2f}|{r['p']:.5g}|{r.get('p_holm','—')}|")
    lines+=["","A 持续答对，B 对转错，C 错转对，D 持续答错。变化按 (C−B)/N 计算。"
            "配对重采样 10000 次，种子 42。仅四项首末主比较作 Holm 校正。置信区间描述题目抽样波动，不涵盖训练随机性。"]
    changes=[]
    for model in perf:
        ids=load(experiment.parent/(model+"-performance.json"))
        baseline=collect(ids["1"])

        for name in ("2","4","8"):
            if name not in ids:
                continue
            for x,y in zip(baseline,collect(ids[name]),strict=True):
                if x["prediction"]!=y["prediction"]:
                    def detail(row):
                        scores=[v[0] for v in row["raw"]]
                        a,b=sorted(scores,reverse=True)[:2]
                        return dict(prediction=row["prediction"],gap=a-b,scores=scores)
                    changes.append(dict(model=model,batch=name,id=x["id"],index=x["index"],gold=x["gold"],
                                        base=detail(x),variant=detail(y),original=ids["1"],run=ids[name]))
    if not public:
        save(OUT/"batch_changes.json",changes)
        lines.extend(["","## 批大小变化后的预测差异",""])
        for c in changes:
            lines.append(f"- {c['model']} · {c['id']} · batch 1 → {c['batch']}，正确下标 {c['gold']}，原始 {c['base']}，变化后 {c['variant']}")
    payload=dict(datasets=datasets,performance=perf,public=public,extra=extras(public),changes=[] if public else changes)
    html=Environment(autoescape=True).from_string(Path(__file__).with_name("report.html").read_text(encoding="utf8")).render(payload=payload)
    OUT.mkdir(parents=True,exist_ok=True)
    stem="public" if public else "dashboard"
    (OUT/(stem+".html")).write_text(html,encoding="utf8")
    (OUT/(stem+".md")).write_text("\n".join(lines)+"\n",encoding="utf8")
    print(OUT/(stem+".html"))
