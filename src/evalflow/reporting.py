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
                framework=p["framework"],environment={k:load(ROOT/ids[0]/"status.json")[k] for k in ("device","tokenizer","architecture")},stages=stages,pairs=pairs,data=data)


def extras(public):
    result={}
    from .audit import extensions
    panel,vision=extensions()
    if panel:
        result["panel"]=panel
        import panel as source
        items=source.source()
        scores={source.LOCAL:source.local_scores(items),**{m:source.collect(m,items) for m in source.CLOUD}}
        if "revised" in panel:
            reviewed=load(source.ROOT/"reviewed.json")["rows"]
            from collections import Counter
            split=source.split(items)
            panel["edits"]=dict(Counter(k for i,r in zip(split["assisted"],source.review_rows(items,split["assisted"],scores),strict=True)
                 for k,v in r["median"].items() if reviewed[i]["scores"][k]!=v))
        result["distribution"]={m:[sum(v==s for r in rows for k,v in r.items() if k in source.FIELDS) for s in range(1,6)] for m,rows in scores.items()}
        if not public:
            result["disputes"]=[dict(prompt=x["prompt"],answer=x["answer"],ratings={m:r[i] for m,r in scores.items()})
                for i,x in enumerate(items) if any(max(r[i][k] for r in scores.values())-min(r[i][k] for r in scores.values())>=2 for k in x["fields"])]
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
        labels=load("artifacts/vision/labels.json")
        for row,case in zip(load(Path("artifacts/vision/plan.json")),vision,strict=True):
            check(case["source"]==row,"Vision input mismatch")
            result["cases"].append(dict(case,label=labels[len(result["cases"])],picture=lookup[row["image"]],noise=lookup[row["wrong"]]))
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
    return render(payload,lines)


def render(payload,lines):
    from plotly.offline import get_plotlyjs
    public=payload["public"]
    root=Path(__file__).parent
    payload["demo"]=load(root/"demo.json")
    panel=payload["extra"].get("panel")
    vision=payload["extra"].get("vision")
    if panel:
        lines+=["","## 中文裁判",f"共 {panel['count']} 条回答，其中 {panel['large_gap']} 条至少一个维度相差 2 分以上。"]
        for pair,fields in panel["pairs"].items():
            lines.append("- "+pair+" · 加权 κ "+" / ".join(f"{k} {r['kappa']:.3f}" if r["kappa"]!=None else f"{k} 未定义" for k,r in fields.items()))
        if "ai-reviewed" in panel:
            lines+=["","参考评分采用 AI 辅助与人工审查，不能当作独立人工金标准。"]
    if vision:
        lines+=["","## ScienceQA","", "|分组|题数|纯文字答对|原图答对|错配答对|","|---|---:|---:|---:|---:|"]
        for name,r in [("全部",vision["total"]),*vision["by_label"].items()]:
            lines.append("|"+name+"|"+str(r["count"])+"|"+"|".join(str(r["correct"][k]) for k in ("text","image","wrong"))+"|")
    if public:
        verify_public(payload)
    html=Environment(autoescape=True).from_string(Path(__file__).with_name("report.html").read_text(encoding="utf8")).render(
        payload=payload,style=(root/"report.css").read_text(encoding="utf8"),
        script=(root/"report.js").read_text(encoding="utf8"),library=get_plotlyjs())
    OUT.mkdir(parents=True,exist_ok=True)
    stem="public" if public else "dashboard"
    (OUT/(stem+".html")).write_text(html,encoding="utf8")
    (OUT/(stem+".md")).write_text("\n".join(lines)+"\n",encoding="utf8")
    print(OUT/(stem+".html"))

def verify_public(payload):
    check(payload["public"] and not payload["changes"],"Private report")
    check(set(payload)=={"public","datasets","performance","changes","extra","demo"},"Unknown report section")
    check(payload["demo"]==load(Path(__file__).with_name("demo.json")),"Unexpected demo")
    check(set(payload["extra"])<={"distribution","panel","pilot","vision","judge","stability"},"Private evidence")
    for d in payload["datasets"]:
        check(not d["data"] and all("groups" not in p for p in d["pairs"]),"Sample evidence")
        check(set(d["config"])<={"task","model","size","step","batch","dtype","shard","seed","alt","smoke"},"Unexpected config")
    def walk(value):
        if isinstance(value,dict):
            check(not set(value).intersection({"note","raw","answer","prompt","choices","reason","disputes","cases","controls","ratings","scores","samples","path","source","token","secret"}),"Private field")
            for k,v in value.items():
                walk(k)
                walk(v)
        elif isinstance(value,list):
            for v in value:
                walk(v)
        elif isinstance(value,str):
            check(not any(t in value.lower() for t in ("data:image","users/","file:/","../",":/","\\",".local/","bearer ","<script")),"Private value")
    walk({k:v for k,v in payload.items() if k!="demo"})
