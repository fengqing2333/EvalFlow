"""Offline checks over frozen records. No inference or network access."""
from pathlib import Path
import sys
from .core import check, load, save, digest, read_plan, ROOT
from .engine import collect
from .analysis import compare, adjust

BASE=Path("artifacts")


def vision_rows():
    import vision
    root=BASE/"vision"
    plan=load(root/"plan.json")
    rows,pics=vision.prepare()
    check(rows[10:]==plan,"Vision plan mismatch")
    labels=load(root/"labels.json")
    report=load(root/"report.json")
    check(len(labels)==len(plan)==100,"Vision coverage")
    folder=root/"formal"
    if (folder/"current.json").exists():
        meta=load(folder/"current.json")
        check(meta["rows"]==digest(plan) and report.get("evidence")==digest([meta,labels]),"Stale vision summary")
        check(meta["tag"]==digest(meta["protocol"])[:16],"Vision identity")
        folder=folder/meta["tag"]
    else:
        meta=None
        check("evidence" not in report,"Missing vision evidence")
    results=[]
    for row in plan:
        x=load(folder/f'{row["index"]}.json')
        check(x["source"]==row,"Wrong image pair")
        for key in ("text","image","wrong"):
            pred=vision.parse(x[key]["raw"],row["n"])
            check(x[key]["prediction"]==pred and x[key]["correct"]==int(pred==row["gold"]),"Invalid vision score")
        results.append(x)
    check(not meta or meta["results"]==digest(results),"Changed predictions")
    check(report["total"]==vision.analyze(results),"Stale vision total")
    check(report["by_label"]=={k:vision.analyze([r for r,t in zip(results,labels) if t==k]) for k in set(labels)},"Stale subgroup")
    if report["annotation"]["method"]=="machine+human":
        import annotate
        audit=load(annotate.OUT/"plan.json")
        check(digest(audit)==report["annotation"]["plan"],"Stale annotations")
        for i,value in enumerate(audit["labels"]):
            if i not in audit["order"]:
                check(labels[i]==value,"Changed machine label")
    return results


def panel_results():
    import panel
    root=panel.ROOT
    current=root/"current.json"
    if not current.exists():
        check(not any(root.glob("*summary.json")),"Reimport panel scores to bind evidence")
        return None
    meta=load(current)
    check(meta["stem"] in ("summary","blind-summary","reviewed-summary"),"Invalid panel")
    report=load(root/(meta["stem"]+".json"))
    items=panel.source()
    split=load(root/"split.json")
    check(split==dict(source=digest(items),**panel.split(items)) and meta["source"]==digest(items)
          and meta["split"]==digest(split) and meta["summary"]==digest(report),"Stale panel")
    judges={panel.LOCAL:panel.local_scores(items),**{m:panel.collect(m,items) for m in panel.CLOUD}}
    check(meta["models"]==list(judges) and meta["ratings"]==digest(judges)
          and meta["rubric"]==digest(panel.SYSTEM),"Panel inputs changed")
    if meta["reviewed"]:
        rows=load(root/"reviewed.json")["rows"]
        check(digest(rows)==meta["reviewed"] and len(rows)==60,"Changed review")
        people={i:rows[i]["scores"] for i in split["blind"]}
        expected=panel.summarize(items,judges,split,people,method=meta["method"])
        assisted=panel.review_rows(items,split["assisted"],judges)
        expected["revised"]=sum(rows[i]["scores"]!=r["median"] for i,r in zip(split["assisted"],assisted))
        check(expected==report,"Panel statistics mismatch")
    return report


def extensions():
    scripts=str(Path("scripts").resolve())
    if scripts not in sys.path:
        sys.path.insert(0,scripts)
    return panel_results(), vision_rows() if (BASE/"vision/report.json").exists() else []


def audit_experiment(experiment):
    from .reporting import performance
    spec=load(experiment)
    groups=spec.get("experiments",[spec])
    pairs=[]
    counts={}
    for group in groups:
        ids=group["ids"]
        for rid in ids:
            rows=collect(rid)
            state=load(ROOT/rid/"status.json")
            check(state["correct"]==sum(r["correct"] for r in rows),"Stale count")
            counts[rid]=len(rows)
        for i,j in [(0,len(ids)-1)]+([(0,1),(1,2)] if len(ids)==3 else []):
            r=compare(ids[i],ids[j])
            r.pop("groups")
            pairs.append(r)
    if len(groups)==4:
        check(len(counts)==12 and len(pairs)==12,"Incomplete matrix")
        adjust(pairs[::3])
    perf={m:performance(p) for m in ("410m","2.8b") if (p:=experiment.parent/(m+"-performance.json")).exists()}
    panel,vision=extensions()
    numbers={"文本预测":sum(counts.values()),"阶段对照":len(pairs),"图文预测":3*len(vision),
             "裁判评分":panel["count"]*3 if panel else 0}
    path=BASE/"validation/audit.json"
    save(path,dict(counts=numbers,runs=counts,comparisons=pairs,performance=perf))
    path.with_suffix(".md").write_text("# EvalFlow 离线复算\n\n"+"\n".join(f"- {k} {v}" for k,v in numbers.items()),encoding="utf8")
    print(numbers)
