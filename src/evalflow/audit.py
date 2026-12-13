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
    import base64,io
    from PIL import Image
    samples=load(BASE/"review/vision-items.json")
    for r,s in zip(plan,samples,strict=True):
        check(r["prompt"]==s["prompt"] and s["image"].startswith("data:image/png;base64,"),"Wrong review item")
        with Image.open(io.BytesIO(base64.b64decode(s["image"].split(",")[1],validate=True))) as img:
            source=pics[r["image"]]
            check(img.size==source.size and img.convert("RGB").tobytes()==source.tobytes(),"Mismatched review image")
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
        check(digest(audit)==report["annotation"]["plan"] and audit["source"]==digest(plan),"Stale annotations")
        check(all(audit[k]==v for k,v in annotate.select(audit["text"],audit["image"]).items()),"Audit sample mismatch")
        ann=report["annotation"]
        check(ann["matches"]==sum(labels[i]==audit["labels"][i] for i in audit["sample"]) and
              ann["machine_only"]==len(plan)-len(audit["order"]) and ann["sampled"]==len(audit["sample"])
              and ann["conflicts"]==len(audit["conflicts"]),"Audit counts changed")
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
    from judge import OUT, RUBRIC, variants, agreement
    from scipy.stats import spearmanr
    model="qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
    stability=load(OUT/"stability.json")
    def cached(code,item):
        record=load(OUT/"ratings"/(code+".json"))
        check(record["key"]==digest([item,RUBRIC,model]),"Stale local judge")
        return record["rating"]
    repeat=[cached(f"1-{i}",x) for i,x in enumerate(items)]
    for code,item in variants():
        check(stability["controls"][code]==cached(code,item),"Changed control")
    for key,result in stability.items():
        if key=="controls":
            continue
        field,group=key.split("-")
        ix=[i for i,x in enumerate(items) if field in x["fields"] and group in ("all",x["category"])]
        first=[judges[panel.LOCAL][i][field] for i in ix]
        check(agreement(first,[repeat[i][field] for i in ix],[items[i]["id"] for i in ix])==result["stability"],"Changed repetition stats")
        if "length_rho" in result:
            check(abs(spearmanr([len(items[i]["answer"]) for i in ix],first).statistic-result["length_rho"])<1e-10,"Length statistic mismatch")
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
    family={}
    for group in groups:
        ids=group["ids"]
        plans=[read_plan(rid) for rid in ids]
        order=[int(p["config"]["step"][4:]) for p in plans]
        check(order==sorted(set(order)) and len(order) in (2,3),"Invalid stage sequence")
        if len(groups)==4:
            check(order==[10000,50000,143000],"Unexpected matrix stages")
            cfg=plans[0]["config"]
            family[(cfg["task"],cfg["model"])]=plans[0]["manifest"]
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
        check(len(family)==4 and all(family[(task,"410m")]==family[(task,"2.8b")] for task in ("arc_easy","hellaswag")),"Matrix coverage")
        adjust(pairs[::3])
    perf={m:performance(p) for m in ("410m","2.8b") if (p:=experiment.parent/(m+"-performance.json")).exists()}
    panel,vision=extensions()
    numbers={"文本预测":sum(counts.values()),"阶段对照":len(pairs),"图文预测":3*len(vision),
             "裁判评分":panel["count"]*3 if panel else 0}
    path=BASE/"validation/audit.json"
    save(path,dict(counts=numbers,runs=counts,comparisons=pairs,performance=perf))
    path.with_suffix(".md").write_text("# EvalFlow 离线复算\n\n"+"\n".join(f"- {k} {v}" for k,v in numbers.items()),encoding="utf8")
    print(numbers)
