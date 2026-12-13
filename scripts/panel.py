"""Independent machine judges and question-level blind/assisted split."""
import argparse
import json
import random
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from annotate import invoke
from judge import OUT, FIELDS, RUBRIC, prompts, SOURCES, agreement
from evalflow.core import check, digest, load, save
from evalflow.review import form, read_review

ROOT = OUT/"panel"
LOCAL = "Qwen2.5-7B"
CLOUD = ("deepseek-v4-pro", "glm-5.4")
SYSTEM = RUBRIC + """
独立评审每条匿名回答。anchor 是参考提示，fields 是该条适用维度。不要横向比较。
仅返回 JSON 数组，按输入顺序逐条输出对象。每个对象包含 id 原整数、fields 中列出的各维度作为顶层键（整数 1 到 5），以及 reason（简短中文理由，指出具体优缺点）。不输出其他字段。"""


def split(items):
    rng = random.Random(42)
    chosen = set()
    for group,n in [("writing",3),("reasoning",3),("math",4)]:
        pool = sorted({r["id"] for r in items if r["category"] == group})
        check(len(pool)==10, "Unexpected categories")
        chosen.update(rng.sample(pool,n))
    blind = [i for i,r in enumerate(items) if r["id"] in chosen]
    other = [i for i,r in enumerate(items) if r["id"] not in chosen]
    check(len(blind)==20 and len(other)==40, "Invalid partition")
    return dict(blind=blind, assisted=other)


def source():
    items = load(OUT/"map.json")
    refs = {r["id"]:r for r in prompts()}
    pairs = set()
    for row in items:
        check(all(row[k]==v for k,v in refs[row["id"]].items()), "Changed task")
        name, = [n for n in ("1.5B","3B") if row["source"]==SOURCES[n][1]]
        check(row==load(OUT/name/f'{row["id"]}.json'), "Changed generation")
        pairs.add((name,row["id"]))
    check(len(pairs)==len(items)==60, "Missing answers")
    return items


def batches(items, size=6):
    # Keep two answers to the same prompt in separate conversations.
    seen = set()
    groups = [[],[]]
    for i,row in enumerate(items):
        groups[int(row["id"] in seen)].append(i)
        seen.add(row["id"])
    for group in groups:
        for start in range(0,len(group),size):
            yield group[start:start+size]


def validate(data, ids, items):
    check(isinstance(data,list) and len(data)==len(ids), "Wrong rating count")
    for r,i in zip(data,ids):
        keys = items[i]["fields"]
        check(isinstance(r,dict), f"Item {i}: expected object")
        check(type(r.get("id")) is int and r["id"]==i, f"Item {i}: wrong ID or order")
        for k in keys:
            check(k in r, f"Item {i}: missing {k}")
            check(type(r[k]) is int and 1<=r[k]<=5, f"Item {i}: invalid {k} score")
        check(isinstance(r.get("reason"),str) and r["reason"].strip(), f"Item {i}: missing reason")
        check(set(r)=={"id","reason",*keys}, f"Item {i}: extra fields")


def request(model, data, ids, items, repair=False):
    system = SYSTEM
    if repair:
        system += "\n严格保留以下输出模板的每个编号、键名、顺序。将0替换为评分，空字符串替换为中文理由。"
        system += json.dumps([dict(id=i,**{k:0 for k in items[i]["fields"]},reason="") for i in ids],ensure_ascii=False)
    blocks = [dict(type="text",text=json.dumps(data,ensure_ascii=False))]
    rows = invoke(blocks,system=system,model=model,timeout=600)
    validate(rows,ids,items)
    return rows


def collect(model, items, send=False):
    ratings = {}
    for ids in batches(items,3 if model==CLOUD[1] else 6):
        data = [dict(id=i, **{k:items[i][k] for k in ("prompt","answer","anchor","fields")}) for i in ids]
        key = digest([model,SYSTEM,data])
        path = ROOT/model/(key+".json")
        if path.exists():
            rows = load(path)
        else:
            check(send, "Missing scores for "+model)
            for attempt in range(3):
                try:
                    repair = attempt>0 or model==CLOUD[1]
                    if attempt==2:
                        rows = []
                        size = 1 if len(ids)==3 else 3
                        for start in range(0,len(ids),size):
                            rows.extend(request(model,data[start:start+size],ids[start:start+size],items,True))
                    else:
                        rows = request(model,data,ids,items,repair)
                    save(ROOT/"formats"/model/path.name,dict(template=repair,split=attempt==2))
                    break
                except (ValueError,subprocess.TimeoutExpired) as exc:
                    print(model, ids[0], str(exc) if isinstance(exc,ValueError) else "timeout", flush=True)
                    if attempt==2:
                        raise
            save(path,rows)
        validate(rows,ids,items)
        ratings.update({row["id"]:{k:v for k,v in row.items() if k!="id"} for row in rows})
        if send:
            print(model,len(ratings),flush=True)
    return [ratings[i] for i in range(len(items))]


def prepare(items):
    plan = dict(source=digest(items), **split(items))
    path = ROOT/"split.json"
    if path.exists():
        check(load(path)==plan,"Changed split")
    else:
        save(path,plan)
    return plan


def local_scores(items):
    scores = []
    for i,item in enumerate(items):
        entry = load(OUT/"ratings"/f"0-{i}.json")
        check(entry["key"]==digest([item,RUBRIC,"qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"]),
              "Stale local rating")
        validate([dict(entry["rating"],id=i)],[i],items)
        scores.append(entry["rating"])
    return scores


def review_rows(items, indices, judges=None):
    rows = []
    for i in indices:
        row = {k:items[i][k] for k in ("prompt","answer","fields")}
        if judges:
            row["ratings"] = {name:ratings[i] for name,ratings in judges.items()}
            row["median"] = {k:sorted(r[i][k] for r in judges.values())[1] for k in row["fields"]}
        rows.append(row)
    return rows


def import_scores(name, export, rows, indices):
    from evalflow.review import DIR
    check(load(DIR/(name+"-items.json"))==rows, "Review inputs changed")
    people = read_review(name,export)
    return {i:{k:int(v) for k,v in r["scores"].items()} for i,r in zip(indices,people,strict=True)}


def compare_scores(items, left, right, indices):
    results = {}
    for k in FIELDS:
        ix = [i for i in indices if k in items[i]["fields"]]
        if ix:
            results[k] = agreement([left[i][k] for i in ix],[right[i][k] for i in ix],
                                   [items[i]["id"] for i in ix])
    return results


def summarize(items, judges, plan, human=None, *, method=None):
    from itertools import combinations
    from scipy.stats import spearmanr
    ids = range(len(items))
    pairs = {a+" / "+b:compare_scores(items,judges[a],judges[b],ids)
             for a,b in combinations(judges,2)}
    length = {}
    for name,ratings in judges.items():
        length[name] = {}
        for k in FIELDS:
            ix = [i for i in ids if k in items[i]["fields"]]
            scores = [ratings[i][k] for i in ix]
            lengths = [len(items[i]["answer"]) for i in ix]
            if len(set(scores))>1 and len(set(lengths))>1:
                length[name][k] = float(spearmanr(lengths,scores).statistic)
    gaps = [max(max(j[i][k] for j in judges.values())-min(j[i][k] for j in judges.values())
                for k in items[i]["fields"]) for i in ids]
    report = dict(pairs=pairs, length_rho=length, count=len(items),
                  large_gap=sum(g>=2 for g in gaps), assisted_gap=sum(gaps[i]>=2 for i in plan["assisted"]))
    if human is not None:
        check(method in ("independent","ai-reviewed"), "Specify the review method")
        check(set(human)==set(plan["blind"]), "Unexpected review indices")
        report[method] = {m:compare_scores(items,human,r,plan["blind"]) for m,r in judges.items()}
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--send-anonymous",action="store_true")
    parser.add_argument("--blind",type=Path)
    parser.add_argument("--review-method",choices=["independent","ai-reviewed"])
    parser.add_argument("--assisted",type=Path)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    check(not args.assisted or args.blind,"Import the first review set first")
    if bool(args.blind)!=bool(args.review_method):
        parser.error("--blind and --review-method must be supplied together")
    items=source()
    plan=prepare(items)
    blind=review_rows(items,plan["blind"])
    form("judge-blind",blind)
    if args.prepare_only:
        return
    judges={LOCAL:local_scores(items)}
    with ThreadPoolExecutor(2) as pool:
        for m,ratings in zip(CLOUD,pool.map(lambda m:collect(m,items,args.send_anonymous),CLOUD)):
            judges[m]=ratings
    assisted=review_rows(items,plan["assisted"],judges)
    form("judge-assisted",assisted)
    people=None
    if args.blind:
        people=import_scores("judge-blind",args.blind,blind,plan["blind"])
    report=summarize(items,judges,plan,people,method=args.review_method)
    if args.assisted:
        edited=import_scores("judge-assisted",args.assisted,assisted,plan["assisted"])
        final=[dict(index=i,method=args.review_method if i in people else "assisted",
                    scores=(people if i in people else edited)[i]) for i in range(len(items))]
        save(ROOT/"reviewed.json",dict(plan=digest(plan),rows=final))
        report["revised"]=sum(edited[i]!=r["median"] for i,r in zip(plan["assisted"],assisted))
    stem="reviewed-summary" if args.assisted else "blind-summary" if args.blind else "summary"
    save(ROOT/(stem+".json"),report)
    save(ROOT/"current.json",dict(stem=stem, summary=digest(report), source=digest(items),
         split=digest(plan), models=list(judges), ratings=digest(judges), rubric=digest(SYSTEM),
         method=args.review_method, reviewed=digest(final) if args.assisted else None))
    print(stem, report["count"], report["large_gap"], report["assisted_gap"])


if __name__=="__main__":
    main()
