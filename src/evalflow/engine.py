"""One process per frozen run, one durable receipt per validated shard."""
from datetime import datetime, timezone
from time import perf_counter
import math
import hashlib
from filelock import FileLock

from .core import ROOT,CACHE,adapter,load,save,check,digest,checksum,read_plan
from pathlib import Path



def recompute(scores, choices, gold):
    check(len(scores)==len(choices)>1 and all(map(math.isfinite,scores)), "Bad scores")
    check(0<=gold<len(choices) and all(choices),"Invalid target")
    pred=max(range(len(scores)),key=scores.__getitem__)
    norm=max(range(len(scores)),key=lambda i:scores[i]/len(choices[i]))
    return dict(prediction=pred,norm_prediction=norm,correct=int(pred==gold),norm_correct=int(norm==gold))


def groups(plan):
    size=plan["config"]["shard"]
    rows=plan["samples"]
    for start in range(0,len(rows),size):
        yield start//size,rows[start:start+size]


def validate_rows(expected, rows):
    index={r["id"]:r for r in expected}
    check(len(index)==len(expected)==len(rows)>0,"Coverage mismatch")
    for r in rows:
        row=index.pop(r["id"],None)
        check(row and all(r.get(k)==v for k,v in row.items()),"Unexpected or altered sample")
        scores=[p[0] for p in r["raw"]]
        result=recompute(scores,row["choices"],row["gold"])
        check(all(r[k]==v for k,v in result.items()) and result["correct"]==r["acc"]
              and result["norm_correct"]==r["acc_norm"],"Score disagreement")


def accepted(rid,n,expected):
    folder=ROOT/rid/str(n)
    receipt=load(folder/"valid.json")
    check(receipt["run"]==rid and receipt["n"]==n,"Foreign shard")
    name=receipt["file"]
    check(Path(name).name==name and name.endswith(".json") and
          (folder/name).resolve().parent==folder.resolve(),"Invalid shard path")
    file=folder/name
    check(checksum(file)==receipt["sha256"],"Damaged shard")
    rows=load(file)
    validate_rows(expected,rows)
    check([x["id"] for x in rows]==[x["id"] for x in expected],"Shard order changed")
    return rows


def collect(rid):
    plan=read_plan(rid)
    rows=[r for n,expected in groups(plan) for r in accepted(rid,n,expected)]
    validate_rows(plan["samples"],rows)
    check(len(rows)==plan["config"]["size"],"Incomplete")
    return rows


def infer(task,model,samples):
    from lm_eval.api.instance import Instance
    reqs=[Instance(request_type="loglikelihood",doc=row,arguments=(row["prompt"]," "+choice),
                   idx=i,metadata=("evalflow",row["index"],1))
          for row in samples for i,choice in enumerate(row["choices"])]
    raw=iter(model.loglikelihood(reqs,disable_tqdm=True))
    result=[]
    for row in samples:
        pairs=[next(raw) for _ in row["choices"]]
        doc=task.eval_docs[row["index"]]
        metrics=task.process_results(doc,pairs)
        result.append(dict(row,raw=pairs,acc=int(metrics["acc"]),acc_norm=int(metrics["acc_norm"]),
                           **recompute([v[0] for v in pairs],row["choices"],row["gold"])))
    check(next(raw,None) is None,"Excess results")
    validate_rows(samples,result)
    return result


def now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def execute(rid, interrupt=None):
    plan=read_plan(rid)
    root=ROOT/rid
    with FileLock("runs/gpu.lock",timeout=0), FileLock(str(root/"run.lock"),timeout=0):
        attempt=now()
        state=dict(run=rid,attempt=attempt,status="running",started=attempt)
        start=perf_counter()
        try:
            save(root/"status.json",state)
            run(plan,state,interrupt)
            rows=collect(rid)
            state.update(status="complete",valid=len(rows),correct=sum(r["correct"] for r in rows))
        except BaseException as exc:
            state.update(status="incomplete",error=repr(exc))
            raise
        finally:
            state.update(seconds=perf_counter()-start,ended=now())
            save(root/(attempt+".json"),state)
            save(root/"status.json",state)
    return state


def run(plan,state,interrupt):
    import torch
    from lm_eval.models.huggingface import HFLM
    rid=state["run"]
    cfg=plan["config"]
    root=ROOT/rid
    check(plan["engine"]==checksum(Path(__file__)) and plan["adapter"]==checksum(Path(__file__).with_name("core.py"))
          and plan["lock"]==checksum(Path("uv.lock")),"Engine or environment changed")
    task,template=adapter(cfg)
    check(template==plan["template"],"Template changed")
    path=CACHE/plan["commit"]
    large=cfg["model"]=="2.8b"
    if large:
        path=path/"original"
    for name,expected in plan["weight"].items():
        check(checksum(path/name)==expected,"Weight checksum mismatch")
    if len(plan["weight"])>1:
        index=path/"model.safetensors.index.json"
        check(hashlib.sha1(f"blob {index.stat().st_size}\0".encode()+index.read_bytes()).hexdigest()=="183d0c627eaca8fa9c66df2cb641358026702fcc","Invalid index digest")
        check(set(load(index)["weight_map"].values())==set(plan["weight"]),"Unexpected shards")
        check(not (path/"model.safetensors").exists(),"Ambiguous standalone checkpoint")
    check(digest([checksum(path/f) for f in ("config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json")])==plan["files"],"Model files changed")
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    # One tokenizer across stages. Some older branches omit prefix token metadata.
    tokenizer=CACHE/"bba6a464f54bbf08fc174cfb351d9794d58af21d"
    from tokenizers import Tokenizer
    check(Tokenizer.from_file(str(path/"tokenizer.json")).to_str()==
          Tokenizer.from_file(str(tokenizer/"tokenizer.json")).to_str(),"Vocabulary mismatch")
    model=HFLM(pretrained=path.as_posix(),tokenizer=tokenizer.as_posix(),device="cuda:0",batch_size=cfg["batch"],
               dtype=cfg["dtype"],use_safetensors="pytorch_model.bin" not in plan["weight"],trust_remote_code=False)
    torch.cuda.synchronize()
    check(Path(model.model.config._name_or_path).resolve()==path.resolve() and
          all(p.is_cuda and p.dtype==getattr(torch,cfg["dtype"]) for p in model.model.parameters()),"Model mismatch")
    check(digest(model.tokenizer.backend_tokenizer.to_str())=="6f45022dafe4413a750f5c0e3357a03c782d35d8f6e337a1355a93da9a61e078"
          and model.prefix_token_id==0,"Unexpected tokenizer")
    state.update(tokenizer_commit=tokenizer.name,load_seconds=perf_counter()-start,device=torch.cuda.get_device_name(),
                 tokenizer=digest(model.tokenizer.backend_tokenizer.to_str()),
                 architecture=[getattr(model.model.config,k) for k in ("hidden_size","num_hidden_layers","num_attention_heads","vocab_size")],
                 tensor=digest(model.model.get_input_embeddings().weight[:16].float().tolist()),
                 reused=[],scored=0,score_seconds=0)
    for n,expected in groups(plan):
        folder=root/str(n)
        if (folder/"valid.json").exists():
            accepted(rid,n,expected)
            state["reused"].append(n)
            continue
        start=perf_counter()
        if interrupt==n:
            save(folder/(state["attempt"]+".partial"),infer(task,model,expected[:1]))
            raise InterruptedError("Simulated interruption during shard")
        rows=infer(task,model,expected)
        torch.cuda.synchronize()
        elapsed=perf_counter()-start
        file=folder/(state["attempt"]+".json")
        save(file,rows)
        validate_rows(expected,load(file))
        save(folder/"valid.json",dict(run=rid,n=n,file=file.name,sha256=checksum(file),seconds=elapsed))
        state.update(scored=state["scored"]+len(rows),score_seconds=state["score_seconds"]+elapsed,
                     peak_mib=torch.cuda.max_memory_allocated()/2**20)
        save(root/"status.json",state)
        print(rid,n,len(rows),round(elapsed,2),flush=True)
