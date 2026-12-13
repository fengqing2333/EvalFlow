"""Frozen plans, local files and reproducible identities."""
import hashlib
import json
import random
from pathlib import Path
from importlib.metadata import version

import yaml

ROOT = Path("runs/flow")
CACHE = Path(".cache")
LARGE = {"step10000":"835c7474e2032ea69643f0ade8244a105ec626fd",
         "step50000":"1936c7c2953079ceb4d564e0a01f0086bae5aab5",
         "step143000":"dbe7ae300a54abcdc475a33907b3dff81d25709f"}
WEIGHTS = {
    "step10000": {"model-00001-of-00002.safetensors":"35f6b56457c0067eac1ba6cbd2e9e18e25c58821a885d6d09c7716881d01f53d",
                  "model-00002-of-00002.safetensors":"aed89396c44b2202715d0f83a4af8d993c7c776beeb5c3145069486d6f755a6f"},
    "step50000": {"pytorch_model.bin":"73468bb90e734f887b040b8a8175afd9b545b89e26dc9aac06332eaa8dd577c0"},
    "step143000": {"pytorch_model.bin":"a294bfcf6ff2c091091d04489a3f1c233b4106d74201e152a01f492d24e6fbaf"},
}
HELLA = "218ec52e09a7e7462a5400043bb9a69a41d06b76"


def load(path):
    return json.loads(Path(path).read_bytes())


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_bytes(encode(data))
    temp.replace(path)


def digest(data):
    return hashlib.sha256(encode(data)).hexdigest()


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def source(cfg):
    base = yaml.safe_load(Path("configs/pythia_arc_easy.yaml").read_bytes())
    arc = cfg["task"] == "arc_easy"
    rev = base["dataset_revision"] if arc else HELLA
    file = CACHE/rev/("test-00000-of-00001.parquet" if arc else "validation-00000-of-00001.parquet")
    expected = base["parquet_sha256"] if arc else "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"
    check(checksum(file)==expected, "Dataset changed")
    return rev, file


def adapter(cfg):
    import lm_eval
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.tasks._yaml_loader import load_yaml

    arc = cfg["task"] == "arc_easy"
    _, file = source(cfg)
    folder = Path(lm_eval.__file__).parent/"tasks"/("arc" if arc else "hellaswag")
    task_file = folder/(cfg["task"]+".yaml")
    spec = load_yaml(task_file, resolve_func=True)
    split = "test" if arc else "validation"
    spec.update(dataset_path="parquet", dataset_name=None, training_split=None, validation_split=None if arc else "validation",
                dataset_kwargs={"data_files": {split:file.resolve().as_posix()}},num_fewshot=0)
    return ConfigurableTask(config=spec), digest([checksum(task_file), None if arc else checksum(folder/"utils.py")])


def freeze(cfg):
    check(cfg["task"] in ("arc_easy","hellaswag") and cfg["model"] in ("410m","2.8b")
          and cfg["dtype"] in ("float32","float16","bfloat16")
          and min(cfg["size"],cfg["batch"],cfg["shard"])>0,"Invalid settings")
    base = yaml.safe_load(Path("configs/pythia_arc_easy.yaml").read_bytes())
    commit = (base["revisions"] if cfg["model"]=="410m" else LARGE)[cfg["step"]]
    task, template = adapter(cfg)
    data = task.eval_docs
    from collections import Counter, defaultdict
    pool, seen, labels = [], Counter(), defaultdict(set)
    for i, doc in enumerate(data):
        key = str(doc.get("id",doc.get("ind",i)))
        prompt = task.doc_to_text(doc)
        choices = task.doc_to_choice(doc)
        gold = int(task.doc_to_target(doc))
        check(prompt.strip() and len(choices)>=2 and all(t.strip() for t in choices)
              and 0<=gold<len(choices),f"Invalid source row {i}")
        if cfg.get("alt"):
            prompt="Choose the most plausible completion.\n"+prompt
        h = digest([prompt,choices])
        labels[h].add(gold)
        seen[key]+=1
        pool.append(dict(id=key,index=i,prompt=prompt,choices=choices,gold=gold,
                         content=h,label_hash=digest(gold)))
    used = {x["content"] for x in pool[:10]}
    valid = []
    for row in pool[10:]:
        h = row["content"]
        if seen[row["id"]]==1 and len(labels[h])==1 and h not in used:
            valid.append(row)
            used.add(h)
    rows = random.Random(cfg["seed"]).sample(valid,cfg["size"])
    if cfg.get("smoke"):
        rows=pool[:10]
        check(cfg["size"]==10,"Smoke size must be 10")
    rev,file = source(cfg)
    path=CACHE/commit
    if cfg["model"]=="2.8b":
        path=path/"original"
        weight=WEIGHTS[cfg["step"]]
    else:
        weight={"model.safetensors":base["weight_sha256"][cfg["step"]]}
    files=digest([checksum(path/f) for f in ("config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json")])
    return dict(config=cfg,commit=commit,weight=weight,files=files,dataset=rev,template=template,manifest=digest(rows),
                eligible=len(valid),samples=rows,framework=version("lm-eval"),
                lock=checksum(Path("uv.lock")),engine=checksum(Path(__file__).with_name("engine.py")),
                adapter=checksum(Path(__file__)))


def prepare(config):
    plan=freeze(config)
    rid=digest(plan)[:24]
    path=ROOT/rid/"plan.json"
    if path.exists():
        check(load(path)==plan,"Plan tampered")
    else:
        save(path,plan)
    return rid


def read_plan(rid):
    check(len(rid)==24 and all(c in "0123456789abcdef" for c in rid),"Invalid run ID")
    plan=load(ROOT/rid/"plan.json")
    check(digest(plan)[:24]==rid,"Invalid plan")
    check(digest(plan["samples"])==plan["manifest"],"Manifest mismatch")
    return plan
