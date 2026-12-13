"""Freeze image conditions, build the human form, and score isolated local trials."""
import argparse
import base64
import io
import random
import re
import hashlib
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from evalflow.core import CACHE,save,load,check,digest,checksum
from evalflow.review import form,read_review
from evalflow.analysis import paired

DATA=CACHE/"f18b0a70359ebfb41f658fd564208d0355b013f4"
MODEL=CACHE/"753c1752602b5e739af7a7fa6947a635051897a3"
OUT=Path("artifacts/vision")


def prepare():
    file,=DATA.glob("test*.parquet")
    check(checksum(file)=="235e92d1f30155266df76bc9f28fc6e4fcb6bec2c6a8c7d67f9086ea6b392a84","Invalid images")
    docs=pq.read_table(file,columns=["image","question","choices","answer","hint"]).to_pylist()
    rng=random.Random(42)
    rows=[]
    images={}
    for i in rng.sample(range(len(docs)),len(docs)):
        d=docs[i]
        if not d["image"] or not d["image"]["bytes"]:
            continue
        raw=d["image"]["bytes"]
        h=hashlib.sha256(raw).hexdigest()
        if h in images:
            continue
        pic=Image.open(io.BytesIO(raw)).convert("RGB")
        images[h]=pic
        opts="\n".join(f"{chr(65+j)}. {v}" for j,v in enumerate(d["choices"]))
        prompt=(d["hint"] or "")+"\n"+d["question"]+"\n"+opts+"\nAnswer with only the correct option letter."
        rows.append(dict(index=i,prompt=prompt.strip(),gold=chr(65+d["answer"]),n=len(d["choices"]),image=h))
        if len(rows)==110:
            break
    check(len(rows)==110,"Insufficient images")
    for part in [rows[:10],rows[10:]]:
        for row,other in zip(part,part[1:]+part[:1]):
            row["wrong"]=other["image"]
            check(row["image"]!=row["wrong"],"Wrong-image collision")
    return rows,images


def page(rows,images):
    items=[]
    for row in rows:
        buf=io.BytesIO()
        images[row["image"]].save(buf,format="PNG")
        items.append(dict(prompt=row["prompt"],fields=["依赖"],image="data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()))
    save(OUT/"plan.json",rows)
    form("vision",items)


def parse(text,n):
    match=re.fullmatch(r"\s*(?:ANSWER\s*:\s*)?(?:\(([A-E])\)|([A-E]))[.。]?\s*",text.upper())
    letter=(match[1] or match[2]) if match else None
    return letter if letter and ord(letter)-65<n else None


def protocol_id(protocol):
    return digest(protocol)[:16]


def trial(rows,images,dest):
    import torch
    from transformers import AutoProcessor,AutoModelForVision2Seq
    check(checksum(MODEL/"model.safetensors")=="d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2","Invalid model")
    processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    processor.image_processor.size={"longest_edge":512}
    model=AutoModelForVision2Seq.from_pretrained(MODEL,dtype=torch.float16,local_files_only=True).eval().cuda()
    protocol=dict(model=MODEL.name,weights=checksum(MODEL/"model.safetensors"),
                  processor=digest([checksum(f) for f in sorted(MODEL.glob("*.json"))]),
                  dtype="float16",edge=512,tokens=8,greedy=True,implementation=checksum(Path(__file__)))
    tag=protocol_id(protocol)
    dest=dest/tag
    save(dest/"protocol.json",protocol)
    results=[]
    for row in rows:
        file=dest/(str(row["index"])+".json")
        if file.exists():
            entry=load(file)
            check(entry["source"]==row,"Source changed")
        else:
            entry=dict(source=row)
            for mode in ("text","image","wrong"):
                pic=None if mode=="text" else images[row[mode]]
                content=[] if pic is None else [{"type":"image"}]
                content.append({"type":"text","text":row["prompt"]})
                chat=processor.apply_chat_template([{"role":"user","content":content}],add_generation_prompt=True,tokenize=False)
                inputs=processor(text=chat,images=None if pic is None else [pic],return_tensors="pt").to("cuda",torch.float16)
                with torch.inference_mode():
                    output=model.generate(**inputs,max_new_tokens=8,do_sample=False)
                text=processor.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True)
                pred=parse(text,row["n"])
                entry[mode]=dict(raw=text,prediction=pred,correct=int(pred==row["gold"]))
            save(file,entry)
        results.append(entry)
        print(len(results),flush=True)
    save(dest.parent/"current.json",dict(tag=tag,protocol=protocol,rows=digest(rows),results=digest(results)))
    return results


def analyze(rows):
    scores={k:[r[k]["correct"] for r in rows] for k in ("image","wrong","text")}
    return dict(count=len(rows),correct={k:sum(v) for k,v in scores.items()},
                invalid={k:sum(r[k]["prediction"] is None for r in rows) for k in scores},
                comparisons={k:paired(scores["text"],scores[k]) for k in ("image","wrong")})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["prepare","smoke","formal"])
    source=p.add_mutually_exclusive_group()
    source.add_argument("--labels",type=Path)
    source.add_argument("--audit",type=Path)
    args=p.parse_args()
    rows,images=prepare()
    if args.mode=="prepare":
        page(rows[10:],images)
    elif args.mode=="smoke":
        save(OUT/"smoke-v2.json",analyze(trial(rows[:10],images,OUT/"pilot-v2")))
    else:
        check(load(OUT/"plan.json")==rows[10:],"Changed manifest")
        if args.audit:
            from annotate import merge
            labels,annotation=merge(rows[10:],args.audit)
        else:
            check(args.labels,"Provide --labels or --audit")
            labels=[r["scores"]["依赖"] for r in read_review("vision",args.labels)]
            annotation=dict(method="human")

        results=trial(rows[10:],images,OUT/"formal")
        save(OUT/"labels.json",labels)
        save(OUT/"report.json",dict(evidence=digest([load(OUT/"formal/current.json"),labels]),annotation=annotation,total=analyze(results),by_label={k:analyze([r for r,t in zip(results,labels) if t==k]) for k in set(labels)}))
