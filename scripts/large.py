"""Use restored step10000 shards, and the verified medium and final .bin files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil

from evalflow.core import LARGE,WEIGHTS,check
from resources import download
from fetch import verify


def acquire(step):
    meta=Path(f".cache/{step}.json")
    data=json.loads(meta.read_bytes())
    check(data["sha"]==LARGE[step],"Unexpected revision")
    folder=Path(".cache")/data["sha"]/"original"
    folder.mkdir(exist_ok=True)
    required={"config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json",*WEIGHTS[step]}
    if step=="step10000":
        required.add("model.safetensors.index.json")
    for entry in data["siblings"]:
        name=entry["rfilename"]
        if name not in required:
            continue
        path=folder/name
        cached=folder.parent/name
        if not path.exists() or path.stat().st_size!=entry["size"]:
            if cached.exists() and cached.stat().st_size==entry["size"]:
                verify(cached,entry)
                shutil.copyfile(cached,path)
            else:
                download(args.host+"/EleutherAI/pythia-2.8b/resolve/"+data["sha"]+"/"+name,path)
        h=verify(path,entry)
        if name in WEIGHTS[step]:
            check(h==WEIGHTS[step][name],"Unexpected weight digest")
        if name.endswith("index.json"):
            check(h=="183d0c627eaca8fa9c66df2cb641358026702fcc","Unexpected index")
        print(step,name,h,flush=True)
        required.remove(name)
    check(not required,"Missing files")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--host",default="https://huggingface.co")
    args=p.parse_args()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(acquire,LARGE))
