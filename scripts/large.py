"""Use distinct original weight files. Two upstream standalone safetensors share a digest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from resources import download
from fetch import verify

HASHES = {"step10000":"36f0f93d1f5d44ca9c48a602c0788001a36ec10db9d1b84a40b81799d724c4f6",
          "step50000":"73468bb90e734f887b040b8a8175afd9b545b89e26dc9aac06332eaa8dd577c0",
          "step143000":"a294bfcf6ff2c091091d04489a3f1c233b4106d74201e152a01f492d24e6fbaf"}


def acquire(step):
    data=json.loads(Path(f".cache/{step}.json").read_bytes())
    folder=Path(".cache")/data["sha"]/"original"
    folder.mkdir(exist_ok=True)
    for entry in data["siblings"]:
        name=entry["rfilename"]
        if name not in ("config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","pytorch_model.bin"):
            continue
        path=folder/name
        if not path.exists() or path.stat().st_size!=entry["size"]:
            download(args.host+"/EleutherAI/pythia-2.8b/resolve/"+data["sha"]+"/"+name,path)
        h=verify(path,entry)
        if name.endswith(".bin") and h!=HASHES[step]:
            raise ValueError("Mismatch")
        print(step,name,h,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--host",default="https://huggingface.co")
    args=p.parse_args()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(acquire,HASHES))
