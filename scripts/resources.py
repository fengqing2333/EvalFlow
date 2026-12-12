"""Cache selected public files by commit. Download data only, never execute repository code."""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch import verify

SOURCES = {
    "hella": ("datasets/Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76"),
    "questions": ("datasets/GeneZC/MT-Bench-ZH", "7c9d4ec30338c6ca292cb4d97e357c64d54a6af9"),
    "science": ("datasets/derek-thomas/ScienceQA", "f18b0a70359ebfb41f658fd564208d0355b013f4"),
    "vision": ("models/HuggingFaceTB/SmolVLM-500M-Instruct", "753c1752602b5e739af7a7fa6947a635051897a3"),
    "judge": ("models/Qwen/Qwen2.5-7B-Instruct-GGUF", "bb5d59e06d9551d752d08b292a50eb208b07ab1f"),
    **{s: ("models/EleutherAI/pythia-2.8b", s) for s in ("step10000","step50000","step143000")},
    "1.5B": ("models/Qwen/Qwen2.5-1.5B-Instruct","989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "3B": ("models/Qwen/Qwen2.5-3B-Instruct","aa8e72537993ba99e69dfaafa59ed015b17504d1"),
}


def download(url, dest):
    subprocess.run(["curl.exe", "-fsSL", "--retry", "4", "--speed-limit", "512",
                    "--speed-time", "60", "-C", "-", "-o", str(dest), url], check=True)


def acquire(key, host):
    repo, ref = SOURCES[key]
    info = Path(".cache") / (key + ".json")
    if not info.exists():
        download(f"{host}/api/{repo}/revision/{ref}?blobs=true", info)
    obj = json.loads(info.read_bytes())
    sha = obj["sha"]
    if len(ref) == 40 and sha != ref:
        raise ValueError(key)
    print(key, sha, flush=True)
    folder = Path(".cache") / sha
    folder.mkdir(exist_ok=True)
    (folder / "source.json").write_bytes(info.read_bytes())
    if key.startswith("step"):
        from evalflow.core import LARGE
        if sha != LARGE[key]:
            raise ValueError("Checkpoint revision changed")
        return
    for entry in obj["siblings"]:
        name = entry["rfilename"]
        if repo.startswith("datasets/"):
            if not name.startswith(("data/test-", "data/validation-", "data/mt_bench_zh/question.jsonl")):
                continue
            if key == "hella" and "validation-" not in name or key == "science" and "test-" not in name:
                continue
        elif "/" in name or not (name.endswith((".json", ".txt", ".safetensors")) or "q4_k_m-" in name):
            continue
        dest = folder / Path(name).name
        if not dest.exists() or dest.stat().st_size != entry["size"]:
            download(f"{host}/{repo.removeprefix('models/')}/resolve/{sha}/{name}", dest)
        print(key, name, verify(dest, entry), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="https://huggingface.co")
    parser.add_argument("keys", nargs="+", choices=list(SOURCES))
    args = parser.parse_args()
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(acquire, k, args.host) for k in args.keys]
        for job in jobs:
            job.result()
