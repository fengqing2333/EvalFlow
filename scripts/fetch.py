"""Download only public, pinned model and test files. No Hub credentials."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import yaml


def fetch(url, dest):
    subprocess.run(["curl.exe", "-fsSL", "--retry", "3", "--speed-limit","1024","--speed-time","60","-C","-", "-o", str(dest), url], check=True)


def verify(path, entry):
    if "lfs" in entry:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = entry["lfs"]["sha256"]
    else:
        actual = hashlib.sha1(f"blob {path.stat().st_size}\0".encode() + path.read_bytes()).hexdigest()
        expected = entry["blobId"]
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return actual


def download(config, cache, endpoint, metadata_only=False):
    jobs = [("datasets", config["dataset"], "main", config["dataset_revision"])]
    jobs.extend(("models", config["model"], step, sha)
                for step, sha in config["revisions"].items())
    for kind, repo, branch, sha in jobs:
        folder = cache / sha
        folder.mkdir(parents=True, exist_ok=True)
        info = folder / "source.json"
        ref = sha if kind == "datasets" else branch
        if not info.exists(): fetch(f"{endpoint}/api/{kind}/{repo}/revision/{ref}?blobs=true", info)
        data = json.loads(info.read_bytes())
        if data["sha"] != sha:
            raise ValueError(f"Revision changed: {branch}")
        prefix = "datasets/" if kind == "datasets" else ""
        for entry in data["siblings"]:
            name = entry["rfilename"]
            if name not in {"config.json", "tokenizer.json", "tokenizer_config.json",
                            "special_tokens_map.json", "ARC-Easy/test-00000-of-00001.parquet",
                            "main/test-00000-of-00001.parquet","main/validation-00000-of-00001.parquet","model.safetensors"}:
                continue
            if metadata_only and name == "model.safetensors":
                continue
            dest = folder / Path(name).name
            if not dest.exists() or dest.stat().st_size != entry["size"]:
                fetch(f"{endpoint}/{prefix}{repo}/resolve/{sha}/{name}", dest)
            print(branch, name, verify(dest, entry), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--config", type=Path, default=Path("configs/pythia_arc_easy.yaml"))
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--metadata-only", action="store_true")
    args = p.parse_args()
    download(yaml.safe_load(args.config.read_bytes()), args.cache, args.endpoint, args.metadata_only)
