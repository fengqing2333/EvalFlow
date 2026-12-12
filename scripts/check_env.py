import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import yaml

from fetch import verify


def provenance(cfg, step, cache):
    result = {}
    for revision, names in [
        (cfg["dataset_revision"], ["test-00000-of-00001.parquet"]),
        (cfg["revisions"][step], ["model.safetensors", "config.json", "tokenizer.json",
                                  "special_tokens_map.json", "tokenizer_config.json"]),
    ]:
        folder = cache / revision
        source = json.loads((folder / "source.json").read_bytes())
        if source["sha"] != revision:
            raise ValueError("Unexpected source revision")
        files = {Path(e["rfilename"]).name: e for e in source["siblings"]
                 if not e["rfilename"].startswith("ARC-Challenge/")}
        for name in names:
            result[name] = verify(folder / name, files[name])
    if (result["model.safetensors"] != cfg["weight_sha256"][step]
            or result["test-00000-of-00001.parquet"] != cfg["parquet_sha256"]):
        raise ValueError("Frozen checksum mismatch")
    return result


def check(cfg, cache, step):
    import torch
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    tensor = torch.tensor([[2.0]], device="cuda")
    if (tensor @ tensor).item() != 4:
        raise RuntimeError("CUDA matmul failed")
    files = provenance(cfg, step, cache)
    folder = cache / cfg["revisions"][step]
    sample = pq.read_table(cache / cfg["dataset_revision"] / "test-00000-of-00001.parquet").slice(0, 1).to_pylist()[0]
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, dtype=torch.float32
    ).eval().to("cuda")
    if any(not p.is_cuda or p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("Model placement or precision mismatch")
    with torch.inference_mode():
        tokens = tokenizer(sample["question"], return_tensors="pt").to("cuda")
        logits = model(**tokens).logits
        if not logits.is_cuda or not torch.isfinite(logits).all():
            raise RuntimeError("Invalid forward pass")
    return dict(python=platform.python_version(), os=platform.platform(), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), device=str(logits.device), dtype=str(logits.dtype),
                shape=list(logits.shape), sample=sample["id"], files=files,
                requested_revision=step, resolved_commit=cfg["revisions"][step],
                dataset_revision=cfg["dataset_revision"],
                versions={k: version(k) for k in ("torch", "transformers", "datasets", "lm-eval")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/pythia_arc_easy.yaml"))
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--step", default="step143000")
    p.add_argument("--output", type=Path, default=Path("artifacts/environment/check.json"))
    args = p.parse_args()
    result = check(yaml.safe_load(args.config.read_bytes()), args.cache, args.step)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result)
