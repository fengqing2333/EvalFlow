"""One isolated CLI invocation per process, with local ARC data and CUDA telemetry."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import subprocess
from time import perf_counter

import yaml

from check_env import provenance
from inspect_samples import inspect
from prepare_samples import encode, read_rows, sha, write_rows


def now():
    return datetime.now(timezone.utc).isoformat()


def instrument(meta, folder):
    import torch
    from lm_eval.models.huggingface import HFLM

    init, likelihood = HFLM.__init__, HFLM.loglikelihood

    def measured_init(self, *args, **kwargs):
        start = perf_counter()
        init(self, *args, **kwargs)
        torch.cuda.synchronize()
        meta["load_seconds"] = perf_counter() - start
        model = self.model
        if Path(model.config._name_or_path).resolve() != folder.resolve():
            raise ValueError("Wrong model loaded")
        if any(p.dtype != torch.float32 or not p.is_cuda for p in model.parameters()):
            raise ValueError("Expected CUDA FP32")
        meta["loaded_from"] = folder.name
        meta["device"] = torch.cuda.get_device_name()
        meta["tokenizer_fingerprint"] = sha(self.tokenizer.backend_tokenizer.to_str().encode())

    def measured_likelihood(self, *args, **kwargs):
        torch.cuda.synchronize()
        start = perf_counter()
        result = likelihood(self, *args, **kwargs)
        torch.cuda.synchronize()
        meta["likelihood_seconds"] = perf_counter() - start
        return result

    HFLM.__init__, HFLM.loglikelihood = measured_init, measured_likelihood
    torch.cuda.reset_peak_memory_stats()


def evaluate(args):
    cfg = yaml.safe_load(args.config.read_bytes())
    if (cfg["task"], cfg["split"], cfg["dtype"], cfg["num_fewshot"], cfg["batch_size"]) != (
            "arc_easy", "test", "float32", 0, 1):
        raise ValueError("Unsupported evaluation protocol")
    step = args.step
    revision = cfg["revisions"][step]
    folder = args.cache / revision
    smoke = args.mode != "formal"
    manifest = args.manifests / ("smoke.jsonl" if smoke else "manifest.jsonl")
    indices = sorted(row["source_index"] for row in read_rows(manifest))
    if len(set(indices)) != (10 if smoke else cfg["size"]):
        raise ValueError("Unexpected sample indices")
    if smoke and indices != list(range(10)):
        raise ValueError("Expected first ten examples")
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + args.mode
    out = args.output / ("smoke" if smoke else "experiment_001") / step / name
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    meta = dict(run_id=name, model_name=cfg["model"], requested_revision=step,
                resolved_commit=revision, task=cfg["task"], dataset_revision=cfg["dataset_revision"],
                sample_manifest_hash=sha(manifest.read_bytes()), dtype=cfg["dtype"],
                batch_size=cfg["batch_size"], num_fewshot=cfg["num_fewshot"],
                framework_version=version("lm-eval"), start_time=now(), status="failed",
                config_hash=sha(encode(cfg)), command=sys.argv.copy())
    meta["code_revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta["source_hashes"] = {f.name: sha(f.read_bytes()) for f in Path(__file__).parent.glob("*.py")}
    start = perf_counter()
    try:
        os.environ.update(HF_HOME=str(args.cache.resolve() / "hf"), HF_HUB_OFFLINE="1",
                          HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        import lm_eval
        import torch
        from lm_eval.__main__ import cli_evaluate

        files = provenance(cfg, step, args.cache)
        meta.update(files=files, architecture=files["config.json"])
        raw = (Path(lm_eval.__file__).parent / "tasks/arc/arc_easy.yaml").read_bytes()
        meta["template_hash"] = sha(raw)
        task = yaml.safe_load(raw)
        parquet = args.cache / cfg["dataset_revision"] / "test-00000-of-00001.parquet"
        if not smoke:
            quality = json.loads((args.manifests / "quality.json").read_bytes())
            if (quality["manifest_sha256"] != meta["sample_manifest_hash"]
                    or quality["task_sha256"] != sha(raw) or quality["parquet_sha256"] != sha(parquet.read_bytes())):
                raise ValueError("Manifest, task or dataset changed")
        task.update(task="arc_easy_local", dataset_path="parquet", dataset_name=None,
                    training_split=None, validation_split=None,
                    dataset_kwargs={"data_files": {"test": parquet.resolve().as_posix()}})
        local = out / "task"
        local.mkdir()
        (local / "arc_easy_local.yaml").write_text(yaml.safe_dump(task), encoding="utf8")
        select = (["--limit", "10"] if args.mode == "limit" else
                  ["--samples", json.dumps({"arc_easy_local": indices})])
        sys.argv = ["lm-eval", "run", "--model", "hf", "--model_args",
                    f"pretrained={folder.as_posix()}", "dtype=float32", f"revision={revision}",
                    "--include_path", str(local), "--tasks", "arc_easy_local", "--device", "cuda:0",
                    "--batch_size", "1", "--num_fewshot", "0", "--log_samples",
                    "--output_path", str(out / "raw"), *select]
        meta["cli"] = sys.argv
        instrument(meta, folder)
        cli_evaluate()
        meta["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        results, metrics = inspect(out, manifest)
        dest = args.validation / name
        dest.mkdir(parents=True, exist_ok=False)
        write_rows(dest / "checked.jsonl", results.values())
        meta.update(metrics=metrics, valid=len(results), status="complete")
        print(name, len(results), metrics)
    finally:
        meta.update(end_time=now(), seconds=perf_counter() - start)
        (out / "metadata.json").write_bytes(encode(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step")
    p.add_argument("mode", choices=["limit", "smoke", "formal"])
    p.add_argument("--config", type=Path, default=Path("configs/pythia_arc_easy.yaml"))
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--manifests", type=Path, default=Path("artifacts/manifests"))
    p.add_argument("--validation", type=Path, default=Path("artifacts/validation"))
    p.add_argument("--output", type=Path, default=Path("runs"))
    evaluate(p.parse_args())
