"""Immutable text evaluation inputs for the second protocol."""

from pathlib import Path
import yaml
from . import core
from .core import CACHE, check, digest, checksum, load

base = yaml.safe_load(Path("configs/pythia_arc_easy.yaml").read_bytes())
extra = yaml.safe_load(Path("configs/v2.yaml").read_bytes())
models = {
    "410m": dict(sorted(base["revisions"].items(), key=lambda x: int(x[0][4:]))),
    "2.8b": core.LARGE,
    "smol": extra["revisions"],
}
tasks = {"arc_easy": 2366, "hellaswag": 1000, "openbookqa": 500}
root = Path("runs/v2")
out = Path("artifacts/v2")
gpu = Path("runs/gpu.lock")
files = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


def resources(m, s):
    rev = models[m][s]
    path = CACHE / rev
    if m == "2.8b":
        return path / "original", core.WEIGHTS[s]
    if m == "410m":
        return path, {"model.safetensors": base["weight_sha256"][s]}
    info = load(path / "source.json")
    check(info["sha"] == rev, "Bad revision")
    return path, {"model.safetensors": extra["weight_sha256"][s]}


def dataset(t, pilot):
    check(t in tasks, "Unknown task")
    if t != "openbookqa":
        cfg = dict(
            task=t,
            model="410m",
            step="step143000",
            batch=1,
            seed=42,
            shard=50,
            size=10 if pilot else tasks[t],
            smoke=pilot,
            dtype="float16",
        )
        old = core.freeze(cfg)
        return core.adapter(cfg)[0], old["samples"], old["template"]
    import lm_eval
    from lm_eval.api.task import ConfigurableTask

    split = "validation" if pilot else "test"
    path = CACHE / extra["dataset_revision"] / f"{split}-00000-of-00001.parquet"
    check(
        checksum(path)
        == (
            "35370b9cfee8c1ff325ccc74adc434d12c47ca0ac3244aa87f3fa77069285206"
            if pilot
            else "cd5483e366daa230c1c87bbdc512d8b7229f14f6dd04d19fc8b1a3855aaaa8a3"
        ),
        "OpenBookQA checksum",
    )
    template = Path(lm_eval.__file__).parent / "tasks/openbookqa/openbookqa.yaml"
    spec = yaml.safe_load(template.read_bytes())
    spec.update(
        dataset_path="parquet",
        dataset_name=None,
        training_split=None,
        test_split=None if pilot else split,
        validation_split=split if pilot else None,
        dataset_kwargs={"data_files": {split: path.resolve().as_posix()}},
        num_fewshot=0,
    )
    task = ConfigurableTask(config=spec)
    rows = []
    for i, d in enumerate(task.eval_docs):
        c = d["choices"]
        gold = c["label"].index(d["answerKey"].strip())
        prompt = d["question_stem"]
        opts = c["text"]
        check(
            len(set(c["label"])) == len(opts) == 4
            and prompt.strip()
            and all(v.strip() for v in opts)
            and (prompt, opts, gold)
            == (task.doc_to_text(d), task.doc_to_choice(d), int(task.doc_to_target(d))),
            "Bad OpenBookQA row",
        )
        rows.append(
            dict(
                id=d["id"],
                index=i,
                prompt=prompt,
                choices=opts,
                gold=gold,
                content=digest([prompt, opts]),
            )
        )
    check(
        len(rows)
        == len({r["id"] for r in rows})
        == len({r["content"] for r in rows})
        == 500,
        "Duplicate or missing",
    )
    return task, rows[:10] if pilot else rows, checksum(template)


def freeze(m, s, t, pilot, indices=None, source=None):
    path, w = resources(m, s)
    check(w and all(checksum(path / k) == v for k, v in w.items()), "Bad weights")
    if len(w) > 1:
        check(
            set(load(path / "model.safetensors.index.json")["weight_map"].values())
            == set(w)
            and not (path / "model.safetensors").exists(),
            "Shard index",
        )
    task, rows, template = source or dataset(t, pilot)
    if indices is not None:
        rows = [rows[i] for i in indices]
    for r in rows:
        req = task.construct_requests(
            task.eval_docs[r["index"]], r["prompt"], metadata=(t, r["index"], 1)
        )
        check(
            [v.arguments for v in req]
            == [(r["prompt"], " " + o) for o in r["choices"]],
            "Native request mismatch",
        )
    plan = dict(
        version=2,
        model=m,
        step=s,
        task=t,
        pilot=pilot,
        revision=models[m][s],
        weights=w,
        files={f: checksum(path / f) for f in files},
        template=template,
        samples=rows,
        manifest=digest(rows),
        protocol=dict(
            batch=1,
            shard=2 if pilot else 50,
            dtype="float16",
            shots=0,
            ties="first",
            lock=checksum(Path("uv.lock")),
            engine=checksum(Path(__file__)),
            core=checksum(Path(core.__file__)),
            infer=checksum(Path(core.__file__).with_name("engine.py")),
        ),
    )
    return plan, task


def model_for(p):
    import torch
    from lm_eval.models.huggingface import HFLM
    from tokenizers import Tokenizer

    m = p["model"]
    path, _ = resources(m, p["step"])
    tok = path if m == "smol" else CACHE / models["410m"]["step143000"]
    check(
        load(path / "config.json")["model_type"]
        == ("llama" if m == "smol" else "gpt_neox"),
        "Architecture",
    )
    check(
        Tokenizer.from_file(str(path / "tokenizer.json")).to_str()
        == Tokenizer.from_file(str(tok / "tokenizer.json")).to_str(),
        "Tokenizer mismatch",
    )
    torch.cuda.reset_peak_memory_stats()
    model = HFLM(
        pretrained=path.as_posix(),
        tokenizer=tok.as_posix(),
        device="cuda:0",
        batch_size=1,
        dtype=p["protocol"]["dtype"],
        trust_remote_code=False,
        use_safetensors="pytorch_model.bin" not in p["weights"],
    )
    check(
        all(
            x.is_cuda and x.dtype == getattr(torch, p["protocol"]["dtype"])
            for x in model.model.parameters()
        ),
        "Device/dtype",
    )
    check(
        all(
            len(model.tok_encode(r["prompt"] + " " + o)) <= model.max_length
            for r in p["samples"]
            for o in r["choices"]
        ),
        "Context overflow",
    )
    return model, dict(
        tokenizer=digest(
            [model.tokenizer.backend_tokenizer.to_str(), model.prefix_token_id]
        ),
        device=torch.cuda.get_device_name(),
        tensor=digest(model.model.get_input_embeddings().weight[:16].float().tolist()),
    )
