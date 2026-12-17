"""Immutable text evaluation inputs for the second protocol."""

import re
from pathlib import Path
import yaml
from . import core
from .core import CACHE, check, digest, checksum, load

base = yaml.safe_load(Path("configs/pythia_arc_easy.yaml").read_bytes())
extra = yaml.safe_load(Path("configs/v2.yaml").read_bytes())
MODEL_DIR = Path("configs/models")
ID_PATTERN = r"[a-z0-9][a-z0-9.-]*"
SUBDIR_PATTERN = r"[A-Za-z0-9][A-Za-z0-9/_-]*"
REVISION_PATTERN = r"[0-9a-f]{40}"
SHA_PATTERN = r"[0-9a-f]{64}"
DTYPES = ("float16", "float32", "bfloat16")
TOP_KEYS = {
    "id",
    "name",
    "repo",
    "arch",
    "dtypes",
    "subdir",
    "source_manifest",
    "size_check",
    "tokenizer",
    "steps",
}
STEP_KEYS = {"revision", "files"}
TOKENIZER_KEYS = {"model", "step"}
SIZE_KEYS = {"file", "bytes"}


class StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate mapping keys instead of keeping the last."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            check(
                str(key) not in seen,
                f"duplicate mapping key {key!r} in model registration",
            )
            seen.add(str(key))
        return super().construct_mapping(node, deep)
tasks = {"arc_easy": 2366, "hellaswag": 1000, "openbookqa": 500}
root = Path("runs/v2")
out = Path("artifacts/v2")
gpu = Path("runs/gpu.lock")
files = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
]
# Present in some upstream repos (e.g. Qwen3) and absent in others; when
# present it is fingerprinted, when absent its absence is legitimate.
optional_files = ["special_tokens_map.json"]


def meta_files(path):
    """Model metadata files to fingerprint: required, plus optional ones present."""
    return [*files, *(f for f in optional_files if (path / f).is_file())]


def _field(spec, field, where):
    value = spec.get(field)
    check(isinstance(value, str) and value.strip(), f"{where}: missing {field}")
    return value


def load_specs(directory=MODEL_DIR):
    """Load and validate one model registration per YAML file.

    Each file declares id, name, repo, arch, dtypes and frozen steps
    (revision + weight sha256). Optional keys: subdir, source_manifest,
    size_check and a tokenizer reference to another registered model.
    Stage order is the declared order of the steps mapping; labels must
    carry strictly increasing training-step numbers so pairings cannot
    silently reverse direction. Unknown keys are rejected so a typo can
    not silently disable an integrity check.
    """
    specs = {}
    for path in sorted(Path(directory).glob("*.yaml")):
        where = path.name
        try:
            spec = yaml.load(path.read_bytes(), Loader=StrictLoader)
        except (yaml.YAMLError, ValueError) as e:
            raise ValueError(f"{where}: invalid YAML: {e}") from e
        check(
            isinstance(spec, dict),
            f"{where}: top level must be a mapping",
        )
        mid = _field(spec, "id", where)
        check(
            set(spec) <= TOP_KEYS,
            f"{mid}: unknown keys {sorted(set(spec) - TOP_KEYS)}",
        )
        check(
            re.fullmatch(ID_PATTERN, mid) and mid == path.stem,
            f"{where}: id must be kebab-safe and match the file name",
        )
        check(mid not in specs, f"{where}: duplicate id {mid}")
        _field(spec, "name", mid)
        _field(spec, "repo", mid)
        _field(spec, "arch", mid)
        dtypes = spec.get("dtypes")
        check(
            isinstance(dtypes, list)
            and dtypes
            and len(set(dtypes)) == len(dtypes)
            and all(d in DTYPES for d in dtypes),
            f"{mid}: dtypes must be a non-empty subset of {DTYPES}",
        )
        subdir = spec.get("subdir")
        check(
            subdir is None
            or (
                isinstance(subdir, str)
                and re.fullmatch(SUBDIR_PATTERN, subdir)
            ),
            f"{mid}: subdir must be a safe relative directory",
        )
        check(
            spec.get("source_manifest") in (None, True, False),
            f"{mid}: source_manifest must be boolean",
        )
        size = spec.get("size_check")
        check(
            size is None
            or (
                isinstance(size, dict)
                and set(size) <= SIZE_KEYS
                and isinstance(size.get("file"), str)
                and size.get("file").strip()
                and isinstance(size.get("bytes"), int)
                and not isinstance(size.get("bytes"), bool)
                and size["bytes"] > 0
            ),
            f"{mid}: size_check must be {{file, bytes}}",
        )
        steps = spec.get("steps")
        check(isinstance(steps, dict) and steps, f"{mid}: steps missing")
        last = None
        for label, step in steps.items():
            check(isinstance(step, dict), f"{mid}/{label}: malformed step")
            check(
                set(step) <= STEP_KEYS,
                f"{mid}/{label}: unknown step keys {sorted(set(step) - STEP_KEYS)}",
            )
            num = re.sub(r"\D", "", str(label))
            check(
                num and (last is None or int(num) > last),
                f"{mid}/{label}: stage labels must carry strictly increasing"
                " training-step numbers",
            )
            last = int(num)
            check(
                re.fullmatch(REVISION_PATTERN, str(step.get("revision"))),
                f"{mid}/{label}: revision must be a 40-hex commit",
            )
            entries = step.get("files")
            check(
                isinstance(entries, dict) and entries,
                f"{mid}/{label}: weight files missing",
            )
            for name, sha in entries.items():
                check(
                    isinstance(name, str)
                    and Path(name).name == name
                    and re.fullmatch(SHA_PATTERN, str(sha)),
                    f"{mid}/{label}/{name}: weight entry must be file name and sha256",
                )
        specs[mid] = spec
    check(specs, "No model registered")
    for mid, spec in specs.items():
        tok = spec.get("tokenizer")
        check(
            tok is None
            or (
                isinstance(tok, dict)
                and set(tok) <= TOKENIZER_KEYS
                and tok.get("model") in specs
                and tok.get("step") in specs[tok["model"]]["steps"]
            ),
            f"{mid}: tokenizer reference unresolved",
        )
        size = spec.get("size_check")
        if size is not None:
            check(
                all(size["file"] in step["files"] for step in spec["steps"].values()),
                f"{mid}: size_check file must be a declared weight",
            )
    return specs


SPECS = load_specs()
models = {
    mid: {label: step["revision"] for label, step in spec["steps"].items()}
    for mid, spec in SPECS.items()
}


def resources(m, s):
    spec = SPECS[m]
    step = spec["steps"][s]
    path = CACHE / step["revision"]
    if spec.get("subdir"):
        path = path / spec["subdir"]
    if spec.get("source_manifest"):
        info = load(path / "source.json")
        check(info["sha"] == step["revision"], "Bad revision")
    return path, dict(step["files"])


def tokenizer_path(m):
    """Cache directory of the tokenizer registered for model m, or None for self."""
    tok = SPECS[m].get("tokenizer")
    if tok is None:
        return None
    ref = SPECS[tok["model"]]
    path = CACHE / ref["steps"][tok["step"]]["revision"]
    if ref.get("subdir"):
        path = path / ref["subdir"]
    return path


def size_check(m):
    """Optional exact byte-size integrity check declared by model m."""
    size = SPECS[m].get("size_check")
    return None if size is None else (size["file"], size["bytes"])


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
        files={f: checksum(path / f) for f in meta_files(path)},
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
    spec = SPECS[m]
    path, _ = resources(m, p["step"])
    tok = tokenizer_path(m)
    tok = path if tok is None else tok
    check(
        load(path / "config.json")["model_type"] == spec["arch"],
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
