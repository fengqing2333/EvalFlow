"""Freeze dataset identities, reproducible subsets and experiment invariants."""

import json
import random
import re
from pathlib import Path
from filelock import FileLock
from . import jobs as q, registry
from .core import check, checksum, digest, load, save

FIELDS = (
    "id",
    "question",
    "category",
    "explanation",
    "source",
    "license",
    "review_status",
)
TEMPLATE = "Question: {}\nAnswer:"


def validate(text):
    errors, rows, seen, prompts = [], [], {}, {}
    check(0 < len(text) <= 8_000_000, "Empty or oversized JSONL")
    for line, raw in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        try:
            r = json.loads(raw)
            check(isinstance(r, dict), "需要 JSON 对象")
            for field in FIELDS:
                check(
                    isinstance(r.get(field), str) and r[field].strip(), field + " 缺失"
                )
                r[field] = r[field].strip()
            check(len(r["id"]) <= 100, "题号过长")
            opts = r.get("options")
            check(
                isinstance(opts, list)
                and 2 <= len(opts) <= 10
                and all(isinstance(o, str) and o.strip() for o in opts),
                "选项为空或数量异常",
            )
            opts = [s.strip() for s in opts]
            check(len(set(o.casefold() for o in opts)) == len(opts), "重复选项")
            check(
                type(r.get("answer")) is int and 0 <= r["answer"] < len(opts),
                "answer 越界，必须从 0 开始",
            )
            check(
                len(
                    (
                        TEMPLATE.format(r["question"])
                        + " "
                        + max(opts, key=lambda s: len(s.encode()))
                    ).encode()
                )
                <= 2048,
                "输入超出 2048 字节上限",
            )
            check(
                r["review_status"] in ("draft", "approved"),
                "审核状态须为 draft 或 approved",
            )
            key = " ".join(r["question"].casefold().split())
            check(r["id"] not in seen, f"重复题号，见第 {seen.get(r['id'])} 行")
            check(key not in prompts, f"重复或冲突题干，见第 {prompts.get(key)} 行")
            seen[r["id"]] = prompts[key] = line
            rows.append(
                dict(
                    {k: r[k] for k in FIELDS},
                    options=opts,
                    answer=r["answer"],
                    difficulty=str(r.get("difficulty", "未标注")),
                    review_method=str(r.get("review_method", "未注明")),
                )
            )
            if r["review_status"] != "approved":
                errors.append(dict(line=line, reason="草稿未审核，不能冻结"))
        except (ValueError, TypeError) as e:
            errors.append(dict(line=line, reason=str(e)))
    check(rows or errors, "Empty dataset")
    return dict(rows=rows, errors=errors, version=digest(rows), size=len(rows))


def freeze_dataset(name, text, version):
    result = validate(text)
    check(
        not result["errors"] and version == result["version"], "题集有错误或预览已过期"
    )
    check(name.strip() and len(name) <= 60, "Invalid dataset name")
    path = q.out / "datasets" / (version + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_suffix(".lock")):
        if not path.exists():
            save(path, dict(name=name.strip(), **result))
    return dataset(version)


def dataset(version):
    check(re.fullmatch("[a-f0-9]{64}", version), "Unknown dataset")
    path = q.out / "datasets" / (version + ".json")
    check(path.is_file(), "Unknown dataset")
    d = load(path)
    check(
        digest(d["rows"]) == version == d["version"] and len(d["rows"]) == d["size"],
        "Dataset drift",
    )
    return d


def custom(version):
    from lm_eval.api.task import MultipleChoiceTask

    rows = []
    for i, r in enumerate(dataset(version)["rows"]):
        prompt = TEMPLATE.format(r["question"])
        rows.append(
            dict(
                id=r["id"],
                index=i,
                prompt=prompt,
                choices=r["options"],
                gold=r["answer"],
                content=digest([prompt, r["options"]]),
                category=r["category"],
            )
        )

    class Task:
        eval_docs = rows
        construct_requests = MultipleChoiceTask.construct_requests
        process_results = MultipleChoiceTask.process_results

    return Task(), rows, digest(TEMPLATE)


def fingerprint():
    return digest(
        [
            checksum(Path(p))
            for p in (
                "uv.lock",
                __file__,
                registry.__file__,
                q.__file__,
                registry.core.__file__,
                Path(__file__).with_name("engine.py"),
            )
        ]
    )


def design(model, task, stages, size, seed=42, shard=50, dtype="float16", indices=None):
    check(model in registry.models, "Invalid model")
    order = list(registry.models[model])
    check(
        2 <= len(stages) <= 3 and [s for s in order if s in stages] == stages,
        "Invalid stage order",
    )
    n = registry.tasks[task] if task in registry.tasks else dataset(task)["size"]
    check(
        0 < size <= n and 1 <= shard <= 500 and 0 <= seed < 2**32,
        "Invalid size, shard or seed",
    )
    check(
        dtype == "float16" or (model == "410m" and dtype == "float32"),
        "Unsupported precision",
    )
    if indices is None:
        indices = (
            list(range(n))
            if size == n
            else sorted(random.Random(seed).sample(range(n), size))
        )
    check(
        len(indices) == size
        and indices == sorted(set(indices))
        and 0 <= indices[0] <= indices[-1] < n,
        "Invalid subset",
    )
    runs = [[model, s, task] for s in stages]
    cfg = dict(size=size, seed=seed, shard=shard, dtype=dtype, protocol=fingerprint())
    return dict(runs=runs, config=cfg, indices=indices, total=size * len(stages))


def submit(plan, key, mode="experiment", parent=None):
    return q.submit(key, plan["runs"], mode, parent, plan["indices"], plan["config"])


def prepare(job, k):
    cfg = job["config"]
    check(fingerprint() == cfg["protocol"], "Protocol changed since preview")
    m, s, t = job["runs"][k]
    source = None if t in registry.tasks else custom(t)
    plan, task = registry.freeze(m, s, t, False, job["indices"], source)
    plan.update(version=3)
    plan["protocol"].update(
        shard=cfg["shard"],
        dtype=cfg["dtype"],
        seed=cfg["seed"],
        experiment=cfg["protocol"],
    )
    return plan, task
