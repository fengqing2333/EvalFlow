"""Freeze ARC-Easy sample identities independently of model predictions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_rows(path, rows):
    path.write_bytes(b"".join(encode(row) + b"\n" for row in rows))


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def identity(doc, index, revision):
    question = doc.get("question")
    options = doc.get("choices") or {}
    texts, labels = options.get("text"), options.get("label")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question")
    if not texts or len(texts) < 2 or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("choices")
    if (not labels or len(labels) != len(texts) or len(set(labels)) != len(labels)
            or not all(isinstance(k, str) and k.strip() for k in labels)
            or doc.get("answerKey") not in labels):
        raise ValueError("label")
    gold = labels.index(doc["answerKey"])
    return dict(sample_id=doc.get("id") or f"{revision}:test:{index}", source_index=index,
                dataset_revision=revision, split="test", content_hash=sha(encode([question, texts])),
                label_hash=sha(encode(gold)))


def prepare(docs, revision, smoke_indices, size, seed):
    counts = Counter(d.get("id") for d in docs if d.get("id"))
    groups = defaultdict(list)
    rejected = {}
    for i, doc in enumerate(docs):
        try:
            row = identity(doc, i, revision)
            groups[row["content_hash"]].append(row)
        except ValueError as exc:
            rejected[i] = str(exc)
    pool, smoke = [], []
    for rows in groups.values():
        conflict = len({r["label_hash"] for r in rows}) > 1
        used = any(r["source_index"] in smoke_indices for r in rows)
        kept = False
        for row in rows:
            i = row["source_index"]
            if counts[row["sample_id"]] > 1:
                rejected[i] = "duplicate_id"
            elif conflict:
                rejected[i] = "conflicting_labels"
            elif used:
                rejected[i] = "smoke_or_copy"
                if i in smoke_indices:
                    smoke.append(row)
            elif kept:
                rejected[i] = "duplicate_content"
            else:
                pool.append(row)
                kept = True
    if len(smoke) != len(smoke_indices):
        raise ValueError("Invalid smoke set")
    pool.sort(key=lambda r: r["source_index"])
    sample = random.Random(seed).sample(pool, size)
    if len({r["sample_id"] for r in smoke + sample}) != size + len(smoke):
        raise ValueError("ID collision")
    return smoke, sample, rejected


def main():
    import pyarrow.parquet as pq
    import yaml
    import lm_eval

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/pythia_arc_easy.yaml"))
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--output", type=Path, default=Path("artifacts/manifests"))
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_bytes())
    revision = cfg["dataset_revision"]
    source = args.cache / revision / "test-00000-of-00001.parquet"
    docs = pq.read_table(source).to_pylist()
    smoke, sample, excluded = prepare(docs, revision, range(10), cfg["size"], cfg["seed"])
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    task = Path(lm_eval.__file__).parent / "tasks/arc/arc_easy.yaml"
    write_rows(output / "smoke.jsonl", smoke)
    write_rows(output / "manifest.jsonl", sample)
    write_rows(output / "excluded.jsonl", [dict(source_index=i, reason=r)
                                           for i, r in sorted(excluded.items())])
    stats = dict(total=len(docs), exclusions=Counter(excluded.values()), eligible=len(docs)-len(excluded),
                 options=Counter(len(d["choices"]["text"]) for i, d in enumerate(docs) if i not in excluded),
                 seed=cfg["seed"], size=len(sample), task_sha256=sha(task.read_bytes()),
                 dataset_revision=revision, parquet_sha256=sha(source.read_bytes()),
                 manifest_sha256=sha((output / "manifest.jsonl").read_bytes()))
    (output / "quality.json").write_bytes(encode(stats))
    print(stats)


if __name__ == "__main__":
    main()
