"""Recompute ARC accuracy from lm-eval's filtered log likelihoods."""
import argparse
import json
import math
from pathlib import Path

from prepare_samples import identity, read_rows, write_rows


def score(row):
    doc = row["doc"]
    identity(doc, row["doc_id"], "check")
    choices = doc["choices"]["text"]
    gold = doc["choices"]["label"].index(doc["answerKey"])
    scores = [float(pair[0]) for pair in row["filtered_resps"]]
    if len(scores) != len(choices) or not all(map(math.isfinite, scores)):
        raise ValueError("Missing or nonfinite score")
    if str(gold) != str(row["target"]):
        raise ValueError("Target disagrees with label")
    normalized = [s / len(c) for s, c in zip(scores, choices, strict=True)]
    prediction = max(range(len(scores)), key=scores.__getitem__)
    norm_prediction = max(range(len(scores)), key=normalized.__getitem__)
    correct = int(prediction == gold)
    norm_correct = int(norm_prediction == gold)
    return dict(sample_id=doc.get("id"), choices=choices, scores=scores, prediction=prediction,
                gold=gold, correct=correct, upstream_acc=row["acc"], normalized=normalized,
                norm_prediction=norm_prediction, norm_correct=norm_correct,
                matched=correct == row["acc"] and norm_correct == row["acc_norm"])


def validate(rows, manifest, summary):
    expected = {m["sample_id"]: m for m in manifest}
    if not expected or len(expected) != len(manifest):
        raise ValueError("Empty or duplicate manifest")
    results = {}
    for row in rows:
        doc, i = row["doc"], row["doc_id"]
        ref = manifest[0]["dataset_revision"]
        actual = identity(doc, i, ref)
        key = actual["sample_id"]
        if key in results or expected.get(key) != actual:
            raise ValueError(f"Unexpected, repeated or altered sample: {key}")
        result = score(row)
        if not result["matched"]:
            raise ValueError(f"Metric mismatch: {key}")
        result.update(sample_id=key, question=doc["question"], source_index=i)
        results[key] = result
    if results.keys() != expected.keys():
        raise ValueError(f"Missing samples: {expected.keys() - results.keys()}")
    for metric, field in [("acc", "correct"), ("acc_norm", "norm_correct")]:
        mean = sum(r[field] for r in results.values()) / len(results)
        if not math.isclose(mean, summary[metric + ",none"], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Summary mismatch: {metric}")
    return results


def inspect(run, manifest):
    samples, = run.rglob("samples_*.jsonl")
    summary, = run.rglob("results_*.json")
    metrics = json.loads(summary.read_bytes())["results"]["arc_easy_local"]
    rows = read_rows(samples)
    results = validate(rows, read_rows(manifest), metrics)
    for row in rows:
        doc = row["doc"]
        for i, choice in enumerate(doc["choices"]["text"]):
            args = row["arguments"][f"gen_args_{i}"]
            if (args["arg_0"] != f"Question: {doc['question']}\nAnswer:"
                    or args["arg_1"] != " " + choice):
                raise ValueError(f"Unexpected prompt or continuation: {row['doc_id']}")
    return results, metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results, metrics = inspect(args.run, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.output, results.values())
    print(len(results), metrics)
