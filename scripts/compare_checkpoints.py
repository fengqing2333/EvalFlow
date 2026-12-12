"""Verify raw runs before measuring paired changes in correctness."""
import argparse
import json
from pathlib import Path

import yaml

from inspect_samples import inspect
from prepare_samples import encode, sha


def transitions(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Need identical nonempty sets")
    groups = {k: [] for k in "ABCD"}
    for key in sorted(left):
        x, y = left[key], right[key]
        code = {(1, 1): "A", (1, 0): "B", (0, 1): "C", (0, 0): "D"}[x["correct"], y["correct"]]
        groups[code].append(key)
    a, b, c, d = map(len, groups.values())
    n = len(left)
    if (a+b+c+d != n or a+b != sum(r["correct"] for r in left.values())
            or a+c != sum(r["correct"] for r in right.values())):
        raise ValueError("Inconsistent transition counts")
    return groups


def load_runs(paths, cfg, manifest):
    runs = {}
    protocol = None
    weights = set()
    for path in paths:
        meta = json.loads((path / "metadata.json").read_bytes())
        step = meta["requested_revision"]
        if step in runs or meta["status"] != "complete":
            raise ValueError("Repeated stage or incomplete run")
        expected = dict(resolved_commit=cfg["revisions"][step], loaded_from=cfg["revisions"][step],
                        config_hash=sha(encode(cfg)), model_name=cfg["model"],
                        sample_manifest_hash=sha(manifest.read_bytes()))
        for k in ("dataset_revision", "task", "batch_size", "dtype", "num_fewshot"):
            expected[k] = cfg[k]
        for k, value in expected.items():
            if meta[k] != value:
                raise ValueError(f"{step}: unexpected {k}")
        condition = [meta[k] for k in ("template_hash", "framework_version", "device",
                                      "tokenizer_fingerprint", "architecture")]
        files = meta["files"].copy()
        weight = files.pop("model.safetensors")
        condition.append(files)
        if weight != cfg["weight_sha256"][step] or files["test-00000-of-00001.parquet"] != cfg["parquet_sha256"]:
            raise ValueError("Wrong weight or data checksum")
        if weight in weights or (protocol is not None and condition != protocol):
            raise ValueError("Repeated weights or changed protocol")
        protocol = condition
        weights.add(weight)
        results, metrics = inspect(path, manifest)
        if len(results) != meta["valid"] or metrics != meta["metrics"]:
            raise ValueError("Run metadata inconsistent with raw logs")
        runs[step] = (results, meta, path)
    if len(runs) < 2:
        raise ValueError("Need at least two runs")
    return runs


def example(key, pair, runs):
    row = runs[pair[0]][0][key]
    lines = [f"#### {key} · test[{row['source_index']}]",
             "", row["question"], "", f"正确选项（从 0 开始）为 {row['gold']}。"]
    for i, choice in enumerate(row["choices"]):
        lines.append(f"- {i} · {choice}")
    for step in pair:
        r = runs[step][0][key]
        first, second = sorted(r["scores"], reverse=True)[:2]
        lines.append(f"- {step} 预测 {r['prediction']}，候选得分 {r['scores']}，前两名分差 {first-second:.6f}")
    lines.extend(["", "可进一步检查候选长度对排序的影响。仅凭两次得分无法确定变化原因。", ""])
    return lines


def report(runs, cfg, manifest, config):
    order = [s for s in ("step10000", "step50000", "step143000") if s in runs]
    quality = json.loads((manifest.parent / "quality.json").read_bytes())
    if quality["manifest_sha256"] != sha(manifest.read_bytes()):
        raise ValueError("Not the frozen formal set")
    lines = ["# Pythia-410M 在 ARC-Easy 上的逐题对照", "",
             f"{cfg['model']} 标准版，test，0-shot，FP32，单卡 batch 1。"
             "使用原生候选续写评分，acc 取总对数概率最大项，acc_norm 除以候选字符数后取最大项。",
             f"数据提交 {cfg['dataset_revision']}，清单 SHA-256 为 {quality['manifest_sha256']}。",
             f"共 {quality['total']} 题，排除 {quality['exclusions']}，"
             f"候选池 {quality['eligible']}，种子 {quality['seed']}，每组计划 {cfg['size']} 题。",
             "", "|阶段|有效题|正确|acc|acc_norm|总秒数|加载秒数|候选评分秒数|峰值 MiB|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for step in order:
        rows, m, _ = runs[step]
        correct = sum(r["correct"] for r in rows.values())
        lines.append(f"|{step}|{len(rows)}|{correct}|{correct/len(rows):.2%}|"
                     f"{m['metrics']['acc_norm,none']:.2%}|{m['seconds']:.2f}|{m['load_seconds']:.2f}|"
                     f"{m['likelihood_seconds']:.2f}|{m['peak_allocated_mib']:.1f}|")
    lines += ["", f"设备 {m['device']}，lm-eval {m['framework_version']}。总耗时含本地校验与加载，"
              "不含下载。加载及候选评分按 CUDA 同步计时，峰值为 PyTorch max_memory_allocated。",
              "", "## 正确性变化", "", "A 持续对，B 对转错，C 错转对，D 持续错。只按 acc 判定。",
              "", "|阶段|N|A|B|C|D|变化（百分点）|变化率|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    cases = []
    pairs = [(order[0], order[-1])]
    if len(order) == 3:
        pairs += list(zip(order, order[1:]))
    for pair in pairs:
        x, y = pair
        groups = transitions(runs[x][0], runs[y][0])
        a, b, c, d = map(len, groups.values())
        n = a+b+c+d
        lines.append(f"|{x} → {y}|{n}|{a}|{b}|{c}|{d}|{100*(c-b)/n:+.2f}|{(b+c)/n:.2%}|")
        cases += [f"## {x} → {y}", ""]
        for code in ("BCD" if b+c+d else "BCDA"):
            cases += [f"### {code} 组 · {len(groups[code])} 题", ""]
            for key in groups[code][:3]:
                cases += example(key, pair, runs)
    lines += ["", "净变化按 (C−B)/N，变化率按 (B+C)/N。仅描述固定子集，不能据此推断训练策略或遗忘。", "",
              "## 运行证据", ""]
    for step in order:
        _, meta, path = runs[step]
        lines += [f"- {step} · {meta['resolved_commit']} · {next(path.rglob('samples_*.jsonl'))}"]
    lines += ["", "## 复现", "", "在项目根目录执行，先按 README 准备依赖及本地文件。", "", "~~~powershell",
              f"uv run --frozen python scripts/prepare_samples.py --config {config} --output {manifest.parent}"]
    for step in cfg["revisions"]:
        if step in runs:
            lines.append(f"uv run --frozen python scripts/evaluate.py {step} formal --config {config} --manifests {manifest.parent}")
    lines += ["~~~", "", "以新运行目录替换下面命令中的原始目录。", "", "~~~powershell",
              f"uv run --frozen python scripts/compare_checkpoints.py --config {config} --manifest {manifest} "
              + " ".join(str(runs[s][2]) for s in order), "~~~", ""]
    return "\n".join(lines + cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--config", type=Path, default=Path("configs/pythia_arc_easy.yaml"))
    p.add_argument("--manifest", type=Path, default=Path("artifacts/manifests/manifest.jsonl"))
    p.add_argument("--output", type=Path, default=Path("artifacts/reports/comparison.md"))
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_bytes())
    runs = load_runs(args.runs, cfg, args.manifest)
    content = report(runs, cfg, args.manifest, args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf8")
    print(content.split("## 运行证据")[0])
