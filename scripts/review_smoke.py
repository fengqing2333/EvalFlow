"""Make a local worked example and check --limit against explicit selection."""
import argparse
import json
from pathlib import Path

from inspect_samples import inspect
from prepare_samples import read_rows


def review(first, manifest, replay=None):
    rows, metrics = inspect(first, manifest)
    raw = next(first.rglob("samples_*.jsonl"))
    records = {r["doc"]["id"]: r for r in read_rows(raw)}
    lines = ["# ARC-Easy 试跑复算", "", f"原始逐题文件 {raw}，原始汇总 {next(first.rglob('results_*.json'))}。",
             "doc.question 为题面，doc.choices.text 给出候选顺序，answerKey 在 choices.label 中的下标为正确答案。",
             "arguments 记录题干模板与带前导空格的候选续写。模型在已知前缀下逐 token 计算条件概率，"
             "续写部分的对数概率相加得到候选分数。无需生成答案字母。",
             "resps 记录原始输出，filtered_resps[i][0] 是过滤后的第 i 项得分。"
             "取最高分，并列取第一项。acc_norm 先除以原始选项字符数。下标均从 0 开始。",
             "", f"逐题吻合 {len(rows)}/{len(rows)}，acc = {sum(r['correct'] for r in rows.values())}"
             f"/{len(rows)} = {metrics['acc,none']}，acc_norm = {metrics['acc_norm,none']}。", ""]
    selected = []
    for label, test in [("答对", lambda r: r["correct"]), ("答错", lambda r: not r["correct"]),
                        ("归一化改变预测", lambda r: r["prediction"] != r["norm_prediction"])]:
        keys = [k for k, r in rows.items() if test(r)]
        if not keys:
            lines.append(f"本批未出现{label}的情况。")
        elif keys[0] not in selected:
            selected.append(keys[0])
    selected.extend(k for k in rows if k not in selected)
    for key in selected[:3]:
        r, raw_row = rows[key], records[key]
        lines += ["", f"## {key} · test[{r['source_index']}]", "", r["question"], "",
                  f"标签 {raw_row['doc']['answerKey']} → {r['gold']}，过滤器 {raw_row['filter']}。", "",
                  "|下标|候选项|对数概率和|字符数|相除结果|", "|---|---|---:|---:|---:|"]
        for i, c in enumerate(r["choices"]):
            lines.append(f"|{i}|{c}|{r['scores'][i]}|{len(c)}|{r['normalized'][i]:.7f}|")
        lines += ["", f"原始最高分下标 {r['prediction']}，与标签比较得 acc={r['correct']}。"
                  f"归一化最高分下标 {r['norm_prediction']}，acc_norm={r['norm_correct']}。"]
    if replay:
        other, other_metrics = inspect(replay, manifest)
        delta = max(abs(x-y) for k in rows for x, y in zip(rows[k]["scores"], other[k]["scores"], strict=True))
        changed = sum(rows[k]["prediction"] != other[k]["prediction"] for k in rows)
        lines += ["", "## 显式下标复跑", "", f"复跑目录 {replay}。最大绝对分差 {delta}，预测变化 {changed} 题。",
                  f"复跑 acc = {other_metrics['acc,none']}，acc_norm = {other_metrics['acc_norm,none']}。"]
        if changed or delta > 1e-5:
            raise ValueError(lines[-2])
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--manifest", type=Path, default=Path("artifacts/manifests/smoke.jsonl"))
    p.add_argument("--output", type=Path, default=Path("artifacts/validation/review.md"))
    args = p.parse_args()
    content = review(args.run, args.manifest, args.replay)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf8")
    print(content)
