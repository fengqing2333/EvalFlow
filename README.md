# EvalFlow · 大模型评测与分析平台

[![CPU checks](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml/badge.svg)](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml) ![Python 3.11](https://img.shields.io/badge/Python-3.11-356fa4) [![Release](https://img.shields.io/github/v/release/fengqing2333/EvalFlow)](https://github.com/fengqing2333/EvalFlow/releases)

EvalFlow 是一个在单张 GPU 上运行的评测工具，提供本机网页工作台、命令行和离线 HTML 报告。它把不同训练阶段的预测按题目对齐，让你能从准确率变化追到具体题目，检查候选得分、答案变化和运行记录。

**[本机工作台与复现指南](docs/workbench.md)** · **[v1 历史报告](docs/report.html)**

在工作台选择基线和候选检查点，提交后可关闭浏览器。重新打开运行中心能查看分片进度、停止或恢复任务。对照页给出准确率变化、配对区间和逐题选项分数。九项主对照完成后统一计算 Holm 校正。

## v2 实验结果

**[下载 v2 离线交互报告](https://github.com/fengqing2333/EvalFlow/releases/download/v2.0.0/EvalFlow-v2.0.0-Report.html)** · [指标和复现命令](docs/workbench.md)

单卡重跑 27 个条件，共 34,794 条正式预测。以下为同一规格最早和最晚选定检查点的准确率，括号内为百分点变化。

| 模型 | ARC-Easy · 2,366 题 | HellaSwag · 1,000 题 | OpenBookQA · 500 题 |
|---|---|---|---|
| Pythia 410M | 46.41% → 52.03% (+5.62) | 31.4% → 36.2% (+4.8) | 18% → 18% (0) |
| Pythia 2.8B | 53.30% → 64.50% (+11.20) | 36.3% → 46.1% (+9.8) | 16.8% → 23.8% (+7.0) |
| SmolLM2 1.7B | 72.78% → 77.26% (+4.48) | 49.1% → 56.3% (+7.2) | 28.0% → 31.6% (+3.6) |

九组主对照中，七组提升通过 Holm 校正，未触发整体退化告警。OpenBookQA 上，SmolLM2 的提升经校正后 p≈0.095，证据不足。Pythia 410M 两次都答对 90 题，其中 25 题从对变错，另有 25 题从错变对。总分持平仍值得逐题复查。

离线报告展示真实汇总，用清楚标注的模拟分数演示逐题检查。不同模型系列的训练步数不能直接对齐，评测结果无法单独证明某种训练策略的效果。

## v1 历史实验

**[下载 v1.0 离线交互报告](https://github.com/fengqing2333/EvalFlow/releases/download/v1.0.0/EvalFlow-v1.0.0-Report.html)**（下载后用浏览器打开） · [实验结果](docs/results.md) · [完整复现指南](docs/reproduce.md) · [示例配置](configs/experiments/arc.yaml)

## 从一个问题开始

Pythia-410M 在 ARC-Easy 上的准确率从 46.41% 提升到 52.03%。**原来答对的题，有多少后来答错了？**

在报告里选择第 10,000 步和第 143,000 步，可以看到 302 道题由错转对，另有 **169 道由对转错**。两者相抵，模型净答对了 133 道题。公开报告提供分组统计。在本机生成的报告中，点击“对转错”还可以逐题比较各阶段的选项分数。

![EvalFlow 离线报告，展示三个训练阶段的准确率、置信区间和四类逐题转移](docs/preview.png)

[系统架构](docs/architecture.md) · [命令与诊断](docs/usage.md) · [评测方法](docs/methodology.md) · [验收记录](docs/validation.md)

<details>
<summary>查看错误分析、中文裁判和图文评测界面</summary>

![自制示例与候选得分](docs/images/screen2.png)
![三裁判加权 Kappa 和评分分布](docs/images/screen5.png)
![图文输入分组对照](docs/images/screen6.png)

</details>

## 平台能力

| 想回答的问题 | EvalFlow 提供的功能 |
|---|---|
| 两次运行是否可比？ | 固定模型提交、权重摘要、任务模板和样本清单，校验题目顺序 |
| 推理中断怎么办？ | 按分片保存结果，检查完成状态，恢复时只复用通过校验的分片 |
| 分数提升是否稳定？ | 比较原始与长度归一化得分，计算配对 Bootstrap 区间、McNemar 检验和 Holm 校正 |
| 批量推理改变了什么？ | 对比吞吐量、显存峰值、预测变化和候选分差 |
| 模型是否利用图片？ | 在同一批 ScienceQA 题上比较纯文字、原图和错配图，按图片依赖程度分组 |
| 裁判在哪些回答上分歧较大？ | 比较三位裁判的分布、加权 κ 与混淆矩阵，单列 AI 辅助评分与人工审查结果 |

## 评测流程

```mermaid
flowchart LR
    A[YAML 配置] --> B[锁定权重与题目]
    B --> C[分片推理与校验]
    C --> D[逐题配对与统计]
    D --> E[离线 HTML 报告]
    F[中文盲评与三裁判对照] --> E
    G[图文对照与标注复核] --> E
```

主流程使用 Python、Typer 和 PyTorch。[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 提供任务模板与原生评分。EvalFlow 负责[冻结计划](src/evalflow/core.py)、[执行与恢复](src/evalflow/engine.py)、[统计分析](src/evalflow/analysis.py)和[报告生成](src/evalflow/reporting.py)。[中文裁判](scripts/judge.py)、[三裁判对照](scripts/panel.py)与[图文评测](scripts/vision.py)通过独立脚本运行。

## 快速开始

**只查看结果**时，下载 [report.html](docs/report.html) 并在浏览器中打开，无需安装 Python 或下载权重。点击“错误分析”体验 8 道自制演示题，或切换至“模型裁判”和“多模态评测”查看真实统计。

**运行一次评测**时，在仓库根目录使用 PowerShell。已验证环境为 Windows x64、Python 3.11 和 RTX 4070 12 GB。请先安装 uv 和可用的 CUDA 驱动。下载脚本会获取 Pythia-410M 三个阶段的权重和 ARC-Easy 数据。

```powershell
uv sync --locked --python 3.11
.venv/Scripts/python scripts/fetch.py
.venv/Scripts/evalflow doctor
.venv/Scripts/evalflow run --config configs/experiments/arc.yaml
```

示例使用末期权重，以 FP32 评测 200 题，每 50 题保存一个分片。命令会打印运行编号。结果保存在 `runs/flow/`。使用 `status`、`validate` 或 `resume` 配合 `--run-id` 查看进度、复核结果或继续运行。

## 已验证的实验

| 实验 | 范围 | 主要观察 |
|---|---|---|
| 预训练阶段对照 | Pythia 410M 和 2.8B，三个阶段，ARC-Easy 与 HellaSwag | 12 组共 20,196 条预测，四项首末比较均通过 Holm 校正后的 0.05 阈值 |
| 批量推理 | Pythia-2.8B，FP16，200 题 | 批大小从 1 增至 8，评分速度从约 14.3 增至 47.2 题/秒，有 1 题预测改变 |
| 图文对照 | SmolVLM-500M-Instruct，100 题，300 条预测 | 纯文字准确率 50%，原图 65%，错配图 45% |
| 中文裁判 | 30 道中文题、60 条匿名回答 | Qwen2.5-7B、DeepSeek-V4-Pro、GLM-5.4 共 180 份评分，29 条回答至少一个维度相差 2 分或更多 |

[完整结果与统计限制](docs/results.md) · [安装、权重核验、复现命令及上游来源](docs/reproduce.md)

预训练模型评测和本地裁判可离线运行。图文标注可全部由人工完成。启用外部裁判会发送公开问题、参考提示、匿名回答及评分规则。可选的图文机器预标注会将公开题面、选项和原图发送至配置的外部服务。公开报告包含汇总和独立的模拟示例，仓库不提供模型权重、原始题库或个人评分。
