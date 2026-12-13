<h1 align="center">EvalFlow</h1>

<p align="center"><strong>大语言模型训练检查点评测与逐题分析</strong></p>

<p align="center">
  <a href="https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml"><img alt="CPU checks" src="https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/fengqing2333/EvalFlow/tree/v4.0.0"><img alt="Version 4.0.0" src="https://img.shields.io/badge/version-4.0.0-2563eb"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776ab">
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#本地工作台">本地工作台</a> ·
  <a href="docs/sampling-risk.md">抽样分析</a> ·
  <a href="docs/architecture.md">系统架构</a> ·
  <a href="docs/validation-v4.md">复现记录</a>
</p>

EvalFlow 在同一组选择题上比较同一模型的多个训练检查点。它记录每道题的预测和候选得分，将准确率变化拆成**由错变对**和**由对变错**两部分，并计算只评测部分题目时排名反转的概率。

## 快速开始

用 Python 3.11 从公开汇总计数复算两个检查点对照。仅使用标准库，无需 GPU、模型权重或原始题集。

```bash
git clone https://github.com/fengqing2333/EvalFlow.git
cd EvalFlow
python scripts/analyze_sampling.py
```

### 示例结果

Pythia-410M 在 ARC-Easy 的 2,366 道题上评测。每组对照从中等概率、无放回抽取 **200 道题**，两个检查点使用同一子集。

| 训练步数 | 错变对 | 对变错 | 全量准确率变化 | 抽样打平概率 | 方向反转概率 |
|:---|---:|---:|---:|---:|---:|
| 10k → 143k | 302 | 169 | +5.62 个百分点 | 1.14% | **2.44%** |
| 50k → 143k | 167 | 127 | +1.69 个百分点 | 6.54% | **20.72%** |

从 50k 到 143k 步，模型在完整题集上净增 40 道正确答案。若只看 200 题，约五分之一的子集会显示准确率下降。这里的概率只描述固定历史预测下的抽样波动。

[算法实现](src/evalflow/sampling.py) · [穷举测试](tests/test_sampling.py) · [完整结果 CSV](docs/sampling-results.csv) · [计算方法与限制](docs/sampling-risk.md)

## 本地工作台

![EvalFlow 工作台中的模型、任务和训练阶段对照](docs/images/workbench.png)

- **配对评测**　固定题集、选项顺序和评分协议，比较两个或三个检查点。支持导入自定义 JSONL 单选题。
- **逐题追溯**　按正误变化筛选题目，查看各选项得分。例如，`101` 表示早期答对、中期答错、末期重新答对。
- **中断恢复**　单卡串行执行任务。恢复时校验已完成的分片，只复用通过校验的结果。

### 安装与运行

完整工作台使用 Windows x64、Python 3.11、[uv](https://docs.astral.sh/uv/)、[Node.js 24](https://nodejs.org/) 和支持 CUDA 的 NVIDIA 显卡。首次运行需联网下载依赖、Pythia-410M 权重和 ARC-Easy 题集。

在仓库根目录打开 PowerShell，运行以下命令。

```powershell
uv sync --locked --python 3.11 --extra web
npm ci --prefix web
npm run build --prefix web
.venv/Scripts/python scripts/fetch.py
.venv/Scripts/evalflow serve
```

打开 [本地工作台](http://127.0.0.1:8787/)，进入 **新建评测 → 两阶段试跑**，选择 Pythia-410M 和 ARC-Easy。用 `step10000` 和 `step143000` 各评测 10 题，完成后在 **对照分析** 中查看 20 条预测。

自定义题集、完整实验配置和导出说明见[工作台指南](docs/workbench.md)。本机证据文件包含题目和逐题得分，对外分享请使用公开汇总。

## 实验覆盖范围

| 模型 | 训练步数 |
|:---|:---|
| Pythia-410M、Pythia-2.8B | 10,000 · 50,000 · 143,000 |
| SmolLM2-1.7B | 125,000 · 2,500,000 · 5,125,000 |

每个模型分别评测 ARC-Easy（2,366 题）、HellaSwag（固定子集 1,000 题）和 OpenBookQA（500 题）。共 **34,794 条预测、27 组检查点对照**。各模型在自己的训练序列内比较。

从[公开计数](examples/sampling_counts.json)生成全部 126 行结果，包含 50、100、200、500 题及全量抽样。重复的抽样规模只计算一次。

```bash
python scripts/analyze_sampling.py --all --format csv
```

## 开发与验证

安装工作台依赖后，在仓库根目录运行测试。

```powershell
.venv/Scripts/python -m pytest -q
```

| 模块 | 源码 | 说明 |
|:---|:---|:---|
| 任务调度与恢复 | [jobs.py](src/evalflow/jobs.py) · [supervisor.py](src/evalflow/supervisor.py) | [系统架构](docs/architecture.md) |
| 检查点对照 | [results.py](src/evalflow/results.py) · [diagnosis.py](src/evalflow/diagnosis.py) | [轨迹与精度实验](docs/validation-v3.md) |
| 抽样风险 | [sampling.py](src/evalflow/sampling.py) · [analyze_sampling.py](scripts/analyze_sampling.py) | [数据与命令行测试](tests/test_sampling_data.py) |

EvalFlow 使用 [EleutherAI 的 lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 构造评测请求并计算指标。题集冻结、分片恢复、配对校验、变化轨迹和抽样风险计算由本仓库实现。
