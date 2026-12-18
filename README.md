<div align="center">

# EvalFlow

**大语言模型训练动态评测与可靠性分析系统**

**简体中文** | [English](README.en.md)

[![Version](https://img.shields.io/badge/version-v4.5.2-2563eb.svg)](https://github.com/fengqing2333/EvalFlow/tree/v4.5.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab.svg)](pyproject.toml)
[![CPU checks](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml)

</div>

[复算抽样风险](#复算抽样风险) · [实验设计](#实验设计) · [评分与统计方法](#评分与统计方法) · [单卡工作台](#单卡工作台) · [复现与局限](#复现与局限)

训练团队想用 200 道题筛选检查点。**如果新版的准确率更低，该不该回退？** EvalFlow 对齐两个检查点在同一批题上的预测，找出哪些答案变了，再计算随机抽题导致排名反转的概率。

## 同样抽 200 题，排名反转概率相差多大？

在 ARC-Easy 的 2,366 道题上，Pythia-410M 的 143k 检查点比 10k 和 50k 都好。固定这三次推理结果，每次等概率、无放回抽取 200 题，让两个检查点共用同一子集，得到以下精确概率。

| 训练步数 | 错变对 / 对变错 | 全量准确率差 | 抽样打平 | 抽样排名反转 |
|---|---:|---:|---:|---:|
| 10k → 143k | 302 / 169 | +5.62 个百分点 | 1.14% | **2.44%** |
| 50k → 143k | 167 / 127 | +1.69 个百分点 | 6.54% | **20.72%** |

![Pythia-410M 在 ARC-Easy 上两组检查点的排名反转概率。抽取 500 题时分别为 0.05% 和 9.99%，全量时均为零。](docs/images/sampling-risk.png)

第二组的准确率差估计得更准，平均绝对误差只有 1.90 个百分点，第一组为 2.39。但第二组全量只差 40 道题，约五分之一的 200 题子集会把领先者判成落后者。**如果筛选依据是变化方向，就要单独看方向出错的风险。**

### 复算抽样风险

在仓库根目录运行以下命令。只需 Python 3.11 标准库，无需 GPU、模型权重或题库。

```bash
python scripts/analyze_sampling.py
python -I -S scripts/analyze_sampling.py --all --format csv
```

第一条复算上表。第二条从 [27 组公开配对计数](examples/sampling_counts.json)生成 [126 行结果](docs/sampling-results.csv)，覆盖 50、100、200、500 题及全量，同一规模只计一次。[数学推导与穷举验证](docs/sampling-risk.md)

## 总分不变，模型改答了哪些题？

在 OpenBookQA 上，Pythia-410M 训练到 10k 和 143k 步时都答对了 **90/500（18%）**。按题号对齐后，只有 65 道题两次都答对。

![500 道题中，65 道均对，25 道对变错，25 道错变对，63 道换了错误选项，322 道保留原错误选项。](docs/images/answer-changes.png)

- **正误翻转率为 10%**。25 道题从错变对，另有 25 道从对变错，净变化为零。
- **换项率为 22.6%**。385 道两次都错的题中，63 道换了错误选项，共 113 道题改变了预测。
- **精度会影响这个例子**。上述结果采用 FP16。对三个阶段各 500 题做 FP32 对照，1,500 组预测中有 4 组换项，末期答对数从 90 变为 91。[精度对照记录](docs/validation-v3.md)

## 实验设计

单张 RTX 4070（12 GB），零样本，FP16，batch 1。每个模型使用三个检查点，在固定题目、选项顺序、标签、模板和评分规则下比较。每个模型与任务组合产生一组首末主比较和两组相邻阶段探索比较。

| 模型 | 早期 | 中期 | 末期 |
|---|---:|---:|---:|
| Pythia-410M、Pythia-2.8B | 10,000 | 50,000 | 143,000 |
| SmolLM2-1.7B | 125,000 | 2,500,000 | 5,125,000 |

[ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) 测试集隔离 10 道试跑题后取 2,366 题，[HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) 验证集固定抽取 1,000 题，[OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) 使用 main 测试集全部 500 题。9 个检查点 × 3 个任务，共 **27 个运行条件、34,794 条逐题预测、27 组配对比较**。

![三个模型在三项任务上的原始准确率。各面板按早、中、末三个观测点排列，右侧标注末期百分比。](docs/images/checkpoint-accuracy.png)

横轴按训练阶段等距排列。不同模型的步数不能直接换算成相同的训练量。即使曲线上升，单题也会反复变化。410M 在 ARC-Easy 上有 49 道题呈现 `101`（对、错、对），54 道呈现 `010`（错、对、错）。只看首末两点会漏掉这 103 道题的中间变化。[三阶段轨迹](docs/validation-v3.md)

## 评分与统计方法

**候选续写评分。** 给定题干 $x$，将分隔空格和选项拼成续写 $y$。对它的 $T$ 个 token 累加条件对数概率，只计续写位置。

$$
S(y\mid x)=\sum_{t=1}^{T}\log P(y_t\mid x,y_{<t})
$$

`acc` 取总分最高的选项，`acc_norm` 先把总分除以选项原文的字符数，不计额外的分隔空格。两种规则并列时均取首项。[评分复核代码](src/evalflow/engine.py)

**配对比较。** 在 $N$ 道题中，有 $B$ 道从对变错，另有 $C$ 道从错变对。两次都错但换了选项的题只影响换项率。

$$
\Delta\mathrm{Acc}=\frac{C-B}{N},\qquad \mathrm{FlipRate}=\frac{B+C}{N}
$$

按题配对做 10,000 次有放回 Bootstrap 估计差值的 95% 区间，使用双侧精确 McNemar 检验。对 9 项首末主比较统一做 Holm 校正，其中 7 项提升达到显著性水平 0.05。18 项相邻比较仅用于探索。[配对统计](src/evalflow/analysis.py) · [比较与告警](src/evalflow/results.py)

**精确抽样风险。** 固定历史预测，从 $N$ 道题中等概率、无放回抽取 $n$ 道。样本内的正误变化计数服从多元超几何分布。恰有 $b$ 道从对变错、另有 $c$ 道从错变对的概率为

$$
P(b,c)=\frac{\binom{B}{b}\binom{C}{c}\binom{N-B-C}{n-b-c}}{\binom{N}{n}}
$$

[实现](src/evalflow/sampling.py)按整数累加使 $(C-B)(c-b)<0$ 的组合权重，最后统一除以总组合数。抽样打平单列，全量打平时反转概率无定义。[小规模穷举测试](tests/test_sampling.py)

## 单卡工作台

```mermaid
flowchart LR
    A[Web / CLI] --> B[SQLite 队列]
    B --> C[单卡推理]
    C --> D[分片校验]
    D --> E[配对与轨迹分析]
    E --> F[逐题查看]
    E --> G[离线汇总]
```

| 环节 | 实现与分工 |
|---|---|
| 模型推理 | [Transformers](https://github.com/huggingface/transformers) 加载模型与分词器，[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 提供内置任务定义、候选评分与指标 |
| 实验输入 | EvalFlow [固定版本、校验权重与原生请求](src/evalflow/registry.py)，从候选分数独立复核预测 |
| 执行与恢复 | [任务队列](src/evalflow/jobs.py)与 [Worker 监管](src/evalflow/supervisor.py)管理租约和 GPU 互斥。恢复时核对计划摘要、分片 SHA-256、题序与得分 |
| 分析与展示 | 单阶段查看摘要，双阶段逐题对照，三阶段筛选[正误轨迹](src/evalflow/diagnosis.py)。中英文工作台支持收藏和受控复跑 |

![EvalFlow 工作台中的检查点对照与题目转移统计](docs/images/workbench.png)

### 启动与复现

完整工作台需要 Windows x64、Python 3.11、uv、Node.js 24 和支持 CUDA 的 NVIDIA 显卡。首次安装与下载需要联网。

```powershell
git clone https://github.com/fengqing2333/EvalFlow.git
cd EvalFlow
uv sync --locked --python 3.11 --extra web
npm ci --prefix web
npm run build --prefix web
.venv/Scripts/python scripts/fetch.py
.venv/Scripts/evalflow serve
```

打开[本机工作台](http://127.0.0.1:8787/)，在「新建评测」选择 Pythia-410M 和 ARC-Easy，试跑 10k 与 143k 各 10 题。完整实验还需要其余模型与数据。[完整矩阵准备与运行](docs/workbench.md#完整文本实验) · [自定义 JSONL](docs/workbench.md#自定义题集与实验) · [系统架构](docs/architecture.md)

## 复现与局限

- **证据范围**。公开计数支持抽样概率复算。验证逐题换项、三阶段轨迹及精度差异需要原始运行记录或重新推理。离线演示题与真实汇总分开。运行 `.venv/Scripts/python -m pytest -q` 检查代码与合成故障用例。[复算记录](docs/validation-v4.md) · [CI](.github/workflows/tests.yml)
- **统计边界**。抽样概率只适用于给定题库与固定预测，不能预先保证新检查点的风险。配对区间未覆盖训练随机性。正误轨迹无法单独证明知识获得或遗忘，选择题也无法衡量全部生成能力。
- **扩展实验**。[注册表](configs/models)还收录单阶段 Qwen3-1.7B 和 Qwen3-4B，单独统计。[跨家族](scripts/families.py)与[族内规模](scripts/scale.py)分析依赖本机记录。跨家族差异同时受训练数据、规模和分词器等因素影响。

[核心源码](src/evalflow) · [实验脚本](scripts) · [测试](tests) · [前端](web) · [贡献指南](CONTRIBUTING.md) · [MIT 许可](LICENSE)

模型和数据集遵循各自的上游许可。
