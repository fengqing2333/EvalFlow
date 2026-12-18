<div align="center">

# EvalFlow

**面向大语言模型训练检查点的单卡评测系统，支持逐题对照与抽样风险分析**

**简体中文** | [English](README.en.md)

[![Version](https://img.shields.io/badge/version-v4.5.2-2563eb.svg)](https://github.com/fengqing2333/EvalFlow/tree/v4.5.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab.svg)](pyproject.toml)
[![CPU checks](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml)

</div>

---

EvalFlow 在固定题目、选项顺序和评分规则的条件下运行多选题评测，保存每个候选答案的对数似然。研究者可以逐题比较不同训练阶段的预测，也可以计算抽取部分题目时，两个检查点的排名与全量结果相反的概率。

[用 CPU 复算抽样风险](#用-cpu-复算公开结果) · [启动工作台](#启动本地工作台) · [系统架构](docs/architecture.md) · [评测协议](docs/workbench.md#完整文本实验)

## 两次准确率都是 18%，哪些题的答案变了？

Pythia-410M 在 OpenBookQA 的 500 道题上，训练到 1 万步和 14.3 万步时都答对了 **90 道**。其中，两次都答对的只有 65 道。

| 早期 → 末期 | 末期答对 | 末期答错 |
|---|---:|---:|
| 早期答对 | 65 | 25 |
| 早期答错 | 25 | 385 |

25 道题从错变对，另有 25 道从对变错。总分没变，**10% 的题目发生了正误翻转**。这组结果采用零样本、FP16、batch 1，按候选续写的总对数似然评分。仅凭正误变化无法判断模型是否获得或遗忘了知识。

## 一次评测如何运行

1. **固定输入。** 指定模型版本并校验权重，冻结题目 ID、选项、标签和提示模板。
2. **为每个候选评分。** EvalFlow 按 [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 的任务定义构造请求，由其 HF 后端计算续写对数似然，再从得分独立复核预测。原始准确率取总分最高项，`acc_norm` 先除以候选文本的字符数，不计额外拼接的分隔空格。并列取第一项。
3. **单卡执行与恢复。** 后台进程串行处理队列。任务恢复时，先核对实验计划，再逐片验证校验值和预测内容，复用通过检查的分片。
4. **检查结果。** 单个检查点给出得分摘要，两个检查点支持逐题配对，三个检查点还能查看正误轨迹。例如 `101` 表示早期答对、中期答错、末期重新答对。中英文工作台支持筛选题目和查看候选得分。

![EvalFlow 实验总览。第一行右侧的 OpenBookQA 对照中，两次准确率均为 18%，对变错和错变对各 25 题。](docs/images/workbench.png)

---

## 快速开始

克隆仓库后，可以[启动本地工作台](#启动本地工作台)运行模型，也可以[用 CPU 复算公开结果](#用-cpu-复算公开结果)。

```bash
git clone https://github.com/fengqing2333/EvalFlow.git
cd EvalFlow
```

### 用 CPU 复算公开结果

只需 Python 3.11，无需安装第三方依赖、下载模型或准备题集。以下命令从公开的配对计数复算两个对照。

```bash
python scripts/analyze_sampling.py
```

以 Pythia-410M 在 ARC-Easy 上的历史预测为例，从 2,366 道题中等概率、无放回抽取 **200 道题**，两个检查点共用同一批题目。

| 训练步数 | 错变对 | 对变错 | 全量准确率变化 | 抽样打平概率 | 方向反转概率 |
|:---|---:|---:|---:|---:|---:|
| 10k → 143k | 302 | 169 | +5.62 个百分点 | 1.14% | **2.44%** |
| 50k → 143k | 167 | 127 | +1.69 个百分点 | 6.54% | **20.72%** |

从 50k 到 143k 步，模型在完整题集上净增 40 道正确答案。若只看 200 题，约五分之一的子集会显示准确率下降。这里的概率只描述固定历史预测下的抽样波动。

[算法实现](src/evalflow/sampling.py) · [穷举测试](tests/test_sampling.py) · [完整结果 CSV](docs/sampling-results.csv) · [计算方法与限制](docs/sampling-risk.md)

---

### 启动本地工作台

完整工作台目前**仅支持 Windows x64**：`pyproject.toml` 将 uv 环境限定为 `win32 / AMD64`，Linux 和 macOS 暂不支持；[用 CPU 复算公开结果](#用-cpu-复算公开结果)的路径则不限平台。此外还需要 Python 3.11、[uv](https://docs.astral.sh/uv/)、[Node.js 24](https://nodejs.org/) 和支持 CUDA 的 NVIDIA 显卡。首次运行需联网下载依赖、Pythia-410M 权重和 ARC-Easy 题集。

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

---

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

---

## 实验边界与扩展

上表对应历史三模型实验：27 个评测条件已在代码中固化为版本化清单，命令行入口、工作台接口、重新汇总与审计共用同一份，后加入的注册模型不会改变它。注册表还收录了单阶段的 Qwen3-1.7B 和 Qwen3-4B，其预测单独统计，不计入上述 34,794 条。[跨家族比较](scripts/families.py)与[族内规模分析](scripts/scale.py)需要本机运行记录。

公开计数可以复算抽样概率。还原逐题预测需要原始运行记录或重新推理。接入兼容模型时，需准备本机资源，并在[模型注册表](configs/models)声明版本、权重摘要、架构、精度和分词器。工作台也支持[导入自定义 JSONL 单选题](docs/workbench.md#自定义题集与实验)。

---

## 开发与验证

安装工作台依赖后，在仓库根目录运行测试。

```powershell
.venv/Scripts/python -m pytest -q
```

| 模块 | 源码 | 说明 |
|:---|:---|:---|
| 任务调度与恢复 | [jobs.py](src/evalflow/jobs.py) · [supervisor.py](src/evalflow/supervisor.py) | [系统架构](docs/architecture.md) |
| 检查点对照 | [results.py](src/evalflow/results.py) · [diagnosis.py](src/evalflow/diagnosis.py) | [轨迹与精度实验](docs/validation-v3.md) |
| 抽样风险 | [sampling.py](src/evalflow/sampling.py) · [analyze_sampling.py](scripts/analyze_sampling.py) | [复现记录](docs/validation-v4.md) · [数据与命令行测试](tests/test_sampling_data.py) |

EvalFlow 使用 [EleutherAI 的 lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 构造评测请求并计算底层候选得分；题集与协议冻结、分片恢复、逐题独立复核、配对与轨迹统计、抽样风险计算由本仓库实现。

---

## 仓库目录结构

```text
EvalFlow/
├── .github/workflows/           # CPU 自动化检查（tests.yml）
├── configs/                     # 模型注册表（models/）与实验、题集配置（experiments/）
├── docs/                        # 工作台指南、架构说明、验证记录与界面截图
├── examples/                    # 公开抽样配对计数（sampling_counts.json）
├── scripts/                     # 评测、复算、审计与环境检查脚本
├── src/evalflow/                # 核心库（registry / jobs / results / diagnosis / sampling / server 等）
├── tests/                       # pytest 回归测试（含抽样穷举测试）
├── web/                         # 工作台前端（Vite + TypeScript）
├── CONTRIBUTING.md              # 贡献与复现规范
├── LICENSE                      # MIT 开源许可证
├── pyproject.toml               # 项目元数据与依赖锁定
└── uv.lock                      # uv 锁文件
```

模型权重与题集缓存（`.cache/`）、运行产物（`runs/`、`artifacts/`）与本地导入数据（`data/raw/`）不纳入 Git 版本控制，由脚本在首次运行时下载或生成。

---

## 贡献与开源许可

- **贡献指南**：欢迎提交问题、建议和代码，开始之前请阅读[贡献指南](CONTRIBUTING.md)，其中说明了开发环境搭建、提交流程、提交信息格式、测试要求以及数据和隐私约定。
- **开源许可**：本项目采用 [MIT License](LICENSE) 开源。