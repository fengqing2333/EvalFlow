<div align="center">

# EvalFlow

**本地大语言模型评测工作台：比较同一模型在不同训练阶段的表现**

**简体中文** | [English](README.en.md)

[![Version](https://img.shields.io/badge/version-v4.5.0-2563eb.svg)](https://github.com/fengqing2333/EvalFlow/tree/v4.5.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab.svg)](pyproject.toml)
[![CPU checks](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml)

</div>

---

## 项目简介

**EvalFlow 是一个本地大语言模型评测工作台，用于比较同一模型在不同训练阶段的表现。** 你可以在单张显卡上运行多个检查点，跟踪各项任务的准确率，再逐题查看模型的答案和选项得分。

以 OpenBookQA 的 500 道题为例，Pythia-410M 在训练到 1 万步和 14.3 万步时都答对了 90 道，准确率同为 18%。逐题对照发现，**两次都答对的只有 65 道**。后期模型新答对了 25 道题，也答错了 25 道原本能答对的题。

![EvalFlow 实验总览。第一行右侧的 OpenBookQA 对照中，两次准确率均为 18%，对变错和错变对各 25 题。](docs/images/workbench.png)

---

## 主要功能

- **组织评测**　选择同一模型的两个或三个训练检查点，固定题目、选项顺序和评分规则。内置 ARC-Easy、HellaSwag 和 OpenBookQA，也可以导入自己的 JSONL 单选题。
- **管理任务**　在单张显卡上排队执行评测，查看进度，停止或恢复任务。恢复时逐片校验已有结果，跳过已验证的分片。
- **追踪答案变化**　从任务总分进入单题，按正误轨迹筛选。例如，`101` 表示早期答对、中期答错、末期重新答对。收藏的题目可以按原条件复跑。
- **分析抽样风险**　用独立的 Python 脚本计算只抽部分题目时，两个检查点的排名与完整题集相反的概率。
- **登记新模型**　模型注册表由 `configs/models/*.yaml` 加载：每个文件声明检查点 commit、权重 SHA-256、架构和精度支持，加载时校验格式与分词器引用。加入新模型只需新增一份登记文件，不改源码。
- **中英双语界面**　工作台默认中文，可通过右上角 🌐 按钮切换为英文，选择会保存在浏览器中。

---

## 快速开始

克隆仓库后，可以[启动本地工作台](#启动本地工作台)运行模型，也可以[用 CPU 复算公开结果](#用-cpu-复算公开结果)。

```bash
git clone https://github.com/fengqing2333/EvalFlow.git
cd EvalFlow
```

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

EvalFlow 使用 [EleutherAI 的 lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 构造评测请求并计算指标。题集冻结、分片恢复、配对校验、变化轨迹和抽样风险计算由本仓库实现。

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
