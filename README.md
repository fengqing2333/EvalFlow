# EvalFlow

EvalFlow 是一个在本机运行的大语言模型评测工具。你可以让同一个模型在不同训练阶段回答同一组选择题，比较准确率，再逐题查看模型选了什么、各选项得了多少分。

比如，模型前后两次都答对了 90 道题，答对的是同一批吗？打开「对照分析」，就能分别看到哪些题从对变错、哪些题从错变对。如果还有中间检查点，可以在「变化轨迹」中找出中途答错、后来又答对的题。

![EvalFlow 工作台展示不同模型在三项选择题任务上的准确率变化](docs/images/workbench.png)

## 只抽 200 题，会把进步看成退步吗？

Pythia-410M 在 ARC-Easy 的 2,366 道题上，从 50k 到 143k 步多答对了 40 题。若两个检查点共用随机抽出的 200 道题，**有 20.72% 的概率看到准确率下降**。把起点换成 10k 步，风险降至 2.44%。

| 训练步数 | 完整题集准确率变化 | 抽样下降 | 抽样打平 |
|---|---:|---:|---:|
| 10k → 143k | +5.62 个百分点 | 2.44% | 1.14% |
| 50k → 143k | +1.69 个百分点 | 20.72% | 6.54% |

在克隆后的仓库根目录，用 Python 3.11 即可复算，无需安装依赖、下载模型或使用 GPU。

```bash
python scripts/analyze_sampling.py
```

[算法](src/evalflow/sampling.py) · [穷举测试](tests/test_sampling.py) · [完整结果与适用范围](docs/sampling-risk.md)

## 快速开始

以下命令适用于 Windows PowerShell。请先安装 [uv](https://docs.astral.sh/uv/)、Python 3.11 和 [Node.js](https://nodejs.org/)（含 npm）。本机推理需要支持 CUDA 的 NVIDIA 显卡。首次运行需要联网下载依赖、模型权重和题集。

```powershell
git clone https://github.com/fengqing2333/EvalFlow.git
cd EvalFlow
uv sync --locked --python 3.11 --extra web
npm ci --prefix web
npm run build --prefix web
.venv/Scripts/python scripts/fetch.py
.venv/Scripts/evalflow serve
```

打开 [本机工作台](http://127.0.0.1:8787/)。上面的下载命令会准备 Pythia 410M 和 ARC-Easy，足够完成第一次试跑。

## 跑一次评测

1. 在 **新建评测** 中找到「两阶段试跑」，选择 Pythia 410M 和 ARC-Easy，比较 `step10000` 与 `step143000`。
2. 点击 **预览计划**，确认两个阶段各 10 题，共 20 条预测，然后提交。
3. 在 **运行中心** 查看进度。关闭浏览器后任务仍会继续，停止后可以恢复并复用已校验的分片。
4. 完成后点击 **查看对照**，选择「对变错」或「错变对」，查看题目、正确答案和两次预测的候选分数。

## 使用自己的题集

在 **资源管理** 下载模板，按 UTF-8 编码保存为 JSONL，每行一道单选题。`answer` 从 0 开始，下面的 `1` 表示第二个选项。

```json
{"id":"demo-01","question":"How many sides does a triangle have?","options":["Two","Three","Four","Five"],"answer":1,"category":"Geometry","explanation":"三角形有三条边。","source":"三角形的定义","license":"原创示例","review_status":"approved"}
```

导入后点击 **检查数据**，根据行号修正错误。确认题目和答案已审核后，点击 **冻结版本** 保存这批题目。回到「新建评测」的「自定义实验」，选择题集和训练阶段，设置样本数，预览后提交。

## 复查与导出

- **变化轨迹** 按早、中、晚三个阶段的正误筛选题目。比如 `101` 表示答对、答错、再答对。收藏题目后可在相同条件下复跑，也可用 Pythia 410M 比较 FP16 和 FP32 的预测差异。
- **实验报告** 可以打印当前报告或导出本机证据。证据文件包含真实题目和逐题分数。对外展示时请使用只含汇总和模拟示例的公开报告。

[工作台与更多模型的配置](docs/workbench.md) · [评测方法](docs/methodology.md) · [系统架构](docs/architecture.md) · [上游评测框架 lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
