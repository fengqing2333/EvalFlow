# EvalFlow 2 工作台

[返回首页](../README.md) · [旧版与扩展实验](reproduce.md)

## 在本机运行

Windows x64、Python 3.11、Node.js 24，使用支持 CUDA 的显卡。从仓库根目录执行。首次准备需要联网。先运行一个 410M 的 ARC-Easy 小任务只需以下步骤。

```powershell
uv sync --locked --extra web
npm ci --prefix web
npm run build --prefix web
.venv/Scripts/python scripts/fetch.py
.venv/Scripts/evalflow serve
```

打开 http://127.0.0.1:8787，进入「新建评测」，选择两个阶段，预览后提交。小任务每阶段 10 题。运行中心的题数只包含已校验分片。点击停止后等待当前分片结束，恢复时重新检查分片。刷新页面会重新查询队列。

API 只绑定本机，使用同源请求。独立 worker 继续处理队列，关闭网页或停止 API 都不会取消任务。命令行也可以单独运行 `evalflow worker`。同一工作区使用同一把 GPU 锁。更改代码或环境前先让队列空闲并退出 worker。SQLite 索引位于 `artifacts/v2/jobs.sqlite3`。如需重建，先退出服务与 worker，移走损坏的索引并保留备份，再执行 `evalflow rebuild`。磁盘没有记录的排队任务需要重新提交。

## 完整文本实验

继续准备 [Pythia](https://huggingface.co/EleutherAI/pythia-2.8b)、[HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag)、[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints) 和 [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa)。数据和权重按上游许可使用。默认走上游站点，可按各脚本帮助设置镜像。

```powershell
.venv/Scripts/python scripts/resources.py hella step10000 step50000 step143000
.venv/Scripts/python scripts/large.py
.venv/Scripts/python scripts/fetch.py --config configs/v2.yaml
.venv/Scripts/python scripts/v2_matrix.py
```

保持 worker 运行，最后一条命令进行预检、试跑、提交和等待，输出正式实验编号。也可通过页面创建独立的完整矩阵。每份实验在 `runs/v2` 下保留计划、逐题证据、权重探针和分片校验值。改配置后创建新任务。只有整组协议一致的结果才用于配对。

Pythia 固定 10k、50k、143k 三个阶段。SmolLM2 固定 125k、2500k、5125k 三个中间检查点。不同系列的训练步数不能直接对齐。ARC-Easy 和 HellaSwag 的抽样沿用[原协议](reproduce.md)，OpenBookQA 预检取 validation 前 10 题，正式使用 main/test 全部 500 题。单卡串行，FP16、零样本、批量 1、正式每片 50 题。上游 lm-evaluation-harness 生成请求并计算指标，另用选项分数复算最高分和按字符长度归一化后的预测，并列取首项。

在对照分析中，B 是对变错，C 是错变对，准确率变化为 100 × (C − B) / N 个百分点。使用种子 42 做 10,000 次配对重采样，以 2.5% 和 97.5% 分位数给出区间。双侧精确 McNemar 检验只用 B 和 C。九项首末比较统一做 Holm 校正，下降至少 1 个百分点、区间上界小于零且校正后 p 小于 0.05 时触发告警。相邻阶段和切片用于探索。区间不覆盖不同训练种子，也无法解释训练原因。

## 验证和导出

将下方编号替换为完整矩阵任务的 ID。独立环境验证从每个条件按种子 42 抽 10 题，预测改变或原始分数最大绝对误差超过 0.00001 时按原顺序扩查。独立复算直接读取全部分片。导出只保留汇总、独立编写的示例及模拟分数，输出在 `artifacts/v2/public/index.html`。

```powershell
$id = "实验编号"
.venv/Scripts/python scripts/audit_v2.py $id
$env:UV_PROJECT_ENVIRONMENT=".cache/v2-repro"
uv sync --locked --extra web
.cache/v2-repro/Scripts/python scripts/reproduce_v2.py $id
.venv/Scripts/python scripts/export_v2.py $id
```

公开 HTML 可直接离线打开。真实试题、原始分数和本机任务记录只在本机查看。图文与裁判实验保留在 v1 报告中，AI 辅助审查结果不能当作独立人工评分。
