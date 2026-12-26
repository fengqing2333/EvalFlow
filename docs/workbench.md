# EvalFlow 3 工作台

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

API 只绑定本机，使用同源请求。独立 worker 继续处理队列，关闭网页或停止 API 都不会取消任务。命令行也可以单独运行 `evalflow worker`。同一工作区使用同一把 GPU 锁。更改代码或环境前先让队列空闲并退出 worker。SQLite 索引位于 `artifacts/v3/jobs.sqlite3`。如需重建，先退出服务与 worker，移走损坏的索引并保留备份，再执行 `evalflow rebuild`。磁盘没有记录的排队任务需要重新提交。

## 自定义题集与实验

在「资源管理」下载 JSONL 模板。UTF-8 文件每行一个对象，必填字段为 id、question、options、answer、category、explanation、source、license、review_status。选项 2 至 10 个，正确下标从 0 开始。difficulty 和 review_method 可记录难度与复核方式。draft 会在检查时提示，审核后改为 approved。冻结只表示提交者记录了审核状态，程序无法证明审核独立。

```json
{"id":"demo-01","question":"How many sides does a triangle have?","options":["Two","Three","Four","Five"],"answer":1,"category":"Geometry","explanation":"三角形有三条边。","source":"三角形的定义","license":"原创示例","review_status":"approved","review_method":"定义复核"}
```

预检会拒绝缺项、冲突或重复题干、重复选项和超限输入。自定义提示和最长候选合计上限 2,048 字节，实际推理再检查分词后的上下文长度。冻结版本按规范化内容取摘要，相同内容重复导入仍使用首次保存的名称。修改后得到新摘要。输入为 `Question: {question}\nAnswer:` 加空格和候选文本，正确答案、解析、来源与分类不进入提示。

「新建评测」可选两到三个有序阶段。默认种子 42，抽样后按来源顺序排序，完整题集保留原顺序。以原始候选对数似然选最大值，并列取首项。归一化预测将分数除以候选字符数，单独展示。三阶段按早中晚编码，1 表示正确，0 表示错误。000 也可能三次选择不同的错误选项。并列与正分差不超过 0.05 分开显示。诊断标记仅用于筛选。

「变化轨迹」收藏样本后可按原顺序复跑。历史归档和旧协议下的实验先建立 v3 基线，不能跨协议复用旧数值。410M 的 FP16 实验支持派生 FP32 对照。查看「实验报告」中的父子实验、翻转、并列和逐题候选分数。耗时包含加载和校验，受本机其他负载影响。导出的本机 JSON 含原始题目与预测，仅供本机使用。

## 接口

所有端点以 `/api/v1` 开头。写操作使用同源请求和 catalog 返回的 X-Token，服务仅绑定 127.0.0.1。

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | /health、/datasets | 进程、GPU 锁、已冻结题集 |
| POST | /datasets/validate、/datasets/freeze | 上传 text，冻结时附 name 和预览 version |
| POST | /experiments/preview、/experiments | 提交 model、task、stages、size、seed、shard、dtype、key，确认时带回 preview 摘要 |
| GET | /jobs/{id}/trajectories | start 为三阶段起始下标，支持 code、flag、category、saved、sample 和 page |
| POST | /jobs/{id}/reviews | 用 start、sample、selected 设置收藏 |
| POST / GET | /jobs/{id}/controls | 用 start、samples、kind、key 创建 baseline、repeat 或 precision，凭子任务 ID 查询后两者 |
| GET | /jobs/{id}/evidence、/public | 本机证据 JSON、已验证的公开合集 |

## 完整文本实验

继续准备 [Pythia](https://huggingface.co/EleutherAI/pythia-2.8b)、[HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag)、[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints) 和 [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa)。数据和权重按上游许可使用。默认走上游站点，可按各脚本帮助设置镜像。

```powershell
.venv/Scripts/python scripts/resources.py hella step10000 step50000 step143000
.venv/Scripts/python scripts/large.py
.venv/Scripts/python scripts/fetch.py --config configs/v2.yaml
.venv/Scripts/python scripts/v2_matrix.py
```

保持 worker 运行。最后一条命令会预检资源、提交试跑、等待试跑完成，再提交正式实验并输出实验编号。也可通过页面创建独立的完整矩阵。

[历史实验清单](../src/evalflow/contracts.py)固定了三个模型、每个模型的三个阶段和三个任务，共 27 个条件、34,794 条预测。命令行预检、协议记录、试跑、页面正式计划、重新汇总与审计都使用这份清单。后登记的单阶段模型（如 Qwen3）可通过工作台的自定义实验运行。

命令行预检会确认必需的模型和任务已登记、阶段名称和顺序与清单一致，并校验各模型的首阶段资源。中期和末期权重在相应试跑执行时校验。预检成功仅说明首阶段资源通过了检查。

每份实验在 `runs/v3` 下保留计划、逐题证据、权重探针和分片校验值。改配置后创建新任务。只有整组协议一致的结果才用于配对。

Pythia 固定 10k、50k、143k 三个阶段。SmolLM2 固定 125k、2500k、5125k 三个中间检查点。不同系列的训练步数不能直接对齐。ARC-Easy 和 HellaSwag 的抽样沿用[原协议](reproduce.md)，OpenBookQA 预检取 validation 前 10 题，正式使用 main/test 全部 500 题。单卡串行，FP16、零样本、批量 1、正式每片 50 题。上游 lm-evaluation-harness 生成请求并计算指标，另用选项分数复算最高分和按字符长度归一化后的预测，并列取首项。

在对照分析中，B 是对变错，C 是错变对，准确率变化为 100 × (C − B) / N 个百分点。使用种子 42 做 10,000 次配对重采样，以 2.5% 和 97.5% 分位数给出区间。双侧精确 McNemar 检验只用 B 和 C。九项首末比较统一做 Holm 校正，下降至少 1 个百分点、区间上界小于零且校正后 p 小于 0.05 时触发告警。相邻阶段和切片用于探索。区间不覆盖不同训练种子，也无法解释训练原因。

## 复现 v3 研究报告

先准备三模型权重、公开题集和一份已完成的完整矩阵。输入矩阵可以来自本机 v2 历史归档或当前版本：重新汇总与审计接受完整三阶段块换序的两种顺序，并逐块校验条件完整且唯一、模型与任务一致、阶段顺序准确，报告顺序仍按任务内原索引。以下脚本用于单机验收，直接领取队列中的任务，运行前应确保队列空闲且未启动服务或独立 Worker。日常交互使用上面的工作台。

```powershell
$id = "完整矩阵任务编号"
.venv/Scripts/python scripts/run_v3.py precision $id
.venv/Scripts/python scripts/run_v3.py geo data/raw/geobench.jsonl
.venv/Scripts/python scripts/audit_v3.py $id
$env:UV_PROJECT_ENVIRONMENT=".cache/v3-repro"
uv sync --locked --extra web
.cache/v3-repro/Scripts/python scripts/reproduce_v3.py
.venv/Scripts/python scripts/export_v3.py $id
```

精度脚本先按 410M 晚期 OpenBookQA 的前两名分差选择最小的五题和最大的五题，然后在三个阶段的全部 500 题上重建两种精度的结果。GeoBench 原始题库仅保留在本机。专题脚本需要依次准备 8 道试验题和包含这 8 题的 24 道正式题，输入文件前 8 行即试验题。地理基础、空间关系、GIS 基础、遥感基础各 6 题。试验和正式运行有重叠，试验结果不重复计入统计。正式专题与完整矩阵共用同一份契约：三个历史家族各三个阶段、各一份作业、共用一个题集版本，共 216 条预测；8 题试跑仅在 410M 上运行。审计拒绝重复家族、漏项、外来模型、错误阶段顺序和不同题集版本，并核对试跑仅 410M。公开仓库可使用自有题集复现方法，无法仅凭汇总还原原始 24 题。

独立复验在同一卡上以种子 42 每条件抽 10 题，比较预测和原始候选分数。预测改变或分数最大绝对误差超过 0.00001 时按原顺序扩大为全量复跑。生成的公开合集位于 `artifacts/v3/public/index.html`，它只含真实汇总和独立模拟例题。可以在装有 Playwright 的环境中用 `python scripts/check_v3.py --offline` 验证离线行为。

独立复验与派生对照只接受与当前代码同一协议的任务。预览时 `experiments.fingerprint()` 把 `uv.lock` 以及 core、engine、registry、jobs、experiments 五个模块的哈希写入计划。这些文件有任何改动后，旧实验上的「同条件复跑」「对照 FP32」会被拒绝并提示「协议不同，请先建立 v3 基线」，`reproduce_v3.py` 对旧任务会报 `Protocol changed since preview`。此时先重新运行本节的 `run_v3.py` 生成新任务再复验。旧记录仍可用 `audit_v3.py` 复算、用 `export_v3.py` 导出，但不能在新协议下重新推理。

## 复查已有 v2 实验

将下方编号替换为完整矩阵任务的 ID。在 v2.0.0 对应源码及锁文件下执行以下历史命令。独立复算直接读取全部分片。导出只保留汇总、独立编写的示例及模拟分数，输出在 `artifacts/v2/public/index.html`。

```powershell
$id = "实验编号"
.venv/Scripts/python scripts/audit_v2.py $id
$env:UV_PROJECT_ENVIRONMENT=".cache/v2-repro"
uv sync --locked --extra web
.cache/v2-repro/Scripts/python scripts/reproduce_v2.py $id
.venv/Scripts/python scripts/export_v2.py $id
```

公开 HTML 可直接离线打开。真实试题、原始分数和本机任务记录只在本机查看。图文与裁判实验保留在 v1 报告中，AI 辅助审查结果不能当作独立人工评分。
