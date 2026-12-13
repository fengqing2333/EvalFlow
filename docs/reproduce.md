# EvalFlow 复现指南

[返回首页](../README.md) · [实验结果](results.md)

## 运行环境

在 Windows x64、Python 3.11.18、RTX 4070 12 GB 上开发。依赖锁针对 Windows AMD64，推理需要可用的 CUDA 驱动。以下命令在项目根目录的 PowerShell 运行。下载使用 curl.exe，可通过下载脚本的 `--endpoint` 或 `--host` 指定可信 Hugging Face 镜像。模型评测和本地裁判离线推理。可选的机器预标注通过 Claude Code 向外部服务发送公开题面与图片。

~~~powershell
uv sync --locked --python 3.11 --extra web
.venv/Scripts/python -m pytest -q
.venv/Scripts/python scripts/fetch.py
.venv/Scripts/evalflow doctor
.venv/Scripts/python scripts/prepare_samples.py
.venv/Scripts/python scripts/evaluate.py step143000 limit
~~~

首轮命令加载三个标准版 410M 权重与 ARC-Easy test。预检执行 CUDA 矩阵乘法和单条前向。最后一条运行上游 CLI，输出目录在 runs/smoke。若想核对某个运行，可执行以下命令。

~~~powershell
$r=(Get-ChildItem runs/smoke/step143000 -Directory -Filter '*_limit' | Sort-Object Name | Select-Object -Last 1).FullName
.venv/Scripts/python scripts/review_smoke.py $r
.venv/Scripts/evalflow run --config configs/experiments/arc.yaml
~~~

通用 CLI 在 runs/flow 保存冻结计划。使用 `status`、`validate` 或 `resume` 加 `--run-id` 和运行编号检查进度、复算或恢复。每片独立写入结果与校验凭证。中断后仅已验证分片可以复用。损坏凭证会阻止恢复，需要先检查原始文件。更改推理代码、配置或样本会产生新的计划编号。

## 双规模实验

~~~powershell
.venv/Scripts/python scripts/resources.py hella step10000 step50000 step143000
.venv/Scripts/python scripts/large.py
.venv/Scripts/python scripts/matrix.py 410m
.venv/Scripts/python scripts/matrix.py 2.8b
.venv/Scripts/python scripts/matrix.py summary
.venv/Scripts/evalflow compare --experiment artifacts/matrix/full.json
.venv/Scripts/evalflow report --experiment artifacts/matrix/full.json
~~~

每次运行前通过哈希核对权重与数据。同一规模使用 step10000、step50000、step143000。所有正式条件均为 0-shot、batch 1、FP16。固定 410M 末期分词器并检查各权重分支的词表和切分逻辑。ARC-Easy test 排除前 10 道试跑题。HellaSwag 使用 validation，按上游预处理后排除试跑题、重复与冲突，再以种子 42 选 1000 题。分任务配对，不对不同任务的分数求平均。

**权重选择影响实验有效性。** 本地核对发现 2.8B 的两个分支包含哈希一致的单文件 safetensors，且早期与末期的 bin 文件虽有不同摘要，抽查的输入嵌入、第一层注意力和输出层却相同。因而早期使用该提交中的双分片 safetensors 与索引，其余两期使用各自核验后的 bin。额外比较加载后嵌入矩阵的指纹，不以分支名或预测变化作为唯一依据。

按字符长度归一化前后分别取最高对数似然候选，平分取第一项。主要比较使用 acc。95% 区间按四类转移计数进行等价的逐题配对重采样，重复 10000 次。四项首末比较使用精确 McNemar 和 Holm 校正。相邻比较和样本规模实验用于探索。区间只反映所选题目分布，无法覆盖不同训练种子、公开题污染或系统性偏差。

## 扩展实验

中文 Judge 和图文评测使用各自的脚本与评审表。图文任务可选择全人工标注或下方的机器预标注加盲审。

~~~powershell
.venv/Scripts/python scripts/resources.py science vision questions 1.5B 3B judge
.venv/Scripts/python scripts/vision.py prepare
.venv/Scripts/python scripts/vision.py smoke
.venv/Scripts/python scripts/judge.py 1.5B
.venv/Scripts/python scripts/judge.py 3B
.venv/Scripts/python scripts/judge.py blind
~~~

中文盲评使用 artifacts/review/judge.html。选择全人工图文标注时，另填 artifacts/review/vision.html。两个页面均独立填写后导出 JSON。正式图文推理需要先完成预标注。中文回答随机匿名排序，评审者不能查看机器评分或映射。题目为 MT-Bench-ZH 的中文首轮子集，选写作、推理、数学各 10 题，属于独立实验。采用固定贪心解码，上限 512 个新 token。裁判与被测模型同属 Qwen 系列，需注意同源偏好和量化影响。

下载 [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) 的 Windows CUDA 12.4 x64 包和配套 cudart 包，核对发布 SHA-256 后解压到 .cache/llama。裁判进程只监听 127.0.0.1:18089，退出时关闭。以下两个人工文件名需替换为实际导出文件路径。

~~~powershell
.venv/Scripts/python scripts/judge.py grade
.venv/Scripts/python scripts/judge.py analyze --human judge-review.json
.venv/Scripts/python scripts/vision.py formal --labels vision-review.json
~~~

### 可选的图像依赖机器预标注

默认流程支持全人工标注。已配置 Claude Code 的用户也可选择以下流程。命令会通过当前服务商发送公开题干、选项和原图，可能消耗额度。请先确认服务商允许该用途。脚本按 `ark-code-latest` 校验返回的路由名，底层模型由控制台决定。复现时请另记实际模型，运行期间不要切换路由。

~~~powershell
.venv/Scripts/python scripts/annotate.py --send-public 100
# 打开 artifacts/review/vision-audit.html，独立复核并导出，替换下方文件名
.venv/Scripts/python scripts/vision.py formal --audit vision-audit-export.json
~~~

每批 10 题，纯文字与图文各一次独立会话。请求排除参考答案和错配图。用 `--send-public 10` 可先试一批。重跑复用相同路由名、提示词和输入的缓存。底层模型改变时请先另存并移走 artifacts/vision/annotation。复核表混排全部分歧或不确定题，以及从其余题中以种子 42 随机抽取的最多 20 题。复核结果优先，其余保留机器标签。报告的 annotation.matches 和 sampled 只描述一致子集的抽检，不能解释为总体准确率或中文 Judge 的人机一致率。

## 刷新离线报告

完成双规模实验后，在项目根目录运行以下命令。后续每次导入新的扩展实验结果后可以重新生成。

~~~powershell
.venv/Scripts/evalflow report --experiment artifacts/matrix/full.json
~~~

打开 `artifacts/reports/dashboard.html`，在“模型裁判”和“多模态评测”中查看对照结果。本机页面包含原题、原图和模型回答，请勿直接公开。仓库中的 [公开报告](report.html) 提供汇总和自制演示题。

## 上游与复现边界

[EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 提供任务模板、原生似然推理和评分。[Pythia](https://github.com/EleutherAI/pythia) 提供训练阶段权重。公开任务来自 [ARC](https://huggingface.co/datasets/allenai/ai2_arc)、[HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag)、[ScienceQA](https://huggingface.co/datasets/derek-thomas/ScienceQA) 和 [MT-Bench-ZH](https://huggingface.co/datasets/GeneZC/MT-Bench-ZH)。扩展推理采用 [SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) 与 [Qwen](https://huggingface.co/Qwen)。使用前请核对对应许可。

EvalFlow 提供样本冻结、分片管理、逐题复算、对照分析、盲评工具与报告。仓库不包含模型、原始题目、运行日志或个人评分。GPU 实验独立于无 GPU 的自动化测试。
## 三裁判对照与分步人工复核

本实验使用同一批 30 道 MT-Bench-ZH 首轮题和 60 条匿名回答。先完成上文的两组生成、`blind` 和本地 `grade`。本地基线取 Qwen2.5-7B 的第一轮评分，第二轮仅用于重复性分析。这里的两张表独立于原有的全量人工盲评流程，导出文件不能混用。

### 1. 冻结样本

~~~powershell
.venv/Scripts/python scripts/panel.py --prepare-only
~~~

按题目分层抽取写作 3 题、推理 3 题、数学 4 题，种子 42。每题的两条回答在同一分组。打开 `artifacts/review/judge-blind.html`，不看裁判分数，独立完成 20 条并导出。纯创作题不评事实正确性，因此正确性只有 14 条独立评分。

### 2. 获取外部评分

以下命令会消耗所配置服务商的额度。仅在确认套餐支持所选模型、允许数据外发时使用。需要 Claude Code CLI 支持 bare 模式、流式 JSON 和按次指定模型。脚本通过两个独立的命令行进程请求 deepseek-v4-pro 与 glm-5.4，不改变默认模型。服务返回的路由名用于校验，无法保证底层模型版本固定。

~~~powershell
.venv/Scripts/python scripts/panel.py --send-anonymous
~~~

DeepSeek 每批 6 条，GLM 每批 3 条并提供逐条 JSON 模板。请求只包含批内评分所需的匿名编号、题目、回答、参考提示与评分维度。同题回答在不同会话中评审。关闭工具和会话持久化。按模型名、评分指令和输入摘要缓存已验证批次，重跑时复用。两位外部裁判共享评分规则与参考提示，和本地裁判的解码实现不同，比较结果也受批次大小、输出模板和推理设置影响。

### 3. 复核和导入

独立盲评完成后打开 `artifacts/review/judge-assisted.html`。逐条核对三位裁判的理由，可采用各维度中位数并修改，再导出。任一维度的最高分与最低分相差至少 2 分时会提示。将下方文件名替换为实际导出路径。

~~~powershell
.venv/Scripts/python scripts/panel.py --blind blind.json --review-method independent --assisted assisted.json
.venv/Scripts/evalflow report --experiment artifacts/matrix/full.json
~~~

所有批次已缓存时，导入无需调用外部模型。导入第一组时必须声明评分方式。只有未借助模型独立完成的评分才用 `--review-method independent`。如使用 AI 辅助评分再由人工审查，请改用 `--review-method ai-reviewed`，报告将单列与复核结果的对照，不计入独立人机一致性。机器两两对照基于全部 60 条回答。独立人机对照严格限定在 20 条盲评分内，40 条辅助复核只用于生成带来源标记的最终记录。输出位于 `artifacts/judge/panel/`，包括机器汇总 `summary.json`、人工复核后汇总 `reviewed-summary.json` 和本机逐条结果 `reviewed.json`。

报告按维度给出完全一致率、相差至多一分的比例、二次加权 κ 和平均绝对分差。平均绝对分差的区间按题目重采样 10,000 次，保留同题两条回答的相关性。第一组只有 10 道题，结果用于探索。所有回答均由 Qwen 系列生成，单靠这组实验无法识别同源偏好。长度相关性也不能单独证明裁判偏好长回答。
## 独立复跑

按照本文完成文本、性能、图文、中文本机生成和本地评分后，使用独立的 Python 环境与相同只读模型缓存。脚本会在 artifacts/validation/v1 下独立写入运行记录。该目录用于断点续跑，重新验收前请先另存上一轮。抽样脚本需要本地 llama.cpp 可执行文件，不调用云端服务。

~~~powershell
$env:UV_PROJECT_ENVIRONMENT = ".cache/release"
uv sync --locked --python 3.11 --extra web
.cache/release/Scripts/python -m pytest -q
.cache/release/Scripts/evalflow audit --experiment artifacts/matrix/full.json
.cache/release/Scripts/python scripts/replay.py
~~~

对批量实验的异常可用 `scripts/replay.py --expand 运行编号` 在独立目录重复子集并扩大到 200 题。首次抽样和扩大的输出目录需分开保存。旧记录只能用于复算，使用新版本重新推理会生成新的运行编号。CLI 的公开和本地报告命令见 [运行与诊断](usage.md)。
