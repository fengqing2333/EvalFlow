# EvalFlow 复现指南

[返回首页](../README.md) · [实验结果](results.md)

## 运行环境

在 Windows x64、Python 3.11.18、RTX 4070 12 GB 上开发。依赖锁针对 Windows AMD64，推理需要可用的 CUDA 驱动。以下命令在项目根目录的 PowerShell 运行。下载使用 curl.exe，可通过下载脚本的 `--endpoint` 或 `--host` 指定可信 Hugging Face 镜像。模型评测和本地裁判离线推理。可选的机器预标注通过 Claude Code 向外部服务发送公开题面与图片。

~~~powershell
uv sync --locked --python 3.11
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

打开 `artifacts/reports/dashboard.html`，在“本地裁判、人机一致性和图文实验”中查看对照结果。本机页面包含原题、原图和模型回答，请勿直接公开。仓库中的 [公开报告](report.html) 仅含汇总。

## 上游与复现边界

[EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 提供任务模板、原生似然推理和评分。[Pythia](https://github.com/EleutherAI/pythia) 提供训练阶段权重。公开任务来自 [ARC](https://huggingface.co/datasets/allenai/ai2_arc)、[HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag)、[ScienceQA](https://huggingface.co/datasets/derek-thomas/ScienceQA) 和 [MT-Bench-ZH](https://huggingface.co/datasets/GeneZC/MT-Bench-ZH)。扩展推理采用 [SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) 与 [Qwen](https://huggingface.co/Qwen)。使用前请核对对应许可。

EvalFlow 提供样本冻结、分片管理、逐题复算、对照分析、盲评工具与报告。仓库不包含模型、原始题目、运行日志或个人评分。GPU 实验独立于无 GPU 的自动化测试。
