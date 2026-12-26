# 为 EvalFlow 贡献

感谢你愿意改进 EvalFlow。本文说明如何报告问题、提出建议和提交代码。参与本项目即表示你同意遵守下面的行为准则。

> Issues and pull requests may be written in English. A short [English summary](#english-summary) is at the end.

## 行为准则

- 尊重不同的经验和观点，讨论对事不对人。
- 不接受人身攻击、歧视、骚扰或泄露他人隐私。
- 不在公开渠道发布密钥、token、未公开数据或他人的本机评测证据。
- 维护者可以编辑、关闭不符合本指南的 Issue 或 PR，并说明原因。

本项目采用 [Contributor Covenant 2.1](https://www.contributor-covenant.org/version/2/1/code_of_conduct/) 的基本约定。遇到行为问题，请通过 GitHub 私下联系维护者 [@fengqing2333](https://github.com/fengqing2333)，不要在公开 Issue 中披露他人信息。

## 报告问题与提出建议

先搜索已有的 Issue 和 PR，避免重复。请使用仓库提供的 Issue 模板。

**Bug 报告请包含：**

- EvalFlow 版本或提交号（`evalflow --version` 或 `git rev-parse HEAD`）。
- 操作系统、Python、Node.js、显卡与 CUDA 驱动版本。
- 完整可复现的命令、配置文件和操作步骤。
- 期望结果与实际结果。
- 相关日志或报错。提交前删除密钥、token、本机路径中的敏感信息，以及逐题证据和题面。

如果是界面或报告问题，请附截图，并注明浏览器、窗口尺寸和中英文界面。请先确认问题能在干净克隆中复现；不能复现时说明你的工作区特殊之处。

**功能建议请包含：**

- 要解决的问题和使用场景，而不只是实现方案。
- 期望的行为、接口或界面。
- 考虑过的替代方案和取舍。

新增运行时依赖、更改评测协议、改变公开导出字段或重构核心模块，请先开 Issue 讨论，再开始实现。对于较大的功能，欢迎提交 Draft PR 提前征求意见。

**安全问题：**

不要为安全漏洞开公开 Issue。请使用 GitHub 仓库 **Security → Advisories → Report a vulnerability** 的私密入口；如果该入口不可用，请私下联系维护者。请说明影响版本、复现条件、影响范围和建议修复方式。不要测试他人的部署、账号或数据。

**使用问题：**

请先阅读 [README](README.md)、[工作台指南](docs/workbench.md) 和[复现指南](docs/reproduce.md)。仍然无法解决时再开 Issue，并说明已经尝试过的步骤。

## 开发环境

| 组件 | 要求 |
|---|---|
| Python | 3.11.x（`pyproject.toml` 限定 `>=3.11,<3.12`） |
| 包管理 | [uv](https://docs.astral.sh/uv/) |
| 完整工作台 | Windows x64、支持 CUDA 的 NVIDIA 显卡 |
| Web 界面 | Node.js 24 |
| CPU 复算与分析 | 只需 Python 3.11 标准库，不限平台 |

完整工作台的 uv 环境目前限定为 Windows AMD64，Linux 和 macOS 暂不支持；`scripts/analyze_sampling.py` 等 CPU 路径没有平台限制。要扩展平台支持，请先开 Issue 讨论，不要悄悄放宽 `pyproject.toml` 中的环境限制。

在仓库根目录执行：

```powershell
uv sync --locked --python 3.11 --extra web
npm ci --prefix web
npm run build --prefix web
```

首次运行会下载依赖、模型权重和题集。大多数单元测试不需要 GPU、网络或模型权重，因此可以先跑测试再决定是否下载完整资源。

## 提交代码的流程

1. 在 GitHub 上 Fork 仓库，并添加上游远端：

   ```powershell
   git clone https://github.com/<your-name>/EvalFlow.git
   cd EvalFlow
   git remote add upstream https://github.com/fengqing2333/EvalFlow.git
   ```

2. 从最新的 `main` 创建主题分支，不要在 `main` 上直接开发：

   ```powershell
   git fetch upstream
   git switch -c fix/shard-resume upstream/main
   ```

   推荐的分支名前缀：`feat/`、`fix/`、`docs/`、`refactor/`、`test/`、`ci/`、`chore/`。

3. 保持改动聚焦。一个 PR 解决一个问题；不要混入无关的重命名、格式化或大范围重构。如果确实需要顺手清理，请拆成独立提交或独立 PR。

4. 定期同步上游：

   ```powershell
   git fetch upstream
   git rebase upstream/main
   ```

   只对还没有人基于其开发的个人分支执行 rebase。评审期间尽量避免强制推送；必须整理历史时，请先在 PR 中说明。

5. 提交前运行本文要求的检查，然后在 PR 中说明验证方式。

6. 推送分支并创建 PR，关联相关 Issue（例如在描述中写 `Closes #123`）。未完成的工作可以用 Draft PR 提前征求意见。

## 提交信息规范

提交标题使用 Conventional Commits 格式，建议用英文祈使句，与现有历史保持一致；正文可以用中文。

```text
<type>(<scope>): <summary>
```

- `type` 取以下之一：

  | 类型 | 用途 |
  |---|---|
  | `feat` | 新功能或新能力 |
  | `fix` | 修复缺陷 |
  | `docs` | 文档、注释和说明 |
  | `refactor` | 不改变行为的重构 |
  | `perf` | 性能改进 |
  | `test` | 测试新增或修正 |
  | `ci` | CI、构建和依赖锁 |
  | `chore` | 其他维护工作 |
  | `experiment` | 实验脚本、公开计数和可复现证据 |

- `scope` 可选，用于说明影响范围，例如 `jobs`、`results`、`sampling`、`registry`、`workbench`、`web`、`docs`、`ci`。
- 标题简洁，说明“做了什么”，不以句号结尾。正文说明“为什么”和验证方式。
- 破坏性变更使用 `feat!:`、`fix!:`，或在正文末尾写 `BREAKING CHANGE: ...`。
- 一个提交只做一件逻辑上的事。不要把格式化、重排和功能修改塞进同一个提交。

示例：

```text
fix(sampling): keep the public CSV byte-identical on Windows

Write the snapshot with an explicit newline so regenerated files match
docs/sampling-results.csv in CI.

Closes #42
```

项目暂未强制安装提交钩子，评审时会检查标题和范围。

## 代码与测试要求

### 通用规则

- 保持评测完整性。不要跳过分片校验、放宽凭证检查、吞掉失败，或用未验证的结果继续运行。这类改动必须有充分理由、测试和文档。
- 不伪造、篡改或挑选实验结果。公开数字必须来自冻结的计划和通过校验的分片。
- 区分本机证据与公开数据。新增公开字段前先确认它不含题面、逐题得分、提示词、原始回答等私有信息；公开导出由 `reporting.verify_public` 和测试保护。
- 新增行为要有测试；修复缺陷要补回归测试。默认测试必须能在 CPU、离线、无模型权重的 CI 环境运行。
- 新增运行时依赖需要先讨论，并同步更新 `pyproject.toml` 与 `uv.lock`（使用 `uv lock`，不要手改锁文件）。
- 保持 Windows x64 兼容；跨平台代码使用 `pathlib`，避免假设 POSIX 路径或 shell。
- 不要擅自修改版本号、README 版本徽章或发布标签，这些由维护者在发布时处理。

### Python 代码

- 使用 Python 3.11 语法，遵循现有代码风格。仓库目前没有强制格式化工具，请只格式化你改动的部分，避免无关重排。
- 核心协议（冻结、分片、配对、抽样、公开导出）的语义变更需要新版本或新计划，不能改写已有运行凭证。
- `uv.lock` 与 `src/evalflow` 下模块的字节参与计划哈希和实验协议指纹，仓库用 `.gitattributes` 把文本文件固定为 LF。旧克隆的工作区可能仍是 CRLF，提交内容不受影响；需要本机字节与仓库一致时，先确认没有未提交改动，再执行 `git rm -r --cached . && git reset --hard` 重新检出。
- `scripts/analyze_sampling.py` 必须保持**仅依赖标准库**，以便在干净环境中用 `python -I -S` 运行；不要为它引入第三方包。
- 默认测试套件不得依赖 CUDA、GPU、网络、Hugging Face 下载或本地模型缓存。需要外部资源的验证请放到显式标记的脚本或手动步骤中，并写入文档。
- 路径、哈希、凭证和错误信息要保留可核查性；不要用模糊的 `except` 把校验失败变成静默通过。

### Web 与界面

- 使用 TypeScript。`npm run build --prefix web` 会执行 `tsc --noEmit` 和 Vite 构建，提交前必须通过。
- 所有用户可见文案都要同时提供中文和英文，沿用 `t("中文", "English")` 的写法，并实际切换两种语言检查。
- 保持默认中文、语言选择写入 `localStorage` 的现有行为。
- 不新增未鉴权的写接口。工作台只绑定本机、使用同源请求和 `X-Token`；改动接口时同步更新 `docs/workbench.md`。
- 界面改动请在 PR 中附桌面和窄屏截图，并说明是否检查了空状态、错误状态和中英文切换。
- 改动离线报告、导出页或浏览器检查时，按需运行对应脚本：

  ```powershell
  uv pip install playwright
  .venv/Scripts/python -m playwright install chromium
  .venv/Scripts/python scripts/check_report.py --ci
  ```

  工作台页面检查还需要本机安装 Chrome：

  ```powershell
  .venv/Scripts/python scripts/export_v2.py --fixture
  .venv/Scripts/python scripts/check_v2.py --offline --fixture
  .venv/Scripts/python scripts/export_v3.py --fixture
  .venv/Scripts/python scripts/check_v3.py --offline --fixture
  ```

  无法在本地运行浏览器检查时，请在 PR 中说明，并确保至少通过构建和单元测试。

### 模型注册

新增模型只需添加 `configs/models/<id>.yaml`，不要为此改源码。注册表会严格校验：

- `id` 必须与文件名一致，并符合 `[a-z0-9][a-z0-9.-]*`。
- 每个检查点要写 40 位十六进制 commit revision，以及每个权重文件的 SHA-256。
- 阶段标签中的训练步数必须严格递增，避免对照方向被写反。
- `dtypes` 只能取 `float16`、`float32`、`bfloat16` 的非空子集。
- `tokenizer` 引用必须指向已注册模型的有效阶段。
- 未知字段会被拒绝。不要为了通过校验而删掉完整性检查。

提交模型注册时，请在 PR 中说明模型来源、许可、权重核验方式和至少一次加载或推理验证。不要提交权重文件本身。

### 题集与实验数据

- 新增题集必须注明来源、许可、审核状态和可复现的获取方式，遵守上游许可。
- 不提交原始题面、逐题得分、模型权重、数据集文件或运行日志；运行产物放在 `runs/` 或 `artifacts/`，这些目录已被忽略。
- 不使用评测测试集调参、筛选或污染数据。若发现潜在污染，请在 PR 或 Issue 中明确说明。
- 修改公开计数或抽样逻辑时，必须重新生成 `docs/sampling-results.csv`，并确认它与脚本输出逐字节一致。该文件使用 LF 换行，Windows 重定向时注意不要混入 CRLF。

### 测试与文档

提交前至少运行：

```powershell
.venv/Scripts/python -m pytest -q
npm run build --prefix web
```

只改文档时也必须跑 `pytest -q`，因为发布测试会检查 README 与 `docs/*.md` 的内部链接和版本一致性。

如果改动了抽样逻辑或 `examples/sampling_counts.json`，还要核对公开 CSV：

```bash
.venv/Scripts/python -I -S scripts/analyze_sampling.py --all --format csv > /tmp/sampling.csv
diff -u docs/sampling-results.csv /tmp/sampling.csv
```

Windows 上建议在 Git Bash 中执行上述命令。CI 的 `CPU checks` 工作流会运行等价检查，包括无第三方依赖的抽样复算、`pytest`、浏览器检查、Web 构建和 v2/v3 离线导出检查。

文档要求：

- `README.md` 是中文默认版，`README.en.md` 是英文版；面向用户的改动要同步更新两版。
- `docs/*.md` 使用中文，新增或修改行为时同步更新对应文档。
- README 和 `docs/*.md` 中的相对链接必须指向真实存在的文件；发布测试会检查。
- 不要提交本地笔记、求职材料或内部计划；这些内容不属于开源仓库。

## 数据、隐私与实验证据

- 永远不要提交 `.env`、密钥、token、模型权重、数据集、`runs/`、`artifacts/`、`.cache/` 或逐题证据。`.gitignore` 已覆盖大部分路径，但忽略规则不能防止强制添加。
- Issue、PR 和截图里不要出现真实题面、逐题得分、原始回答、他人数据或本机私有路径。演示请使用仓库自带的 fixture 或自制示例题。
- 新增脚本默认不得上传数据或调用外部服务。任何联网行为都必须显式开启、在文档中说明用途与数据范围，并遵守服务商条款。
- 修改公开结果时，请在 PR 中给出可复现命令、模型 revision、权重哈希和运行编号（如有），但不要附上原始逐题证据。
- 发现凭证、日志或截图泄露时，请立即停止推送并私下联系维护者；不要等到合并后再处理。

## Pull Request 检查清单

创建 PR 时请逐项确认：

- [ ] 改动聚焦，一个 PR 只解决一个问题。
- [ ] 已关联相关 Issue，或说明了为什么不需要 Issue。
- [ ] 新增或修改的行为有测试，默认测试可在 CPU、离线环境运行。
- [ ] `.venv/Scripts/python -m pytest -q` 通过。
- [ ] 改动 `web/` 时 `npm run build --prefix web` 通过，并附中英文截图。
- [ ] 改动抽样逻辑或公开计数时，`docs/sampling-results.csv` 与脚本输出一致。
- [ ] 文档与中英文 README 已同步，相对链接有效。
- [ ] 没有提交密钥、权重、数据集、运行产物、逐题证据或本地笔记。
- [ ] PR 描述说明了改动内容、原因和验证方式。
- [ ] CI 的 `CPU checks` 工作流通过。

## 评审与合并

- 所有 PR 需要维护者评审，CI 必须通过。维护者可能要求拆分 PR、补充测试或提供实验证据。
- 评审期间请针对意见逐条回复或更新代码，不要只回复“已改”而不说明位置。
- 维护者负责版本号、标签、发布说明和 README 徽章。贡献者不需要自行发版。
- 合并方式（merge、squash 或 rebase）由维护者选择。合并后请删除自己的主题分支。
- 长期无响应或超出项目范围的 PR 可能被关闭；维护者会说明原因，欢迎在条件具备后重新提交。
- 不要在维护者未确认前自行合并 PR，也不要向 `main` 强制推送。

## 许可

EvalFlow 使用 [MIT 许可证](LICENSE)。项目不要求 CLA 或 DCO 签署；提交 PR 即表示你同意自己的贡献按 MIT 许可证发布。请勿引入与 MIT 不兼容的代码、数据或资源；引用第三方内容时，请注明来源和许可。

## English summary

Contributions are welcome. In short:

1. Search existing issues first, and open an issue before large features, new dependencies or protocol changes.
2. Work on Windows x64 with Python 3.11 and Node.js 24. Setup: `uv sync --locked --python 3.11 --extra web`, `npm ci --prefix web`, `npm run build --prefix web`.
3. Branch from `main`, keep each PR focused, and use Conventional Commits (`feat:`, `fix:`, `docs:`, ...).
4. Run `python -m pytest -q` and, for web changes, `npm run build --prefix web`. Tests must run offline on CPU. Keep `scripts/analyze_sampling.py` standard-library only.
5. Never commit secrets, weights, datasets, `runs/`, `artifacts/` or private item-level evidence. Do not post such data in issues or screenshots.
6. Report security vulnerabilities privately through GitHub Security Advisories, not in a public issue.
7. Contributions are licensed under MIT. No CLA is required.

See the Chinese sections above for the full rules.
