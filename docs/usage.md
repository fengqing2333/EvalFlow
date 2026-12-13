# 运行与诊断

在仓库根目录执行。先按 [复现指南](reproduce.md) 安装依赖和准备数据。以下命令均可使用 Windows PowerShell。

~~~powershell
$cli = ".venv/Scripts/evalflow.exe"
& $cli --version
& $cli doctor
& $cli prepare --config configs/experiments/arc.yaml
& $cli run --config configs/experiments/arc.yaml
~~~

记录运行编号，替换下方占位符。每次恢复之前先检查失败原因。

~~~powershell
$id = "<运行编号>"
& $cli status --run-id $id
& $cli resume --run-id $id
& $cli validate --run-id $id
~~~

完整矩阵生成后运行下列命令。审计输出在 `artifacts/validation/audit.json` 和同名 Markdown 中。失败返回非零状态，保留现场并先排查被拒绝的记录。

~~~powershell
$exp = "artifacts/matrix/full.json"
& $cli compare --experiment $exp
& $cli audit --experiment $exp
& $cli report --experiment $exp --mode local
& $cli report --experiment $exp --mode public
~~~

本机报告默认输出为 `artifacts/reports/dashboard.html`。公开模式生成 `public.html` 和 `public.md`。外发前检查报告是否仅含统计和自制演示题。扩展实验从当前工作目录读取。旧版三裁判结果须先按实际评审方式重新导入，以绑定评分来源。

| 提示 | 处理方法 |
|---|---|
| Damaged shard | 对照 valid.json 的摘要找回原文件，或在干净工作目录复跑。不要手动改摘要 |
| Engine or environment changed | 恢复原运行版本，或用当前版本重新 prepare |
| Incompatible protocol | 对比两份计划的模板、数据、精度、设备与分词器 |
| Stale panel | 对照冻结清单和真实来源重新导入评分文件 |

弹出“没有匹配记录”时先清空搜索，再检查所选分组与筛选条件。公开版的错误分析固定用示例题展示，真实数据只在本机可检索。
