import { useState } from "react";
import { Button, Alert } from "antd";
import { useQuery } from "@tanstack/react-query";
import {
  useLang,
  usePhases,
  useStamp,
  useTerm,
  useCodes,
} from "./i18n";

type Any = Record<string, any>;
export const names: Any = {
  experiment: "自定义",
  pilot: "试跑",
  formal: "正式矩阵",
  baseline: "新基线",
  repeat: "同条件复跑",
  precision: "精度对照",
  replay: "受控复跑",
};
export const phases: Any = {
  working: "正在执行",
  idle: "空闲",
  recovering: "恢复中",
  unresponsive: "持锁但心跳异常",
  offline: "离线",
  waiting_gpu: "等待显卡",
  checking: "核验数据与权重",
  loading: "加载模型",
  inference: "推理中",
  validating: "最终校验",
};
export const shortTask = (name, labels) => labels[name] || name.slice(0, 10);
const PRECISION = new Map([
  ["float16", "FP16"],
  ["float32", "FP32"],
  ["bfloat16", "BF16"],
]);
const precision = (dtype) => PRECISION.get(dtype) ?? dtype;

export function Health({ health, error }) {
  const { t } = useLang();
  const phases = usePhases();
  const stamp = useStamp();
  if (error)
    return (
      <Alert
        type="error"
        title={t(
          "API 无响应，请检查 evalflow serve。关闭页面不会停止任务。",
          "API not responding. Check evalflow serve. Closing this page will not stop tasks.",
        )}
      />
    );
  if (!health) return <p>{t("正在获取执行进程状态…", "Fetching worker status…")}</p>;
  return (
    <div className={"health " + (health.online ? "" : "warning")}>
      <b>
        {t("Worker · ", "Worker · ")}
        {phases[health.phase]}
      </b>
      {"　"}
      {health.gpu_busy
        ? t("GPU 锁占用", "GPU lock held")
        : t("GPU 锁空闲", "GPU lock free")}
      {"　"}
      {t("心跳", "Heartbeat")} {stamp(health.heartbeat)}
      {!health.online && (
        <p>
          {t("已尝试启动 ", "Started ")}
          {health.attempts}
          {t(" 次。", " time(s). ")}
          {health.phase === "recovering"
            ? t("正在等待进程就绪，请勿重复提交。", "Waiting for the process to be ready. Do not resubmit.")
            : health.worker_locked
              ? t(
                  "已有进程持锁，请核对日志和心跳，切勿删除锁。",
                  "A process still holds the lock. Check logs and heartbeat; never delete the lock file.",
                )
              : t(
                  "查看 artifacts/v3/worker.log 后运行 evalflow worker 恢复原队列。",
                  "See artifacts/v3/worker.log, then run evalflow worker to resume the queue.",
                )}
        </p>
      )}
    </div>
  );
}

const template = JSON.stringify({
  id: "demo-01",
  question: "How many sides does a triangle have?",
  options: ["Two", "Three", "Four", "Five"],
  answer: 1,
  category: "Geometry",
  explanation: "三角形有三条边。",
  source: "三角形的定义",
  license: "原创示例",
  difficulty: "基础",
  review_status: "draft",
  review_method: "待审核",
});
export function Resources({ catalog, sets, post, labels }) {
  const { t } = useLang();
  const [text, setText] = useState("");
  const [name, setName] = useState("");
  const [result, show] = useState<Any>();
  const [done, setDone] = useState("");
  const edit = (value) => {
    setText(value);
    show(undefined);
    setDone("");
  };
  return (
    <>
      <section>
        <h2>{t("模型与训练阶段", "Models and training stages")}</h2>
        {Object.keys(catalog.models).map((m) => (
          <p key={m}>
            <b>{labels[m]}</b>
            {catalog.models[m].map((s) => (
              <span key={s} className="chip">
                {s}{" "}
                {catalog.missing.includes(m + "/" + s)
                  ? t("缺失", "missing")
                  : "✓"}
              </span>
            ))}
          </p>
        ))}
        <p>
          {t(
            "文件存在性预检，执行前核对权重哈希、分词器和设备。",
            "File existence precheck. Weight hashes, tokenizer and device are re-checked before execution.",
          )}
        </p>
      </section>
      <section>
        <h2>{t("选择题数据集", "Multiple-choice datasets")}</h2>
        {Object.keys(catalog.tasks).map((task) => (
          <span className="chip" key={task}>
            {labels[task]} · {catalog.tasks[task]} {t("题", "items")}
          </span>
        ))}
        {sets.data?.map((d) => (
          <p key={d.version}>
            <b>{d.name}</b>　{d.size} {t("题", "items")}　<code>{d.version}</code>
          </p>
        ))}
        <h2>{t("导入 JSONL", "Import JSONL")}</h2>
        <p>
          {t(
            "每行一道单选题，answer 从 0 开始。审核后将 draft 改为 approved。解析及出处仅用于本机复核。",
            "One multiple-choice question per line; answer is zero-based. After review, change draft to approved. Explanations and sources are for local review only.",
          )}
        </p>
        <a
          href={
            "data:application/x-ndjson;charset=utf-8," +
            encodeURIComponent(template + "\n")
          }
          download="example.jsonl"
        >
          {t("下载模板", "Download template")}
        </a>

        <input
          type="file"
          accept=".jsonl"
          onChange={async (e) => {
            const f = e.target.files?.[0];
            if (f) {
              edit(await f.text());
              setName(f.name.replace(/\.jsonl$/, ""));
            }
          }}
        />
        <textarea
          aria-label="JSONL"
          placeholder={template}
          value={text}
          rows={7}
          onChange={(e) => edit(e.target.value)}
        />
        <input
          aria-label={t("题集名称", "Dataset name")}
          placeholder={t("题集名称", "Dataset name")}
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
        <Button
          disabled={!text}
          onClick={() => post("datasets/validate", { text }, show)}
        >
          {t("检查数据", "Validate")}
        </Button>
        {result && (
          <>
            <p>
              {t("可解析", "Parsed")} {result.size} {t("题", "items")} ·{" "}
              {result.errors.length} {t("项问题 · ", "issue(s) · ")}{" "}
              {result.version.slice(0, 12)}
            </p>
            {result.errors.map((e) => (
              <p key={e.line} className="negative">
                {t("第", "Line")} {e.line} {t("行 · ", " · ")}
                {e.reason}
              </p>
            ))}
            {result.rows.map((r) => (
              <details key={r.id}>
                <summary>
                  {r.id} · {r.question}
                </summary>
                {r.options.map((o, i) => (
                  <p key={i}>
                    {i === r.answer ? "✓ " : ""}
                    {o}
                  </p>
                ))}
                {r.explanation} · {r.source} · {r.review_method}
              </details>
            ))}
            <Button
              type="primary"
              disabled={!name.trim() || result.errors.length > 0}
              onClick={() =>
                post(
                  "datasets/freeze",
                  { text, name, version: result.version },
                  (d) => {
                    sets.refetch();
                    edit("");
                    setDone(d.version);
                  },
                )
              }
            >
              {t("冻结版本", "Freeze version")}
            </Button>
          </>
        )}
        {done && (
          <p>
            {t("已冻结", "Frozen")} {done.slice(0, 12)}
            {t("，可在新建评测中选择。", ". Select it in New Run.")}
          </p>
        )}
      </section>
      <a href="/api/v1/archive/v1" target="_blank" rel="noreferrer">
        {t("图文与裁判报告 · 只读", "Vision & judge reports · read-only")}
      </a>
    </>
  );
}

export function Designer({ catalog, sets, post, labels }) {
  const { t } = useLang();
  // Prefer the 410m default when registered; otherwise fall back to the
  // first model so the designer never starts from a missing registration.
  const initial =
    catalog.models["410m"] !== undefined
      ? "410m"
      : Object.keys(catalog.models)[0];
  const [cfg, state] = useState<Any>({
    model: initial,
    task: "openbookqa",
    stages: catalog.models[initial],
    size: 10,
    dtype: (catalog.dtypes?.[initial] || ["float16"]).includes("float16")
      ? "float16"
      : (catalog.dtypes?.[initial] || ["float16"])[0],
    seed: 42,
    shard: 50,
  });
  const [plan, show] = useState<Any>();
  const change = (patch) => {
    show(undefined);
    state({ ...cfg, ...patch });
  };
  const tasks = { ...catalog.tasks };
  sets.data?.forEach((d) => (tasks[d.version] = d.size));
  const stages = catalog.models[cfg.model];
  return (
    <section>
      <h2>{t("自定义实验", "Custom experiment")}</h2>
      <div className="inputs">
        <label>
          {t("模型", "Model")}
          <select
            value={cfg.model}
            onChange={(e) => {
              const dt = catalog.dtypes?.[e.target.value] || ["float16"];
              change({
                model: e.target.value,
                stages: catalog.models[e.target.value],
                dtype: dt.includes("float16") ? "float16" : dt[0],
              });
            }}
          >
            {Object.keys(catalog.models).map((m) => (
              <option key={m} value={m}>
                {labels[m]}
              </option>
            ))}
          </select>
        </label>
        <label>
          {t("题集", "Dataset")}
          <select
            value={cfg.task}
            onChange={(e) =>
              change({ task: e.target.value, size: tasks[e.target.value] })
            }
          >
            {Object.keys(tasks).map((t) => (
              <option key={t} value={t}>
                {shortTask(t, labels)} · {tasks[t]}
              </option>
            ))}
          </select>
        </label>
        <label>
          {t("推理精度", "Precision")}
          <select
            value={cfg.dtype}
            onChange={(e) => change({ dtype: e.target.value })}
          >
            {(catalog.dtypes?.[cfg.model] || ["float16"]).map((d) => (
              <option key={d} value={d}>
                {precision(d)}
              </option>
            ))}
          </select>
        </label>
        {["size", "seed", "shard"].map((k, i) => (
          <label key={k}>
            {t(["样本数", "随机种子", "分片大小"][i], ["Samples", "Seed", "Shard size"][i])}
            <input
              type="number"
              value={cfg[k]}
              min={i === 1 ? 0 : 1}
              max={[tasks[cfg.task], 4294967295, 500][i]}
              onChange={(e) => change({ [k]: Number(e.target.value) })}
            />
          </label>
        ))}
      </div>
      <p>
        {stages.length > 1
          ? t("选择至少两个阶段　", "Select at least two stages　")
          : t("单阶段模型：勾选阶段即可发起评估　", "Single-stage model: select the stage to run　")}
        {stages.map((s) => (
          <label key={s} className="chip">
            <input
              type="checkbox"
              checked={cfg.stages.includes(s)}
              onChange={() =>
                change({
                  stages: stages.filter(
                    (v) => cfg.stages.includes(v) !== (v === s),
                  ),
                })
              }
            />{" "}
            {s}
          </label>
        ))}
      </p>
      <p>
        {t(
          "零样本 · Batch 1 · 原始对数似然与长度归一化 · 并列取首项",
          "Zero-shot · Batch 1 · raw log-likelihood and length-normalized · ties go to the first option",
        )}
      </p>
      <Button
        disabled={cfg.stages.length < 1}
        onClick={() => {
          let key = crypto.randomUUID();
          post("experiments/preview", { ...cfg, key }, (p) =>
            show({ ...p, key }),
          );
        }}
      >
        {t("预览自定义实验", "Preview custom experiment")}
      </Button>
      {plan && (
        <>
          <p>
            {plan.runs.length} {t("个阶段，共", "stage(s), ")} {plan.total}{" "}
            {t("条预测　协议", " predictions　protocol ")}{" "}
            {plan.config.protocol.slice(0, 12)}
          </p>
          <p>
            {t("相对默认配置　", "Versus defaults　")}
            {[
              cfg.dtype !== "float16" ? precision(cfg.dtype) : "",
              cfg.shard !== 50 ? t("分片 ", "shard ") + cfg.shard : "",
              cfg.seed !== 42 ? t("种子 ", "seed ") + cfg.seed : "",
            ]
              .filter(Boolean)
              .join(" / ") ||
              t("精度、种子、分片相同", "precision, seed and shard unchanged")}
            。{t(
              "独立探索实验，仅恢复本任务校验通过的分片。",
              " Independent exploratory run; only shards validated for this task are reused.",
            )}
          </p>
          {plan.missing.length > 0 && (
            <p>
              {t("资源缺失 ", "Missing resources ")}
              {plan.missing.join("、")}
            </p>
          )}
          <Button
            type="primary"
            disabled={!!plan.missing.length}
            onClick={() =>
              post("experiments", {
                ...cfg,
                key: plan.key,
                preview: plan.preview,
              })
            }
          >
            {t("提交自定义实验", "Submit custom experiment")}
          </Button>
        </>
      )}
    </section>
  );
}

export function Controls({ stats, kind }) {
  const { t } = useLang();
  return (
    <section>
      <h2>
        {kind === "precision"
          ? t("精度对照 · FP16 → FP32", "Precision check · FP16 → FP32")
          : t("同条件复跑", "Same-condition rerun")}
      </h2>
      {stats.map((s) => (
        <details key={s.step}>
          <summary>
            {s.step}　{t("预测一致 ", "Predictions match ")}
            {((1 - s.changed / s.n) * 100).toFixed(2)}% ·{" "}
            {s.changed}/{s.n} {t("题改变", " changed")}
          </summary>
          <p>
            {t("对变错", "Right→Wrong")} {s.B}　{t("错变对", "Wrong→Right")}{" "}
            {s.C}　{t("准确率变化", "Accuracy change ")}{" "}
            {(100 * s.delta).toFixed(2)} pp　{t("并列", "Ties ")}
            {s.ties.join(" → ")}
            {t("归一化预测改变", "Normalized prediction changes ")}
            {s.norm_changed}
          </p>
          <p>
            {t("最大候选分数绝对差", "Max absolute score gap ")} {s.max_error}
            {t("耗时", "Time ")}
            {s.seconds.map((x) => x.toFixed(1)).join(" → ")} s
            {t("峰值", "Peak ")}
            {s.peak.join(" → ")} MiB
          </p>
          {s.details?.map((r) => (
            <details key={r.id}>
              <summary>
                {r.id}　{r.before} → {r.after}
                {r.changed ? t("预测变化", "Changed") : ""}
                {t("分差", "Gap ")} {r.gaps.map((x) => x.toFixed(5)).join(" → ")}
              </summary>
              <p>
                {t("正确下标", "Correct index")} {r.gold} ·{" "}
                {t("从 0 起算", "zero-based")}
              </p>
              {r.scores.map((scores, i) => (
                <p key={i}>{scores.map((x) => x.toFixed(6)).join(" / ")}</p>
              ))}
            </details>
          ))}
        </details>
      ))}
    </section>
  );
}

export function ControlDetails({ api, job }) {
  const { t } = useLang();
  const stats = useQuery({
    queryKey: ["control", job.id],
    queryFn: () => api("jobs/" + job.id + "/controls"),
  });
  return stats.data ? (
    <Controls stats={stats.data} kind={job.mode} />
  ) : (
    <p>
      {stats.error
        ? t("对照校验失败", "Control validation failed")
        : t("正在核验父实验…", "Validating parent experiment…")}
    </p>
  );
}

export function Pattern({ summary, code = "", filter }: Any) {
  const { t } = useLang();
  const codes = useCodes();
  const term = useTerm();
  const n = Object.values<number>(summary.counts).reduce((a, b) => a + b, 0);
  return (
    <>
      <div className="patterns">
        {["111", "000", "011", "001", "100", "110", "101", "010"].map((k) => (
          <button
            key={k}
            disabled={!filter}
            className={code === k ? "selected" : ""}
            onClick={() => filter?.(code === k ? "" : k)}
          >
            {k}　{codes[k]}
            <b>{summary.counts[k]}</b>
            <i style={{ width: (100 * summary.counts[k]) / n + "%" }} />
          </button>
        ))}
      </div>
      <p>
        {t("共", "Of ")} {n} {t("题，1 为正确。首末正确性相同、中期不同的有", " questions, 1 means correct. Same first/last correctness but different mid-stage: ")}{" "}
        {summary.counts["101"] + summary.counts["010"]} {t("题。", " questions.")}
      </p>
      {summary.categories.map((c) => (
        <div className="trend" key={c.name}>
          <b>{term(c.name) || t("答对题数", "Correct answers")}</b>
          {c.correct.map((x, i) => (
            <div key={i}>
              <small>
                {[t("早", "Early"), t("中", "Mid"), t("晚", "Late")][i]} {x}/
                {c.n}
              </small>
              <i style={{ width: (100 * x) / c.n + "%" }} />
            </div>
          ))}
        </div>
      ))}
    </>
  );
}
