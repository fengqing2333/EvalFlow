import { useState } from "react";
import { Button, Alert } from "antd";
import { useQuery } from "@tanstack/react-query";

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
export const stamp = (seconds) =>
  seconds ? new Date(seconds * 1000).toLocaleString("zh-CN") : "—";
export const shortTask = (name, labels) => labels[name] || name.slice(0, 10);

export function Health({ health, error }) {
  if (error)
    return (
      <Alert
        type="error"
        title="API 无响应，请检查 evalflow serve。关闭页面不会停止任务。"
      />
    );
  if (!health) return <p>正在获取执行进程状态…</p>;
  return (
    <div className={"health " + (health.online ? "" : "warning")}>
      <b>Worker · {phases[health.phase]}</b>　
      {health.gpu_busy ? "GPU 锁占用" : "GPU 锁空闲"}　心跳{" "}
      {stamp(health.heartbeat)}
      {!health.online && (
        <p>
          已尝试启动 {health.attempts} 次。
          {health.phase === "recovering"
            ? "正在等待进程就绪，请勿重复提交。"
            : health.worker_locked
              ? "已有进程持锁，请核对日志和心跳，切勿删除锁。"
              : "查看 artifacts/v3/worker.log 后运行 evalflow worker 恢复原队列。"}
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
        <h2>模型与训练阶段</h2>
        {Object.keys(catalog.models).map((m) => (
          <p key={m}>
            <b>{labels[m]}</b>　
            {catalog.models[m].map((s) => (
              <span key={s} className="chip">
                {s} {catalog.missing.includes(m + "/" + s) ? "缺失" : "✓"}
              </span>
            ))}
          </p>
        ))}
        <p>文件存在性预检，执行前核对权重哈希、分词器和设备。</p>
      </section>
      <section>
        <h2>选择题数据集</h2>
        {Object.keys(catalog.tasks).map((t) => (
          <span className="chip" key={t}>
            {labels[t]} · {catalog.tasks[t]} 题
          </span>
        ))}
        {sets.data?.map((d) => (
          <p key={d.version}>
            <b>{d.name}</b>　{d.size} 题　<code>{d.version}</code>
          </p>
        ))}
        <h2>导入 JSONL</h2>
        <p>
          每行一道单选题，answer 从 0 开始。审核后将 draft 改为
          approved。解析及出处仅用于本机复核。
        </p>
        <a
          href={
            "data:application/x-ndjson;charset=utf-8," +
            encodeURIComponent(template + "\n")
          }
          download="example.jsonl"
        >
          下载模板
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
          aria-label="题集名称"
          placeholder="题集名称"
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
        <Button
          disabled={!text}
          onClick={() => post("datasets/validate", { text }, show)}
        >
          检查数据
        </Button>
        {result && (
          <>
            <p>
              可解析 {result.size} 题 · {result.errors.length} 项问题 ·{" "}
              {result.version.slice(0, 12)}
            </p>
            {result.errors.map((e) => (
              <p key={e.line} className="negative">
                第 {e.line} 行 · {e.reason}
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
              冻结版本
            </Button>
          </>
        )}
        {done && <p>已冻结 {done.slice(0, 12)}，可在新建评测中选择。</p>}
      </section>
      <a href="/api/v1/archive/v1" target="_blank" rel="noreferrer">
        图文与裁判报告 · 只读
      </a>
    </>
  );
}

export function Designer({ catalog, sets, post, labels }) {
  const [cfg, state] = useState<Any>({
    model: "410m",
    task: "openbookqa",
    stages: catalog.models["410m"],
    size: 10,
    dtype: "float16",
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
      <h2>自定义实验</h2>
      <div className="inputs">
        <label>
          模型
          <select
            value={cfg.model}
            onChange={(e) =>
              change({
                model: e.target.value,
                stages: catalog.models[e.target.value],
                dtype: "float16",
              })
            }
          >
            {Object.keys(catalog.models).map((m) => (
              <option key={m} value={m}>
                {labels[m]}
              </option>
            ))}
          </select>
        </label>
        <label>
          题集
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
          推理精度
          <select
            value={cfg.dtype}
            onChange={(e) => change({ dtype: e.target.value })}
          >
            <option value="float16">FP16</option>
            {cfg.model === "410m" && <option value="float32">FP32</option>}
          </select>
        </label>
        {["size", "seed", "shard"].map((k, i) => (
          <label key={k}>
            {["样本数", "随机种子", "分片大小"][i]}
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
        选择至少两个阶段　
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
      <p>零样本 · Batch 1 · 原始对数似然与长度归一化 · 并列取首项</p>
      <Button
        disabled={cfg.stages.length < 2}
        onClick={() => {
          let key = crypto.randomUUID();
          post("experiments/preview", { ...cfg, key }, (p) =>
            show({ ...p, key }),
          );
        }}
      >
        预览自定义实验
      </Button>
      {plan && (
        <>
          <p>
            {plan.runs.length} 个阶段，共 {plan.total} 条预测　协议{" "}
            {plan.config.protocol.slice(0, 12)}
          </p>
          <p>
            相对默认配置　
            {[
              cfg.dtype !== "float16" ? "FP32" : "",
              cfg.shard !== 50 ? "分片 " + cfg.shard : "",
              cfg.seed !== 42 ? "种子 " + cfg.seed : "",
            ]
              .filter(Boolean)
              .join(" / ") || "精度、种子、分片相同"}
            。独立探索实验，仅恢复本任务校验通过的分片。
          </p>
          {plan.missing.length > 0 && <p>资源缺失 {plan.missing.join("、")}</p>}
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
            提交自定义实验
          </Button>
        </>
      )}
    </section>
  );
}

export function Controls({ stats, kind }) {
  return (
    <section>
      <h2>{kind === "precision" ? "精度对照 · FP16 → FP32" : "同条件复跑"}</h2>
      {stats.map((s) => (
        <details key={s.step}>
          <summary>
            {s.step}　预测一致 {((1 - s.changed / s.n) * 100).toFixed(2)}% ·{" "}
            {s.changed}/{s.n} 题改变
          </summary>
          <p>
            对变错 {s.B}　错变对 {s.C}　准确率变化 {(100 * s.delta).toFixed(2)}{" "}
            pp　并列 {s.ties.join(" → ")}　归一化预测改变 {s.norm_changed}
          </p>
          <p>
            最大候选分数绝对差 {s.max_error}　耗时{" "}
            {s.seconds.map((x) => x.toFixed(1)).join(" → ")} s　峰值{" "}
            {s.peak.join(" → ")} MiB
          </p>
          {s.details?.map((r) => (
            <details key={r.id}>
              <summary>
                {r.id}　{r.before} → {r.after}　{r.changed ? "预测变化" : ""}
                　分差 {r.gaps.map((x) => x.toFixed(5)).join(" → ")}
              </summary>
              <p>正确下标 {r.gold} · 从 0 起算</p>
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
  const stats = useQuery({
    queryKey: ["control", job.id],
    queryFn: () => api("jobs/" + job.id + "/controls"),
  });
  return stats.data ? (
    <Controls stats={stats.data} kind={job.mode} />
  ) : (
    <p>{stats.error ? "对照校验失败" : "正在核验父实验…"}</p>
  );
}

const codes = {
  "111": "始终正确",
  "000": "始终错误",
  "011": "中期起正确",
  "001": "仅晚期正确",
  "100": "中期起错误",
  "110": "晚期答错",
  "101": "中期错后恢复",
  "010": "仅中期正确",
};
export function Pattern({ summary, code = "", filter }: Any) {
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
        共 {n} 题，1 为正确。首末正确性相同、中期不同的有{" "}
        {summary.counts["101"] + summary.counts["010"]} 题。
      </p>
      {summary.categories.map((c) => (
        <div className="trend" key={c.name}>
          <b>{c.name || "答对题数"}</b>
          {c.correct.map((x, i) => (
            <div key={i}>
              <small>
                {["早", "中", "晚"][i]} {x}/{c.n}
              </small>
              <i style={{ width: (100 * x) / c.n + "%" }} />
            </div>
          ))}
        </div>
      ))}
    </>
  );
}
