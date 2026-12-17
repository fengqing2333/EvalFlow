import {
  Resources,
  Designer,
  ControlDetails,
  Controls,
  Pattern,
  Health,
  shortTask,
} from "./workbench";
import {
  LangProvider,
  LangToggle,
  useLang,
  useNames,
  usePhases,
  useStatuses,
  useStamp,
  useTerm,
  useViews,
} from "./i18n";
import { Trajectories } from "./trajectories";
import { createRoot } from "react-dom/client";
import { useState, useEffect, useRef } from "react";
import {
  QueryClient,
  QueryClientProvider,
  useQuery,
} from "@tanstack/react-query";
import { Button, ConfigProvider, Progress, Empty, Alert } from "antd";
import * as ec from "echarts";
import "./style.css";
type Any = Record<string, any>;
const offline = ["offline", "public"].includes(import.meta.env.MODE);
const labels: Any = {
  "410m": "Pythia 410M",
  "2.8b": "Pythia 2.8B",
  smol: "SmolLM2 1.7B",
  arc_easy: "ARC-Easy",
  hellaswag: "HellaSwag",
  openbookqa: "OpenBookQA",
};
const fmt = (x: number) => (100 * x).toFixed(2);
const pp = (x: number) => (x > 0 ? "+" : "") + fmt(x) + " pp";
const client = new QueryClient({ defaultOptions: { queries: { retry: 1 } } });
let data: Any = {};
let token = "";
async function api(path: string, body?: any) {
  if (offline) throw Error("只读");
  const res = await fetch(
    "/api/v1/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Token": token },
          body: JSON.stringify(body),
        }
      : {},
  );
  const obj = await res.json();
  if (!res.ok) throw Error(JSON.stringify(obj.detail));
  return obj;
}
function Chart({ d }) {
  const el = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const chart = ec.init(el.current!);
    chart.setOption({
      grid: { top: 8, left: 100, right: 65, bottom: 24 },
      xAxis: { max: 100, type: "value" },
      yAxis: { type: "category", data: [d.b, d.a] },
      series: [
        {
          type: "bar",
          barWidth: 17,
          label: { show: true, position: "right", formatter: "{c}%" },
          data: [
            { value: +fmt(d.after), itemStyle: { color: "#087b73" } },
            { value: +fmt(d.before), itemStyle: { color: "#91a5bf" } },
          ],
        },
      ],
    });
    const resize = () => chart.resize();
    window.addEventListener("resize", resize);
    return () => {
      chart.dispose();
      window.removeEventListener("resize", resize);
    };
  }, [d]);
  return <div ref={el} style={{ height: 112 }} />;
}
function App() {
  const [url, set] = useState(new URLSearchParams(location.hash.slice(1)));
  useEffect(() => {
    window.onhashchange = () =>
      set(new URLSearchParams(location.hash.slice(1)));
  }, []);
  const go = (args: Any) => {
    const u = new URLSearchParams(url);
    Object.entries(args).forEach(([k, v]) => u.set(k, v));
    location.hash = u.toString();
  };
  const view = url.get("view") || "实验总览",
    idx = Number(url.get("i")),
    group = url.get("g") || "",
    tag = url.get("tag") || "",
    page = Number(url.get("page"));
  const { t } = useLang();
  const names = useNames();
  const phases = usePhases();
  const statuses = useStatuses();
  const stamp = useStamp();
  const term = useTerm();
  const views = useViews();
  const [err, error] = useState(""),
    [cfg, conf] = useState<Any>({
      m: "410m",
      a: "step10000",
      b: "step143000",
      t: "arc_easy",
      formal: false,
    }),
    [plan, preview] = useState<Any>();
  const cat = useQuery({
    queryKey: ["catalog"],
    queryFn: () => api("catalog"),
    enabled: !offline,
    refetchInterval: 15000,
  });
  token = cat.data?.token;
  // Registered model display names come from the server (single source of
  // truth: the registry specs); merge them into the static label table so
  // newly registered models never render as blank names.
  if (cat.data?.names) Object.assign(labels, cat.data.names);
  const jobs = useQuery({
    queryKey: ["jobs"],
    queryFn: () => api("jobs"),
    enabled: !offline,
    refetchInterval: 4000,
  });
  const exports = useQuery({
    queryKey: ["exports"],
    queryFn: () => api("exports"),
    enabled: !offline && view === "实验报告",
  });
  const health = useQuery({
    queryKey: ["health"],
    queryFn: () => api("health"),
    enabled: !offline,
    refetchInterval: 3000,
  });
  const sets = useQuery({
    queryKey: ["datasets"],
    queryFn: () => api("datasets"),
    enabled: !offline,
  });
  sets.data?.forEach(
    (d) => (labels[d.version] = d.name + " · " + d.version.slice(0, 6)),
  );
  const list: Any[] = offline ? [] : jobs.data || [],
    completed = list
      .filter(
        (x) =>
          x.status === "complete" || (x.mode === "formal" && x.current >= 3),
      )
      .sort(
        (a, b) => Number(b.mode === "formal") - Number(a.mode === "formal"),
      );
  const requested = url.get("id");
  const id = completed.some((j) => j.id === requested)
    ? requested!
    : completed[0]?.id;
  const job = completed.find((j) => j.id === id);
  const start = Math.floor(idx / 3) * 3;
  const reset = {
    code: "",
    category: "",
    flag: "",
    saved: 0,
    sample: "",
    tp: 0,
  };
  const active = list.find((x) => x.status === "running")?.id;
  useEffect(() => {
    if (offline || !active) return;
    const s = new EventSource("/api/v1/jobs/" + active + "/events");
    let pending = 0;
    s.onmessage = () => {
      if (!pending)
        pending = window.setTimeout(() => {
          pending = 0;
          jobs.refetch();
        }, 250);
    };
    return () => {
      clearTimeout(pending);
      s.close();
    };
  }, [active]);
  const report = useQuery({
    queryKey: [
      "report",
      id,
      completed.find((x) => x.id === id)?.current,
      completed.find((x) => x.id === id)?.status,
    ],
    queryFn: () => api("jobs/" + id + "/report"),
    enabled: !offline && !!id,
  });
  const rows: Any[] = offline ? data.report : report.data || [],
    d = rows[idx];
  const samples = useQuery({
    queryKey: ["samples", id, idx, group, page, tag],
    queryFn: () =>
      api(
        "jobs/" +
          id +
          "/samples?" +
          new URLSearchParams({
            index: String(idx),
            group,
            page: String(page),
            tag,
          }),
      ),
    enabled: !offline && !!d && !d.single && view === "对照分析",
  });
  const cases = offline
    ? data.demo.filter((x) => !group || x.group === group)
    : samples.data?.rows || [];
  async function post(
    path,
    body = {},
    cb = (x: any) => go({ view: "运行中心" }),
  ) {
    try {
      error("");
      const v = await api(path, body);
      cb(v);
      jobs.refetch();
    } catch (e) {
      error(String(e));
    }
  }
  const choose = (i, id2 = id) =>
    go({
      ...reset,
      i,
      id: id2 || "",
      view: "对照分析",
      g: "",
      page: 0,
      tag: "",
    });
  const select = (v, options, fn) => (
    <select value={v} onChange={(e) => fn(e.target.value)}>
      {options.map(([k, n]) => (
        <option key={k} value={k}>
          {n}
        </option>
      ))}
    </select>
  );
  const form = (k, values) =>
    select(
      cfg[k],
      values.map((v) => [v, labels[v] || v]),
      (v) => {
        preview(undefined);
        conf({
          ...cfg,
          [k]: v,
          ...(k === "m"
            ? {
                a: cat.data.models[v][0],
                b: cat.data.models[v][2] ?? cat.data.models[v][0],
              }
            : {}),
        });
      },
    );
  return (
    <>
      <header>
        <strong>
          <span>EF</span> EvalFlow
        </strong>
        <small>
          {offline
            ? t("离线只读", "Offline read-only")
            : health.error
              ? t("API 离线", "API offline")
              : t("本机工作台　 ·　Worker ", "Local workbench　 ·　Worker ") +
                (phases[health.data?.phase] || t("连接中", "connecting"))}
        </small>
        <LangToggle />
      </header>
      <nav>
        {(offline
          ? ["实验总览", "对照分析", ...(data.research ? ["实验报告"] : [])]
          : [
              "实验总览",
              "资源管理",
              "新建评测",
              "运行中心",
              "对照分析",
              "变化轨迹",
              "实验报告",
            ]
        ).map((v) => (
          <button
            className={view === v ? "on" : ""}
            key={v}
            onClick={() =>
              go({ view: v, ...(!url.get("id") && id ? { id } : {}) })
            }
          >
            {views(v)}
          </button>
        ))}
      </nav>
      <main>
        <div className="line">
          <h1>{views(view)}</h1>
          {!offline &&
            ["实验总览", "对照分析", "变化轨迹", "实验报告"].includes(view) &&
            completed.length > 0 &&
            select(
              id,
              completed.map((j) => [
                j.id,
                (j.legacy ? t("归档只读 · ", "Archived · ") : "") +
                  (names[j.mode] || j.mode) +
                  " · " +
                  (j.mode === "formal"
                    ? t("全矩阵", "full matrix")
                    : j.runs[0][0] + " / " + shortTask(j.runs[0][2], labels)) +
                  " · " +
                  j.id.slice(0, 8),
              ]),
              (v) => go({ ...reset, id: v, i: 0, page: 0, g: "", tag: "" }),
            )}
        </div>
        {(err || jobs.error || cat.error || report.error || samples.error) && (
          <Alert
            type="error"
            title={
              err ||
              t(
                "连接或数据异常，请检查本机服务与运行记录",
                "Connection or data error. Check the local service and run records.",
              )
            }
          />
        )}
        {!offline && ["运行中心", "实验总览"].includes(view) && (
          <Health health={health.data} error={health.error} />
        )}
        {!offline && view === "实验总览" && (
          <div className="recent">
            <b>{t("最近实验", "Recent runs")}</b>
            {list.slice(0, 3).map((j) => (
              <button
                key={j.id}
                onClick={() =>
                  j.status === "complete"
                    ? choose(0, j.id)
                    : go({ view: "运行中心" })
                }
              >
                {names[j.mode]} · {j.id.slice(0, 6)}　{j.done}/{j.total}
              </button>
            ))}
            <button onClick={() => go({ view: "运行中心" })}>
              {t("异常", "Failed")}{" "}
              {
                list.filter((j) => ["failed", "interrupted"].includes(j.status))
                  .length
              }{" "}
              ↗
            </button>
            <button onClick={() => go({ ...reset,view: "变化轨迹", saved: 1 })}>
              {t("待复查", "To review")} ↗
            </button>
          </div>
        )}
        {!offline && view === "资源管理" && cat.data && (
          <Resources
            catalog={cat.data}
            sets={sets}
            post={post}
            labels={labels}
          />
        )}
        {!offline && view === "新建评测" && cat.data && (
          <Designer
            catalog={cat.data}
            sets={sets}
            post={post}
            labels={labels}
          />
        )}
        {!offline && view === "运行中心" && (
          <p>
            {t("排队", "Queued")}{" "}
            {list.filter((j) => j.status === "queued").length}{" "}
            {t("项　·　进度仅统计通过校验的分片", " items　·　progress counts only shards that passed validation")}
          </p>
        )}
        {view === "变化轨迹" && job && job.runs.length >= 3 && (
          <>
            <select
              value={start}
              onChange={(e) =>
                go({
                  ...reset,
                  i: Number(e.target.value),
                  page: 0,
                  g: "",
                  tag: "",
                })
              }
            >
              {job.runs.map((r, k) =>
                k % 3 === 0 ? (
                  <option key={k} value={k}>
                    {labels[r[0]]} / {shortTask(r[2], labels)}
                  </option>
                ) : null,
              )}
            </select>
            <Trajectories {...{ api, job, start, url, go, post }} />
          </>
        )}
        {view === "变化轨迹" && (!job || job.runs.length < 3) && (
          <p>{t("请选择一份已完成的三阶段实验。", "Select a completed three-stage experiment.")}</p>
        )}
        {view === "实验报告" &&
          (offline ? (
            <>
              <p>
                {t(
                  "三阶段轨迹按早、中、晚顺序展示。区分真实汇总与对照分析中的模拟逐题示例。",
                  "Three-stage trajectories are shown in early-mid-late order. Real summaries are kept apart from the simulated per-item examples in Comparison.",
                )}
              </p>
              {data.research?.map((item, i) => (
                <section key={i}>
                  <h2>{item.title}</h2>
                  <Pattern summary={item.summary} />
                </section>
              ))}
              {data.precision && (
                <Controls kind="precision" stats={data.precision} />
              )}
              <p>
                {t(
                  "地理试验集由 AI 编写与复核，未经独立人审。结果仅作探索。",
                  "The geography pilot set was AI-written and AI-reviewed without independent human review. Exploratory only.",
                )}
              </p>
            </>
          ) : (
            <>
              <section>
                <h2>{t("实验来源", "Run provenance")}</h2>
                <p>
                  {t(
                    "本机报告保留真实逐题证据。公开版包含通过核验的汇总与独立模拟示例。",
                    "The local report keeps real per-item evidence. The public build contains verified summaries plus independent simulated examples.",
                  )}
                </p>
                {job && (
                  <>
                    <b>
                      {job.legacy ? t("归档只读", "Archived") : t("本机实验", "Local run")} ·{" "}
                      {job.id}
                    </b>
                    <p>
                      {stamp(job.created)} · {job.total}{" "}
                      {t("条预测 · ", " predictions · ")}
                      {job.config?.dtype || "float16"} · {names[job.mode]}
                    </p>
                    {job.parent && (
                      <Button
                        onClick={() => go({ ...reset, id: job.parent, i: 0 })}
                      >
                        {t("父任务", "Parent")} {job.parent.slice(0, 8)}
                      </Button>
                    )}
                    {job.config && (
                      <p>
                        {t("种子", "Seed")} {job.config.seed} ·{" "}
                        {t("分片", "shard")} {job.config.shard} ·{" "}
                        {t("协议", "protocol")} {job.config.protocol}
                      </p>
                    )}
                    {list
                      .filter((j) => j.parent === id)
                      .map((j) => (
                        <Button
                          key={j.id}
                          disabled={j.status !== "complete"}
                          onClick={() => go({ ...reset, id: j.id, i: 0 })}
                        >
                          {names[j.mode]} · {j.id.slice(0, 8)}
                        </Button>
                      ))}
                    <p>
                      <Button onClick={() => window.print()}>
                        {t("打印本机报告", "Print local report")}
                      </Button>
                    </p>
                  </>
                )}
                {exports.data?.ready ? (
                  <a href="/api/v1/public">
                    {t("下载已核验的公开合集", "Download verified public bundle")}
                  </a>
                ) : (
                  <span>
                    {t(
                      "公开合集尚未生成或未通过校验",
                      "Public bundle not generated or failed validation",
                    )}
                  </span>
                )}
                　<a href="/api/v1/archive/v1">
                  {t("图文与裁判报告", "Vision & judge reports")}
                </a>
              </section>
              {job && ["precision", "repeat"].includes(job.mode) && (
                <ControlDetails api={api} job={job} />
              )}
              {rows.map((r, i) => (
                <section key={i}>
                  <h2>
                    {labels[r.model]} · {shortTask(r.task, labels)}
                    {r.single ? ` · ${r.a}` : ` / ${r.a} → ${r.b}`}
                  </h2>
                  <p>
                    {r.n} {t("题 · ", " items · ")}
                    {r.single ? (
                      <>
                        {t("准确率", "acc")} {fmt(r.acc)}% ·{" "}
                        {t("长度归一化", "length-normalized")} {fmt(r.acc_norm)}%{" "}
                        · {t("归一化翻转", "norm flips")} {r.flips}
                      </>
                    ) : (
                      <>
                        {pp(r.delta)} · {t("对变错", "R→W")} {r.B} ·{" "}
                        {t("错变对", "W→R")} {r.C}
                      </>
                    )}{" "}
                    · {term(r.label)}
                  </p>
                  {!r.single && <Chart d={r} />}
                  <Button onClick={() => choose(i)}>
                    {t("查看证据", "View evidence")}
                  </Button>
                </section>
              ))}
            </>
          ))}
        {!offline && view === "新建评测" && cat.data && (
          <section>
            <h2>{t("选择评测条件", "Choose evaluation conditions")}</h2>
            {completed.some(
              (j) => j.mode === "formal" && j.status === "complete",
            ) && (
              <p>
                {t("复查已完成的正式矩阵，可在", "To review the completed formal matrix, open ")}
                <Button
                  onClick={() =>
                    choose(
                      0,
                      completed.find(
                        (j) => j.mode === "formal" && j.status === "complete",
                      )!.id,
                    )
                  }
                >
                  {t("对照分析", "Comparison")}
                </Button>
                {t("选择阶段并发起受控复跑。", " and launch a controlled replay from a stage.")}
              </p>
            )}
            {select(
              String(cfg.formal),
              [
                ["false", t("两阶段试跑", "Two-stage pilot")],
                ["true", t("完整矩阵", "Full matrix")],
              ],
              (v) => {
                conf({ ...cfg, formal: v === "true" });
                preview(undefined);
              },
            )}
            {!cfg.formal && (
              <div className="line">
                {form("m", Object.keys(cat.data.models))}
                {form("t", Object.keys(cat.data.tasks))}
                {(cat.data.models[cfg.m] || []).length > 1 ? (
                  <>
                    {form("a", cat.data.models[cfg.m])} →{" "}
                    {form("b", cat.data.models[cfg.m])}
                  </>
                ) : (
                  <span>
                    {t(
                      "单阶段模型 · 请用上方自定义实验",
                      "Single-stage model · use the custom experiment above",
                    )}
                  </span>
                )}
              </div>
            )}
            <p>
              {t(
                "FP16　·　零样本　·　Batch 1　·　单卡串行",
                "FP16　·　zero-shot　·　Batch 1　·　single GPU, serial",
              )}
            </p>
            <Button
              disabled={
                !cfg.formal && (cat.data.models[cfg.m] || []).length < 2
              }
              onClick={() => {
                const key = crypto.randomUUID();
                post("jobs/preview", { ...cfg, key }, (p) =>
                  preview({ ...p, key }),
                );
              }}
            >
              {t("预览计划", "Preview plan")}
            </Button>
            {plan && (
              <>
                <h3>
                  {plan.runs.length} {t("个条件　", " conditions　")}
                  {plan.total} {t("条预测", " predictions")}
                </h3>
                <p>
                  {plan.missing.length
                    ? t("缺少资源 ", "Missing resources ") +
                      plan.missing.join("、")
                    : t("资源就绪，执行前重新校验哈希", "Resources ready. Hashes are re-checked before execution.")}
                </p>
                <Button
                  type="primary"
                  disabled={!!plan.missing.length}
                  onClick={() => post("jobs", { ...cfg, key: plan.key })}
                >
                  {t("确认提交", "Submit")}
                </Button>
              </>
            )}
          </section>
        )}
        {!offline &&
          view === "运行中心" &&
          list.map((j) => (
            <section key={j.id}>
              <div className="line">
                <b>
                  {labels[j.runs[j.current || 0][0]]}　
                  {j.runs[j.current || 0][1]} ·{" "}
                  {shortTask(j.runs[j.current || 0][2], labels)}　
                  {j.legacy ? "归档只读" : names[j.mode]}
                </b>
                <em>{statuses[j.status]}</em>
              </div>
              <Progress percent={Math.floor((100 * j.done) / j.total)} />
              <p>
                {j.done} / {j.total} {t("条　·　峰值", " items　·　peak")}{" "}
                {j.peak || "—"} MiB　·　{t("尝试", "attempts")} {j.attempt}　·
                　{j.id.slice(0, 8)}
              </p>
              {j.status === "queued" && (
                <p>
                  {t("已等候", "Waiting for ")}{" "}
                  {Math.max(0, Math.round(Date.now() / 1000 - j.created))}{" "}
                  {t("秒 · ", "s · ")}
                  {health.data?.gpu_busy
                    ? t("等待显卡", "waiting for GPU")
                    : health.data?.online
                      ? t("等待领取", "waiting to be claimed")
                      : t("等待 Worker 恢复", "waiting for worker recovery")}
                </p>
              )}
              {j.status === "running" && (
                <p>
                  {phases[j.phase] || t("执行中", "Executing")} ·{" "}
                  {t("最近进度", "last progress ")}
                  {stamp(j.progress_at)}
                </p>
              )}
              {j.recovered && (
                <p>{t("租约过期后已自动恢复一次", "Auto-recovered once after lease expiry")}</p>
              )}
              {j.history.map((h, i) => (
                <small key={i}>
                  #{i + 1} {h.status || t("执行中", "Executing")}{" "}
                  {Math.round((h.end || Date.now() / 1000) - h.start)} s
                </small>
              ))}
              <p>
                {j.error?.startsWith("Mismatch:")
                  ? t("不可比 · ", "Incomparable · ") + j.error
                  : j.error}
              </p>
              {j.status === "complete" ? (
                <Button onClick={() => choose(0, j.id)}>
                  {t("查看对照", "View comparison")}
                </Button>
              ) : (
                [
                  "running",
                  "queued",
                  "stopped",
                  "interrupted",
                  "failed",
                ].includes(j.status) && (
                  <Button
                    onClick={() =>
                      post(
                        "jobs/" +
                          j.id +
                          (["running", "queued"].includes(j.status)
                            ? "/stop"
                            : "/resume"),
                      )
                    }
                  >
                    {["running", "queued"].includes(j.status)
                      ? t("停止", "Stop")
                      : t("恢复", "Resume")}
                  </Button>
                )
              )}
            </section>
          ))}
        {["实验总览", "对照分析"].includes(view) && !rows.length && (
          <Empty
            description={
              report.isFetching
                ? t("读取中", "Loading")
                : t("尚无完整实验，请先提交评测", "No completed runs yet. Submit an evaluation first.")
            }
          />
        )}
        {view === "实验总览" && rows.length > 0 && (
          <>
            {!offline && rows[0].exported && (
              <a href={"/api/v1/jobs/" + id + "/export"}>
                {t("下载该实验的公开报告", "Download this run's public report")}
              </a>
            )}
            {!offline && job && ["precision", "repeat"].includes(job.mode) && (
              <ControlDetails api={api} job={job} />
            )}
            {rows.length === 27 && (
              <div className="summary">
                <div>
                  <small>{t("正式预测", "Formal predictions")}</small>
                  <b>
                    {rows.reduce((n, r) => n + r.n, 0).toLocaleString("en-US")}
                  </b>
                </div>
                <div>
                  <small>{t("首末对照", "First↔last pairs")}</small>
                  <b>{t("9 组", "9")}</b>
                </div>
                <div>
                  <small>{t("相邻阶段", "Adjacent stages")}</small>
                  <b>{t("18 组", "18")}</b>
                </div>
                <div>
                  <small>{t("退化告警", "Degradation alerts")}</small>
                  <b>
                    {rows.filter((r) => r.label === "退化告警").length}{" "}
                    {t("组", "")}
                  </b>
                </div>
              </div>
            )}
            <p>
              {t(
                "同一规格、同一题序下的准确率变化　·　pp 表示百分点　·　点击卡片查看翻转与区间",
                "Accuracy change under identical specs and item order　·　pp = percentage points　·　click a card for flips and intervals",
              )}
            </p>
            <div className="grid">
              {rows.map((r, i) =>
                rows.length !== 27 || i % 3 === 0 ? (
                  <section
                    key={i}
                    tabIndex={0}
                    role="button"
                    onKeyDown={(e) => {
                      if (e.key === "Enter") choose(i);
                    }}
                    onClick={() => choose(i)}
                  >
                    <small>
                      {labels[r.model]}　/　{shortTask(r.task, labels)}
                    </small>
                    <h1 className={!r.single && r.delta < 0 ? "neg" : ""}>
                      {r.single ? fmt(r.acc) + "%" : pp(r.delta)}
                    </h1>
                    <b>{term(r.label)}</b>
                    {!r.single && <Chart d={r} />}
                    <p>
                      {r.single ? (
                        <>
                          {r.n} {t("题　·　归一化", " items　·　norm")}{" "}
                          {fmt(r.acc_norm)}%　·　{t("翻转", "flips")} {r.flips}
                          　↗
                        </>
                      ) : (
                        <>
                          {r.n} {t("题　·　对变错", " items　·　R→W")} {r.B}
                          　·　{t("错变对", "W→R")} {r.C}　↗
                        </>
                      )}
                    </p>
                  </section>
                ) : null,
              )}
            </div>
          </>
        )}
        {view === "对照分析" && d && (
          d.single ? (
            <section>
              <h2>
                {labels[d.model]} · {shortTask(d.task, labels)} · {d.a}
              </h2>
              <p>
                {d.n} {t("题 · ", " items · ")}
                {t("准确率", "acc")} {fmt(d.acc)}% ·{" "}
                {t("长度归一化", "length-normalized")} {fmt(d.acc_norm)}% ·{" "}
                {t("归一化翻转", "norm flips")} {d.flips}
              </p>
              <p>
                {term(d.label)}
                {t("；单条件实验无对照。", "; single-condition run, no comparison. ")}
                {!offline && (
                  <a href={"/api/v1/jobs/" + id + "/evidence"} download>
                    {t("下载逐题证据（JSON）", "Download per-item evidence (JSON)")}
                  </a>
                )}
              </p>
            </section>
          ) : (
          <>
            {select(
              idx,
              rows.map((r, i) => [
                i,
                labels[r.model] +
                  " / " +
                  shortTask(r.task, labels) +
                  " / " +
                  r.a +
                  " → " +
                  r.b,
              ]),
              (v) => choose(v),
            )}
            {!offline && job?.runs.length >= 3 && (
              <Button onClick={() => go({ view: "变化轨迹", id })}>
                查看三阶段轨迹
              </Button>
            )}
            {!offline && job && ["precision", "repeat"].includes(job.mode) && (
              <ControlDetails api={api} job={job} />
            )}
            <section>
              <div className="line">
                <h2>
                  {pp(d.delta)}　{term(d.label)}
                </h2>
                {!offline && rows.length === 27 && (
                  <Button
                    onClick={() => post("jobs/" + id + "/replay?index=" + idx)}
                  >
                    {job?.legacy
                      ? t("选取样本建立新基线", "Pick samples as new baseline")
                      : t("受控复跑", "Controlled replay")}
                  </Button>
                )}
              </div>
              {d.replay?.map((v, i) => (
                <p key={i}>
                  {i === 0 ? t("基线", "Baseline") : t("候选", "Candidate")}
                  {t("复跑 · 最大分差", " replay · max score gap ")}{" "}
                  {v.max_error} · {t("预测变化", "prediction changes ")}
                  {v.changed} {t("题", "items")}
                </p>
              ))}
              <Chart d={d} />
              {!offline && samples.data?.provenance && (
                <details>
                  <summary>{t("运行来源与校验摘要", "Run provenance and validation")}</summary>
                  {samples.data.provenance.map((v, k) => (
                    <p key={k}>
                      {k === 0 ? t("基线", "Baseline") : t("候选", "Candidate")} ·{" "}
                      {v.device} · {v.seconds.toFixed(1)} s<br />
                      {t("权重修订", "Revision")} {v.revision}
                      <br />
                      {t("分词器", "Tokenizer")} {v.tokenizer}
                      <br />
                      {t("题序与内容", "Item order and content")} {v.manifest}
                    </p>
                  ))}
                </details>
              )}
              <p>
                95% CI [{d.ci.map(pp).join(", ")}]　McNemar p ={" "}
                {d.p.toPrecision(4)}　Holm ={" "}
                {d.holm?.toPrecision(4) ?? t("不适用", "n/a")}
              </p>
              <p>
                {t(
                  "✓ 表示正确选项，● 表示模型预测。按原始对数似然评分，数值越大越优。",
                  "✓ marks the correct option, ● the model's prediction. Scored by raw log-likelihood; higher is better.",
                )}
              </p>
              <p>
                {d.holm != null
                  ? t(
                      "告警需同时满足变化 ≤ −1 pp、区间上界 < 0、Holm p < 0.05。",
                      "An alert requires change ≤ −1 pp, CI upper bound < 0 and Holm p < 0.05.",
                    )
                  : t("探索对照，未纳入正式告警。", "Exploratory pair; not part of formal alerting.")}
                {t("归一化变化", "Normalized change")} {pp(d.norm_delta)}
                {t("，仍错但换选项", "; still wrong but changed option ")}{" "}
                {d.wrong_changed} {t("题。", "items.")}
              </p>
              {["", "A", "B", "C", "D"].map((g, i) => (
                <Button
                  key={g}
                  type={group === g ? "primary" : "default"}
                  onClick={() => go({ g, page: 0 })}
                >
                  {[
                    t("全部", "All"),
                    t("均对", "Both right"),
                    t("对变错", "R→W"),
                    t("错变对", "W→R"),
                    t("均错", "Both wrong"),
                  ][i]}{" "}
                  {g ? d[g] : d.n}
                </Button>
              ))}
              <details>
                <summary>{t("切片统计", "Slice statistics")}</summary>
                {d.slices.map((s) => (
                  <p key={s.name}>
                    <Button
                      disabled={offline}
                      onClick={() => go({ tag: s.name, page: 0 })}
                    >
                      {term(s.name)}
                    </Button>{" "}
                    {s.n} {t("题　", " items　")}B {s.B}　C {s.C}
                    {s.delta === null ? t("仅计数", " count only") : pp(s.delta)}
                  </p>
                ))}
              </details>
            </section>
            <h2>
              {offline
                ? t(
                    "自制示例 · 模拟分数，独立于上方真实统计",
                    "Curated examples · simulated scores, independent of the real statistics above",
                  )
                : t("逐题复查 ", "Per-item review ") +
                  (samples.data?.total ?? "")}
            </h2>
            {tag && (
              <Button onClick={() => go({ tag: "", page: 0 })}>{tag} ×</Button>
            )}
            {cases.map(({ left: a, right: b, group: g }) => (
              <section key={a.id}>
                <small>
                  {g}　/　{a.id}
                </small>
                <h3>{a.prompt}</h3>
                <table>
                  <thead>
                    <tr>
                      <th>{t("选项", "Choice")}</th>
                      <th>{t("基线", "Baseline")}</th>
                      <th>{t("候选", "Candidate")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {a.choices.map((c, i) => (
                      <tr key={i}>
                        <td>
                          {i === a.gold ? "✓ " : ""}
                          {c}
                        </td>
                        {[a, b].map((r, k) => (
                          <td key={k}>
                            {i === r.prediction ? "● " : ""}
                            {r.raw[i][0].toFixed(4)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            ))}
            {!offline && (
              <>
                <Button disabled={!page} onClick={() => go({ page: page - 1 })}>
                  {t("上一页", "Previous")}
                </Button>
                <Button
                  disabled={(page + 1) * 10 >= samples.data?.total}
                  onClick={() => go({ page: page + 1 })}
                >
                  {t("下一页", "Next")}
                </Button>
              </>
            )}
          </>
          )
        )}
      </main>
    </>
  );
}
if (offline)
  data = JSON.parse(document.getElementById("payload")!.textContent!);
createRoot(document.getElementById("root")!).render(
  <ConfigProvider
    button={{ autoInsertSpace: false }}
    theme={{ token: { colorPrimary: "#087b73" } }}
  >
    <QueryClientProvider client={client}>
      <LangProvider>
        <App />
      </LangProvider>
    </QueryClientProvider>
  </ConfigProvider>,
);
