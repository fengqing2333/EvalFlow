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
const offline = import.meta.env.MODE === "offline";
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
  const jobs = useQuery({
    queryKey: ["jobs"],
    queryFn: () => api("jobs"),
    enabled: !offline,
    refetchInterval: 4000,
  });
  const list: Any[] = offline ? [] : jobs.data || [],
    completed = list
      .filter(
        (x) =>
          x.status === "complete" || (x.mode === "formal" && x.current >= 3),
      )
      .sort(
        (a, b) => Number(b.mode === "formal") - Number(a.mode === "formal"),
      );
  const id = url.get("id") || completed[0]?.id;
  const active = list.find((x) => x.status === "running")?.id;
  useEffect(() => {
    if (offline || !active) return;
    const s = new EventSource("/api/v1/jobs/" + active + "/events");
    s.onmessage = () => jobs.refetch();
    return () => s.close();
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
    enabled: !offline && !!d && view === "对照分析",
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
    go({ i, id: id2 || "", view: "对照分析", g: "", page: 0, tag: "" });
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
            ? { a: cat.data.models[v][0], b: cat.data.models[v][2] }
            : {}),
        });
      },
    );
  return (
    <>
      <header>
        <strong>▥　EvalFlow</strong>
        <small>V2.0　 /　{offline ? "离线只读" : "本机工作台"}</small>
      </header>
      <nav>
        {(offline
          ? ["实验总览", "对照分析"]
          : ["实验总览", "新建评测", "运行中心", "对照分析"]
        ).map((v) => (
          <button
            className={view === v ? "on" : ""}
            key={v}
            onClick={() => go({ view: v })}
          >
            {v}
          </button>
        ))}
      </nav>
      <main>
        <div className="line">
          <h1>{view}</h1>
          {!offline &&
            completed.length > 0 &&
            select(
              id,
              completed.map((j) => [
                j.id,
                (
                  {
                    formal: "正式矩阵",
                    pilot: "试跑",
                    replay: "受控复跑",
                  } as Any
                )[j.mode] +
                  " · " +
                  j.id.slice(0, 8),
              ]),
              (v) => go({ id: v, i: 0, page: 0, g: "", tag: "" }),
            )}
        </div>
        {(err || jobs.error || cat.error || report.error || samples.error) && (
          <Alert
            type="error"
            title={err || "连接或数据异常，请检查本机服务与运行记录"}
          />
        )}
        {!offline && view === "新建评测" && cat.data && (
          <section>
            <h2>选择评测条件</h2>
            {completed.some(
              (j) => j.mode === "formal" && j.status === "complete",
            ) && (
              <p>
                复查已完成的正式矩阵，可在{" "}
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
                  对照分析
                </Button>{" "}
                选择阶段并发起受控复跑。
              </p>
            )}
            {select(
              String(cfg.formal),
              [
                ["false", "两阶段试跑"],
                ["true", "完整矩阵"],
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
                {form("a", cat.data.models[cfg.m])} →{" "}
                {form("b", cat.data.models[cfg.m])}
              </div>
            )}
            <p>FP16　·　零样本　·　Batch 1　·　单卡串行</p>
            <Button
              onClick={() => {
                const key = crypto.randomUUID();
                post("jobs/preview", { ...cfg, key }, (p) =>
                  preview({ ...p, key }),
                );
              }}
            >
              预览计划
            </Button>
            {plan && (
              <>
                <h3>
                  {plan.runs.length} 个条件　{plan.total} 条预测
                </h3>
                <p>
                  {plan.missing.length
                    ? "缺少资源 " + plan.missing.join("、")
                    : "资源就绪，执行前重新校验哈希"}
                </p>
                <Button
                  type="primary"
                  disabled={!!plan.missing.length}
                  onClick={() => post("jobs", { ...cfg, key: plan.key })}
                >
                  确认提交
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
                  {j.runs[j.current || 0].slice(1).join(" · ")}
                </b>
                <em>
                  {
                    (
                      {
                        running: "运行中",
                        queued: "排队",
                        complete: "已完成",
                        validating: "校验中",
                        failed: "失败",
                        stopped: "已停止",
                        stopping: "正在停止",
                        interrupted: "已中断",
                      } as Any
                    )[j.status]
                  }
                </em>
              </div>
              <Progress percent={Math.floor((100 * j.done) / j.total)} />
              <p>
                {j.done} / {j.total} 条　·　峰值 {j.peak || "—"} MiB　·　尝试{" "}
                {j.attempt}　·　{j.id.slice(0, 8)}
              </p>
              {j.history.map((h, i) => (
                <small key={i}>
                  #{i + 1} {h.status || "执行中"}{" "}
                  {Math.round((h.end || Date.now() / 1000) - h.start)} s　
                </small>
              ))}
              <p>
                {j.error?.startsWith("Mismatch:")
                  ? "不可比 · " + j.error
                  : j.error}
              </p>
              {j.status === "complete" ? (
                <Button onClick={() => choose(0, j.id)}>查看对照</Button>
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
                    {["running", "queued"].includes(j.status) ? "停止" : "恢复"}
                  </Button>
                )
              )}
            </section>
          ))}
        {["实验总览", "对照分析"].includes(view) && !rows.length && (
          <Empty
            description={
              report.isFetching ? "读取中" : "尚无完整实验，请先提交评测"
            }
          />
        )}
        {view === "实验总览" && rows.length > 0 && (
          <>
            {!offline && rows[0].exported && (
              <a href={"/api/v1/jobs/" + id + "/export"}>
                下载已核验的公开报告
              </a>
            )}
            {rows.length === 27 && (
              <div className="summary">
                <div>
                  <small>正式预测</small>
                  <b>
                    {rows.reduce((n, r) => n + r.n, 0).toLocaleString("en-US")}
                  </b>
                </div>
                <div>
                  <small>首末对照</small>
                  <b>9 组</b>
                </div>
                <div>
                  <small>相邻阶段</small>
                  <b>18 组</b>
                </div>
                <div>
                  <small>退化告警</small>
                  <b>{rows.filter((r) => r.label === "退化告警").length} 组</b>
                </div>
              </div>
            )}
            <p>
              同一规格、同一题序下的准确率变化　·　pp
              表示百分点　·　点击卡片查看翻转与区间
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
                      {labels[r.model]}　/　{labels[r.task]}
                    </small>
                    <h1 className={r.delta < 0 ? "neg" : ""}>{pp(r.delta)}</h1>
                    <b>{r.label}</b>
                    <Chart d={r} />
                    <p>
                      {r.n} 题　·　对变错 {r.B}　·　错变对 {r.C}　↗
                    </p>
                  </section>
                ) : null,
              )}
            </div>
          </>
        )}
        {view === "对照分析" && d && (
          <>
            {select(
              idx,
              rows.map((r, i) => [
                i,
                labels[r.model] +
                  " / " +
                  labels[r.task] +
                  " / " +
                  r.a +
                  " → " +
                  r.b,
              ]),
              (v) => choose(v),
            )}
            <section>
              <div className="line">
                <h2>
                  {pp(d.delta)}　{d.label}
                </h2>
                {!offline && rows.length === 27 && (
                  <Button
                    onClick={() => post("jobs/" + id + "/replay?index=" + idx)}
                  >
                    受控复跑
                  </Button>
                )}
              </div>
              {d.replay?.map((v, i) => (
                <p key={i}>
                  {i === 0 ? "基线" : "候选"}复跑 · 最大分差 {v.max_error} ·
                  预测变化 {v.changed} 题
                </p>
              ))}
              <Chart d={d} />
              {!offline && samples.data?.provenance && (
                <details>
                  <summary>运行来源与校验摘要</summary>
                  {samples.data.provenance.map((v, k) => (
                    <p key={k}>
                      {k === 0 ? "基线" : "候选"} · {v.device} ·{" "}
                      {v.seconds.toFixed(1)} s<br />
                      权重修订 {v.revision}
                      <br />
                      分词器 {v.tokenizer}
                      <br />
                      题序与内容 {v.manifest}
                    </p>
                  ))}
                </details>
              )}
              <p>
                95% 区间 [{d.ci.map(pp).join(", ")}]　McNemar p ={" "}
                {d.p.toPrecision(4)}　Holm ={" "}
                {d.holm?.toPrecision(4) ?? "不适用"}
              </p>
              <p>
                ✓ 表示正确选项，●
                表示模型预测。按原始对数似然评分，数值越大越优。
              </p>
              <p>
                告警需同时满足变化 ≤ −1 pp、区间上界 &lt; 0、Holm p &lt;
                0.05。归一化变化 {pp(d.norm_delta)}，仍错但换选项{" "}
                {d.wrong_changed} 题。
              </p>
              {["", "A", "B", "C", "D"].map((g, i) => (
                <Button
                  key={g}
                  type={group === g ? "primary" : "default"}
                  onClick={() => go({ g, page: 0 })}
                >
                  {["全部", "均对", "对变错", "错变对", "均错"][i]}{" "}
                  {g ? d[g] : d.n}
                </Button>
              ))}
              <details>
                <summary>切片统计</summary>
                {d.slices.map((s) => (
                  <p key={s.name}>
                    <Button
                      disabled={offline}
                      onClick={() => go({ tag: s.name, page: 0 })}
                    >
                      {s.name}
                    </Button>{" "}
                    {s.n} 题　B {s.B}　C {s.C}　
                    {s.delta === null ? "仅计数" : pp(s.delta)}
                  </p>
                ))}
              </details>
            </section>
            <h2>
              {offline
                ? "自制示例 · 模拟分数，独立于上方真实统计"
                : "逐题复查 " + (samples.data?.total ?? "")}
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
                      <th>选项</th>
                      <th>基线</th>
                      <th>候选</th>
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
                  上一页
                </Button>
                <Button
                  disabled={(page + 1) * 10 >= samples.data?.total}
                  onClick={() => go({ page: page + 1 })}
                >
                  下一页
                </Button>
              </>
            )}
          </>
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
      <App />
    </QueryClientProvider>
  </ConfigProvider>,
);
