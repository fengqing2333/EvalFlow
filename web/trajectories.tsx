import { useQuery } from "@tanstack/react-query";
import { Button } from "antd";
import { Pattern } from "./workbench";
import { useLang } from "./i18n";

export function Trajectories({ api, job, start, url, go, post }) {
  const { t } = useLang();
  const key = "jobs/" + job.id + "/";
  const code = url.get("code") || "",
    flag = url.get("flag") || "",
    category = url.get("category") || "",
    sample = url.get("sample") || "";
  const page = Number(url.get("tp")),
    saved = url.get("saved") === "1";
  const params = new URLSearchParams({
    start,
    code,
    flag,
    category,
    sample,
    page: String(page),
    saved: String(saved),
  });
  const path = key + "trajectories?" + params;
  const result = useQuery({ queryKey: [path], queryFn: () => api(path) });
  const d = result.data;
  const filter = (patch) => go({ tp: 0, sample: "", ...patch });
  const stages = job.runs.slice(start, start + 3);
  if (!d)
    return (
      <p>
        {result.error
          ? t(
              "无法校验三阶段数据，请核对清单、分片与运行协议。",
              "Cannot validate the three-stage data. Check the sample list, shards and run protocol.",
            )
          : t("正在校验阶段与逐题证据…", "Validating stages and per-item evidence…")}
      </p>
    );
  const control = (kind) =>
    post(key + "controls", {
      key: crypto.randomUUID(),
      start,
      kind,
      samples: d.reviews,
    });
  return (
    <>
      <section>
        <h2>{t("三阶段轨迹", "Three-stage trajectories")}</h2>
        <p>
          {stages.map((r) => r[1]).join("　→　")}　·
          {t("原始得分准确率", "raw-score accuracy")}
        </p>
        <Pattern summary={d} code={code} filter={(v) => filter({ code: v })} />
        <p>
          {t(
            "小分差表示前两名得分相差大于 0 且不超过 0.05。轨迹描述预测变化，无法单独证明发生了知识遗忘。",
            "A small gap means the top two scores differ by more than 0 and at most 0.05. Trajectories describe prediction changes and cannot by themselves prove knowledge forgetting.",
          )}
        </p>
        <select
          aria-label={t("诊断标记", "Diagnostic tags")}
          value={flag}
          onChange={(e) => filter({ flag: e.target.value })}
        >
          <option value="">{t("全部标记", "All tags")}</option>
          {Object.keys(d.flags).map((f) => (
            <option key={f} value={f}>
              {f} · {d.flags[f]}
            </option>
          ))}
        </select>

        {d.categories.length > 1 && (
          <select
            value={category}
            onChange={(e) => filter({ category: e.target.value })}
          >
            <option value="">{t("全部类别", "All categories")}</option>
            {d.categories.map((c) => (
              <option key={c.name}>{c.name}</option>
            ))}
          </select>
        )}
        <Button
          type={saved ? "primary" : "default"}
          onClick={() => filter({ saved: saved ? 0 : 1 })}
        >
          {t("仅收藏", "Saved only")} · {d.reviews.length}
        </Button>
        <Button
          onClick={() => filter({ code: "", flag: "", category: "", saved: 0 })}
        >
          {t("清除筛选", "Clear filters")}
        </Button>
        {d.reviews.length > 0 && (
          <div className="shelf">
            <b>
              {t("复查清单 · ", "Review list · ")}
              {d.reviews.length} {t("题 × 3 阶段", "items × 3 stages")}
            </b>
            <p>
              {t(
                "按原顺序创建独立任务。只比较同协议的样本，历史实验先重新建立 FP16 基线。",
                "Creates standalone tasks in the original order. Only same-protocol samples are compared; rebuild the FP16 baseline for legacy experiments first.",
              )}
            </p>
            <Button onClick={() => control("baseline")}>
              {t("建立新基线", "New baseline")}
            </Button>
            {job.config && (
              <Button onClick={() => control("repeat")}>
                {t("同条件复跑", "Same-condition rerun")}
              </Button>
            )}
            {job.config?.dtype === "float16" && stages[0][0] === "410m" && (
              <Button onClick={() => control("precision")}>
                {t("对照 FP32", "Compare FP32")}
              </Button>
            )}
          </div>
        )}
      </section>
      <h2>
        {t("匹配", "Matching")} {d.total} {t("道题", "items")}
        {sample && (
          <Button onClick={() => go({ sample: "" })}>{t("返回列表", "Back to list")}</Button>
        )}
      </h2>
      {d.rows.map((r) => {
        const a = r.stages[0],
          selected = d.reviews.includes(a.id);
        return (
          <section key={a.id}>
            <div className="line">
              <button className="link" onClick={() => filter({ sample: a.id })}>
                {a.id} ↗
              </button>
              <span>
                {r.code}　{r.category}　{r.flags.join(" · ")}
              </span>
              <Button
                onClick={() =>
                  post(
                    key + "reviews",
                    { start, sample: a.id, selected: !selected },
                    () => result.refetch(),
                  )
                }
              >
                {selected ? t("取消收藏", "Unsave") : t("收藏复查", "Save for review")}
              </Button>
            </div>
            <h3>{a.prompt}</h3>
            <p>
              {t("题干", "Prompt")} {a.prompt.length} {t("字符　选项共", " chars　choices total ")}
              {a.choices.join("").length} {t("字符　✓ 正解　● 预测　○ 归一化预测", " chars　✓ gold　● prediction　○ normalized")}
            </p>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>{t("选项", "Choice")}</th>
                    {stages.map((s) => (
                      <th key={s[1]}>{s[1]}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {a.choices.map((choice, i) => (
                    <tr key={i}>
                      <td>
                        {i === a.gold ? "✓ " : ""}
                        {choice}
                      </td>
                      {r.stages.map((v, k) => (
                        <td key={k}>
                          {v.prediction === i ? "● " : ""}
                          {v.norm_prediction === i ? "○ " : ""}
                          {v.raw[i][0].toFixed(5)}
                        </td>
                      ))}
                    </tr>
                  ))}
                  <tr>
                    <th>{t("前两名分差", "Top-two gap")}</th>
                    {r.gaps.map((g, i) => (
                      <td key={i}>{g.toFixed(5)}</td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
            {r.annotation && (
              <details>
                <summary>{t("中文解析与来源", "Explanation and source")}</summary>
                <p>{r.annotation.explanation}</p>
                {r.annotation.source} · {r.annotation.license} ·{" "}
                {r.annotation.difficulty} · {r.annotation.review_method}
              </details>
            )}
          </section>
        );
      })}
      <Button disabled={!page} onClick={() => go({ tp: page - 1 })}>
        {t("上一页", "Previous")}
      </Button>
      <Button
        disabled={(page + 1) * 10 >= d.total}
        onClick={() => go({ tp: page + 1 })}
      >
        {t("下一页", "Next")}
      </Button>
    </>
  );
}
