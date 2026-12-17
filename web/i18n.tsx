import {
  createContext,
  useContext,
  useState,
  type ReactNode,
} from "react";
import { Button, Dropdown } from "antd";
import { GlobalOutlined } from "@ant-design/icons";

type Lang = "zh" | "en";
type Any = Record<string, any>;
type Ctx = {
  lang: Lang;
  t: (zh: string, en: string) => string;
  setLang: (l: Lang) => void;
};
const Ctx = createContext<Ctx>({
  lang: "zh",
  t: (zh) => zh,
  setLang: () => {},
});

export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, set] = useState<Lang>(
    () => (localStorage.getItem("evalflow-lang") as Lang) || "zh",
  );
  const setLang = (l: Lang) => {
    set(l);
    localStorage.setItem("evalflow-lang", l);
  };
  const t = (zh: string, en: string) => (lang === "en" ? en : zh);
  return <Ctx.Provider value={{ lang, t, setLang }}>{children}</Ctx.Provider>;
}

export const useLang = () => useContext(Ctx);

export function LangToggle() {
  const { lang, setLang } = useLang();
  return (
    <Dropdown
      menu={{
        items: [
          { key: "zh", label: "简体中文" },
          { key: "en", label: "English" },
        ],
        selectable: true,
        selectedKeys: [lang],
        onClick: ({ key }) => setLang(key as Lang),
      }}
    >
      <Button
        size="small"
        icon={<GlobalOutlined />}
        title={lang === "zh" ? "切换语言" : "Switch language"}
      >
        {lang === "zh" ? "中文" : "English"}
      </Button>
    </Dropdown>
  );
}

const viewsEn: Any = {
  实验总览: "Overview",
  资源管理: "Resources",
  新建评测: "New Run",
  运行中心: "Run Center",
  对照分析: "Comparison",
  变化轨迹: "Trajectories",
  实验报告: "Report",
};
export function useViews() {
  const { lang } = useLang();
  return (v: string) => (lang === "en" ? viewsEn[v] || v : v);
}

export const namesZh: Any = {
  experiment: "自定义",
  pilot: "试跑",
  formal: "正式矩阵",
  baseline: "新基线",
  repeat: "同条件复跑",
  precision: "精度对照",
  replay: "受控复跑",
};
const namesEn: Any = {
  experiment: "Custom",
  pilot: "Pilot",
  formal: "Formal matrix",
  baseline: "New baseline",
  repeat: "Same-condition rerun",
  precision: "Precision check",
  replay: "Controlled replay",
};
export function useNames() {
  const { lang } = useLang();
  return lang === "en" ? namesEn : namesZh;
}

export const phasesZh: Any = {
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
const phasesEn: Any = {
  working: "Executing",
  idle: "Idle",
  recovering: "Recovering",
  unresponsive: "Locked, heartbeat stale",
  offline: "Offline",
  waiting_gpu: "Waiting for GPU",
  checking: "Verifying data and weights",
  loading: "Loading model",
  inference: "Running inference",
  validating: "Final validation",
};
export function usePhases() {
  const { lang } = useLang();
  return lang === "en" ? phasesEn : phasesZh;
}

export const statusesZh: Any = {
  running: "运行中",
  queued: "排队",
  complete: "已完成",
  validating: "校验中",
  failed: "失败",
  stopped: "已停止",
  stopping: "正在停止",
  interrupted: "已中断",
};
const statusesEn: Any = {
  running: "Running",
  queued: "Queued",
  complete: "Completed",
  validating: "Validating",
  failed: "Failed",
  stopped: "Stopped",
  stopping: "Stopping",
  interrupted: "Interrupted",
};
export function useStatuses() {
  const { lang } = useLang();
  return lang === "en" ? statusesEn : statusesZh;
}

export const codesZh: Any = {
  "111": "始终正确",
  "000": "始终错误",
  "011": "中期起正确",
  "001": "仅晚期正确",
  "100": "中期起错误",
  "110": "晚期答错",
  "101": "中期错后恢复",
  "010": "仅中期正确",
};
const codesEn: Any = {
  "111": "Always right",
  "000": "Always wrong",
  "011": "Right from mid",
  "001": "Only late",
  "100": "Wrong from mid",
  "110": "Wrong late",
  "101": "Recovered at mid",
  "010": "Only mid",
};
export function useCodes() {
  const { lang } = useLang();
  return lang === "en" ? codesEn : codesZh;
}

// 服务端产出、进入报告的固定字段（结果标签、切片名）在此翻译，协议本身不改。
const termsEn: Any = {
  退化告警: "Degradation alert",
  下降待观察: "Decline, watch",
  未见整体下降: "No overall decline",
  探索对照: "Exploratory pair",
  单模型摘要: "Single-model summary",
  题干: "Prompt",
  选项: "Choices",
  分差: "Score gap",
  归一化翻转: "Norm flip",
  归一化稳定: "Norm stable",
};
export function useTerm() {
  const { lang } = useLang();
  return (s: string) => {
    if (lang !== "en") return s;
    if (termsEn[s]) return termsEn[s];
    const i = s.lastIndexOf(" Q");
    if (i > 0 && termsEn[s.slice(0, i)]) return termsEn[s.slice(0, i)] + s.slice(i);
    return s;
  };
}

export function useStamp() {
  const { lang } = useLang();
  return (seconds?: number) =>
    seconds
      ? new Date(seconds * 1000).toLocaleString(
          lang === "zh" ? "zh-CN" : "en-US",
        )
      : "—";
}
