import { Alert, Button, Tag } from "antd";
import { useEffect, useState } from "react";
import { EvaluationCaseResults } from "./EvaluationCaseResults";
import {
  createRun,
  evaluationMessage,
  getCaseResults,
  getReport,
  getRun,
  listRuns,
  RUN_STATUSES,
  SCHEME_NAMES,
} from "./evaluationApi";
import type {
  EvaluationCaseReport,
  EvaluationMetric,
  EvaluationReport,
  EvaluationRun,
} from "./evaluationApi";

const metrics = [
  ["hit_at_10", "Hit@10"],
  ["recall_at_10", "Recall@10"],
  ["mrr_at_10", "MRR@10"],
  ["fusion_recall_at_50", "融合 Recall@50"],
  ["p95_ms", "检索 P95"],
  ["error_rate", "执行错误率"],
] as const;

interface Details {
  report: EvaluationReport;
  cases: EvaluationCaseReport[];
}

const runDate = new Intl.DateTimeFormat("zh-CN", { dateStyle: "short", timeStyle: "short" });
function metricText(key: string, metric: EvaluationMetric) {
  if (metric.value === null) return "无可计算样本";
  if (key === "p95_ms") return `${metric.value.toFixed(2)} ms`;
  if (key === "mrr_at_10") return metric.value.toFixed(3);
  return `${(metric.value * 100).toFixed(1)}%`;
}

function SchemeMetrics({ schemes }: EvaluationReport) {
  const rows = Object.entries(schemes);
  const columns = metrics.filter(([key]) => rows.some(([, values]) => values[key] !== undefined));
  return (
    <div className="evaluation-table-container">
      <table className="evaluation-table" aria-label="方案指标">
        <thead><tr><th>方案</th>{columns.map(([key, label]) => <th key={key}>{label}</th>)}</tr></thead>
        <tbody>
          {rows.map(([scheme, values]) => (
            <tr key={scheme}>
              <th scope="row">{SCHEME_NAMES[scheme] ?? scheme}</th>
              {columns.map(([key]) => {
                const metric = values[key];
                return (
                  <td key={key}>
                    {metric ? <><span>{metricText(key, metric)}</span><small>有效样本 {metric.sample_count} 题</small></> : "—"}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function EvaluationRunReport({ initial }: { initial: EvaluationRun }) {
  const runId = initial.id;
  const [run, setRun] = useState(initial);
  const [details, setDetails] = useState<Details>();
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    let poll: number | undefined;
    async function refresh() {
      try {
        const refreshed = await getRun(runId, controller.signal);
        if (controller.signal.aborted) return;
        setRun(refreshed);
        setError("");
        if (refreshed.status === "pending" || refreshed.status === "processing") {
          poll = window.setTimeout(refresh, 1000);
          return;
        }
        const [report, cases] = await Promise.all([
          getReport(runId, controller.signal),
          getCaseResults(runId, controller.signal),
        ]);
        if (controller.signal.aborted) return;
        setDetails({ report, cases });
      } catch (failure) {
        if (!controller.signal.aborted) {
          setError(evaluationMessage(failure));
          poll = window.setTimeout(refresh, 3000);
        }
      }
    }
    void refresh();
    return () => {
      controller.abort();
      window.clearTimeout(poll);
    };
  }, [runId]);

  const active = run.status === "pending" || run.status === "processing";
  return (
    <div className="evaluation-fields">
      {error && <Alert type="error" title={error} showIcon />}
      {run.error && <Alert type="error" title={run.error} showIcon />}
      <div className="evaluation-fields" aria-live="polite">
        <div className="evaluation-actions">
          <Tag color={run.status === "completed" ? "green" : run.status === "failed" ? "red" : undefined}>
            {RUN_STATUSES[run.status]}
          </Tag>
          <span>已完成 {run.completed_cases} / {run.total_cases} 题 · 失败 {run.failed_cases} 题</span>
        </div>
        <progress value={run.completed_cases} max={run.total_cases} aria-label="评测进度" />
      </div>
      <dl className="record-detail">
        <dt>题集版本</dt><dd>{run.dataset_name} · 版本 {run.version}</dd>
        <dt>模型</dt><dd>{Object.values(run.configuration.models).join("、")}</dd>
        <dt>Top-K</dt><dd>{Object.entries(run.configuration.top_k).map(([stage, count]) => `${stage} ${count}`).join(" · ")}</dd>
        <dt>代码版本</dt><dd>{run.configuration.code_version}</dd>
      </dl>
      {details ? (
        <>
          <SchemeMetrics schemes={details.report.schemes} />
          <h3>逐题结果</h3>
          <EvaluationCaseResults cases={details.cases} />
        </>
      ) : <p role="status">{active ? "评测结束后生成报告。" : "正在加载报告…"}</p>}
    </div>
  );
}

export function EvaluationRuns({ versionId, disabled }: { versionId: number; disabled: boolean }) {
  const [runs, setRuns] = useState<EvaluationRun[]>([]);
  const [selected, setSelected] = useState<number>();
  const [loading, setLoading] = useState(true);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState("");
  const activeRun = runs.find(({ id }) => id === selected);

  useEffect(() => {
    const controller = new AbortController();
    listRuns(versionId, controller.signal)
      .then((records) => {
        if (controller.signal.aborted) return;
        setRuns(records);
        setSelected(records[0]?.id);
      })
      .catch((failure: unknown) => {
        if (!controller.signal.aborted) setError(evaluationMessage(failure));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [versionId]);

  async function start() {
    setCreating(true);
    setError("");
    try {
      const run = await createRun(versionId);
      setRuns((records) => [run, ...records]);
      setSelected(run.id);
    } catch (failure) {
      setError(evaluationMessage(failure));
    } finally {
      setCreating(false);
    }
  }

  return (
    <section className="work-panel evaluation-panel" aria-labelledby="evaluation-runs-title">
      <h2 id="evaluation-runs-title">评测运行</h2>
      <div className="evaluation-form">
        {runs.length > 0 && (
          <div className="evaluation-field">
            <label htmlFor="evaluation-run">运行记录</label>
            <select id="evaluation-run" value={selected} onChange={(event) => setSelected(Number(event.target.value))}>
              {runs.map((run) => (
                <option value={run.id} key={run.id}>#{run.id} · {runDate.format(new Date(run.created_at))}</option>
              ))}
            </select>
          </div>
        )}
        <Button type="primary" disabled={disabled || loading} loading={creating} onClick={start}>发起评测</Button>
      </div>
      <p className="evaluation-meta">评测使用所选题集版本的已保存题目。</p>
      {error && <Alert className="page-alert" type="error" title={error} showIcon />}
      {activeRun ? <EvaluationRunReport key={activeRun.id} initial={activeRun} /> : (
        <p role="status">{loading ? "正在加载运行…" : "暂无评测运行"}</p>
      )}
    </section>
  );
}
