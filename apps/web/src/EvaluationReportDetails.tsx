import { useState } from "react";
import { SCHEME_NAMES } from "./evaluationApi";
import type { EvaluationMetric, EvaluationReport, EvaluationRun } from "./evaluationApi";

export const METRIC_COLUMNS = [
  ["hit_at_10", "Hit@10"],
  ["recall_at_10", "Recall@10"],
  ["mrr_at_10", "MRR@10"],
  ["fusion_recall_at_50", "融合 Recall@50"],
  ["p95_ms", "检索 P95"],
  ["error_rate", "执行错误率"],
] as const;

const runDate = new Intl.DateTimeFormat("zh-CN", { dateStyle: "short", timeStyle: "short" });

export function evaluationRunLabel(run: EvaluationRun) {
  return `#${run.id} · ${runDate.format(new Date(run.created_at))}`;
}

function metricText(key: string, metric: EvaluationMetric) {
  if (metric.value === null) return "无可计算样本";
  if (key === "p95_ms") return `${metric.value.toFixed(2)} ms`;
  if (key === "mrr_at_10") return metric.value.toFixed(3);
  return `${(metric.value * 100).toFixed(1)}%`;
}

export function EvaluationSampleCases({ cases, label }: { cases: string[]; label: string }) {
  return (
    <details className="evaluation-samples">
      <summary>{label}</summary>
      <ul>{cases.map((id) => <li key={id}>{id}</li>)}</ul>
    </details>
  );
}

export function EvaluationMetricValue({ metricKey, metric, sampleIds, showSamples = true }: {
  metricKey: string;
  metric?: EvaluationMetric;
  sampleIds?: string[];
  showSamples?: boolean;
}) {
  if (!metric) return <>—</>;
  const sampleLabel = `有效样本 ${metric.sample_count} 题`;
  return (
    <>
      <span>{metricText(metricKey, metric)}</span>
      {showSamples && (sampleIds?.length ? <EvaluationSampleCases cases={sampleIds} label={sampleLabel} /> : <small>{sampleLabel}</small>)}
    </>
  );
}

export function EvaluationRunConfiguration({ run }: { run: EvaluationRun }) {
  return (
    <dl className="record-detail">
      <dt>题集版本</dt><dd>{run.dataset_name} · 版本 {run.version}</dd>
      <dt>模型</dt><dd>{Object.values(run.configuration.models).join("、")}</dd>
      <dt>Top-K</dt><dd>{Object.entries(run.configuration.top_k).map(([stage, count]) => `${stage} ${count}`).join(" · ")}</dd>
      <dt>代码版本</dt><dd>{run.configuration.code_version}</dd>
    </dl>
  );
}

export function EvaluationSchemeMetrics({ report }: { report: EvaluationReport }) {
  const [scope, setScope] = useState(0);
  const tags = report.by_tag ?? [];
  const selected = tags[scope - 1] ?? report;
  const rows = Object.entries(selected.schemes);
  const columns = METRIC_COLUMNS.filter(([key]) => rows.some(([, values]) => values[key] !== undefined));
  return (
    <>
      {tags.length > 0 && (
        <div className="evaluation-form">
          <div className="evaluation-field">
            <label htmlFor="evaluation-report-scope">指标范围</label>
            <select id="evaluation-report-scope" value={scope} onChange={(event) => setScope(Number(event.target.value))}>
              <option value={0}>全题集</option>
              {tags.map(({ tag }, index) => <option key={tag} value={index + 1}>标签：{tag}</option>)}
            </select>
          </div>
        </div>
      )}
      <div className="evaluation-table-container">
        <table className="evaluation-table" aria-label="方案指标">
          <thead><tr><th>方案</th>{columns.map(([key, label]) => <th key={key}>{label}</th>)}</tr></thead>
          <tbody key={scope}>
            {rows.map(([scheme, values]) => (
              <tr key={scheme}>
                <th scope="row">{SCHEME_NAMES[scheme] ?? scheme}</th>
                {columns.map(([key]) => (
                  <td key={key}>
                    <EvaluationMetricValue metricKey={key} metric={values[key]} sampleIds={selected.sample_case_ids?.[scheme]?.[key]} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
