import { Alert, Button } from "antd";
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  evaluationRunLabel,
  EvaluationMetricValue,
  EvaluationRunConfiguration,
  EvaluationSampleCases,
  METRIC_COLUMNS,
} from "./EvaluationReportDetails";
import { compareEvaluation, evaluationMessage, SCHEME_NAMES } from "./evaluationApi";
import type { EvaluationComparisonResult, EvaluationParticipant, EvaluationRun } from "./evaluationApi";

function participantKey({ run_id, scheme }: EvaluationParticipant) {
  return `${run_id}:${scheme}`;
}

function initialSelection(options: EvaluationParticipant[], currentRunId: number) {
  const first = options.find(({ run_id }) => run_id === currentRunId);
  if (!first) return [];
  const historical = options.find(({ run_id, scheme }) => run_id !== currentRunId && scheme === first.scheme);
  const second = historical ?? options.find((item) => item !== first);
  return second ? [first, second] : [first];
}

function ComparisonReport({ result }: { result: EvaluationComparisonResult }) {
  const { participants, paired_case_ids } = result;
  const metricRows = METRIC_COLUMNS.filter(([key]) => participants.some(({ metrics }) => metrics[key] !== undefined));
  const comparedRuns = [...new Map(participants.map(({ run }) => [run.id, run])).values()];
  return (
    <div className="evaluation-fields">
      <p className="evaluation-meta">质量与耗时使用共同成功且适用的题目。执行错误率按各方已结束的结果计算。</p>
      <div className="evaluation-table-container">
        <table className="evaluation-table" aria-label="对比指标">
          <thead>
            <tr>
              <th scope="col">指标</th>
              {participants.map(({ run, scheme }) => (
                <th scope="col" key={participantKey({ run_id: run.id, scheme })}>#{run.id} · {SCHEME_NAMES[scheme] ?? scheme}</th>
              ))}
              <th scope="col">共同样本</th>
            </tr>
          </thead>
          <tbody>
            {metricRows.map(([key, label]) => {
              const cases = paired_case_ids[key];
              return (
                <tr key={key}>
                  <th scope="row">{label}</th>
                  {participants.map(({ run, scheme, metrics }) => (
                    <td key={participantKey({ run_id: run.id, scheme })}>
                      <EvaluationMetricValue metricKey={key} metric={metrics[key]} showSamples={cases === undefined} />
                    </td>
                  ))}
                  <td>
                    {cases === undefined ? "各方独立统计" : cases.length === 0 ? "0 题" : (
                      <EvaluationSampleCases cases={cases} label={`${cases.length} 题`} />
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <section className="evaluation-fields" aria-labelledby="evaluation-comparison-configurations">
        <h4 id="evaluation-comparison-configurations">对比运行配置</h4>
        <div className="evaluation-comparison-configs">
          {comparedRuns.map((run) => (
            <article key={run.id}>
              <h5>运行 {evaluationRunLabel(run)}</h5>
              <EvaluationRunConfiguration run={run} />
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}

export function EvaluationComparison({ currentRun, runs }: { currentRun: EvaluationRun; runs: EvaluationRun[] }) {
  const runById = new Map(runs.filter(({ version_id }) => version_id === currentRun.version_id).map((run) => [run.id, run]));
  runById.set(currentRun.id, currentRun);
  const sameVersion = [...runById.values()];
  const options = sameVersion.flatMap((run) => run.schemes.map((scheme) => ({ run_id: run.id, scheme })));
  const [selection, setSelection] = useState(() => initialSelection(options, currentRun.id));
  const [result, setResult] = useState<EvaluationComparisonResult>();
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);

  const selectedKeys = new Set(selection.map(participantKey));
  const duplicate = selectedKeys.size !== selection.length;
  const next = options.find((option) => !selectedKeys.has(participantKey(option)));

  function update(items: EvaluationParticipant[]) {
    setSelection(items);
    setResult(undefined);
    setError("");
  }

  function replace(index: number, participant: EvaluationParticipant) {
    update(selection.map((item, position) => position === index ? participant : item));
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (selection.length < 2 || duplicate || loading) return;
    const controller = new AbortController();
    request.current = controller;
    setLoading(true);
    setResult(undefined);
    setError("");
    try {
      const comparison = await compareEvaluation(selection, controller.signal);
      if (!controller.signal.aborted) setResult(comparison);
    } catch (failure) {
      if (!controller.signal.aborted) setError(evaluationMessage(failure));
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }

  return (
    <section className="evaluation-comparison" aria-labelledby="evaluation-comparison-title">
      <details>
        <summary id="evaluation-comparison-title">方案与历史运行对比</summary>
        {options.length < 2 ? <p>此题集版本需要至少两个运行方案才能对比。</p> : (
          <form className="evaluation-fields" onSubmit={submit}>
            {selection.map((choice, index) => {
              const run = runById.get(choice.run_id);
              const field = `evaluation-compare-${index}`;
              return (
                <fieldset className="evaluation-comparison-choice" key={index} disabled={loading}>
                  <legend>对比项 {index + 1}</legend>
                  <div className="evaluation-form">
                    <div className="evaluation-field">
                      <label htmlFor={`${field}-run`}>运行</label>
                      <select id={`${field}-run`} value={choice.run_id} onChange={(event) => {
                        const chosen = runById.get(Number(event.target.value));
                        if (!chosen) return;
                        replace(index, {
                          run_id: chosen.id,
                          scheme: chosen.schemes.includes(choice.scheme) ? choice.scheme : chosen.schemes[0],
                        });
                      }}>
                        {sameVersion.map((run) => <option value={run.id} key={run.id}>{evaluationRunLabel(run)}</option>)}
                      </select>
                    </div>
                    <div className="evaluation-field">
                      <label htmlFor={`${field}-scheme`}>方案</label>
                      <select id={`${field}-scheme`} value={choice.scheme} onChange={(event) =>
                        replace(index, { run_id: choice.run_id, scheme: event.target.value })}>
                        {run?.schemes.map((scheme) => <option key={scheme} value={scheme}>{SCHEME_NAMES[scheme] ?? scheme}</option>)}
                      </select>
                    </div>
                    {selection.length > 2 && (
                      <Button aria-label={`移除对比项 ${index + 1}`} onClick={() =>
                        update(selection.filter((_, position) => position !== index))}>移除</Button>
                    )}
                  </div>
                </fieldset>
              );
            })}
            {duplicate && <p className="evaluation-meta" role="status">请选择不同的运行和方案组合。</p>}
            <div className="evaluation-actions">
              {next && <Button disabled={loading} onClick={() => update([...selection, next])}>添加对比项</Button>}
              <Button type="primary" htmlType="submit" loading={loading} disabled={duplicate}>开始对比</Button>
            </div>
          </form>
        )}
        {error && <Alert type="error" title={error} showIcon />}
        {result && <ComparisonReport result={result} />}
      </details>
    </section>
  );
}
