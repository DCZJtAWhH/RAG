import { Tag } from "antd";
import { useState } from "react";
import { SCHEME_NAMES } from "./evaluationApi";
import type { EvaluationCaseReport, EvaluationCaseResult, EvaluationDiagnosticReason } from "./evaluationApi";

const outcomes: Record<NonNullable<EvaluationCaseResult["outcome"]>, string> = {
  out_of_corpus: "库外题",
  empty: "成功空结果",
  hit: "命中",
  miss: "成功未命中",
  failed: "执行失败",
};

const stageLabels: Record<string, string> = {
  embedding: "查询向量化",
  recall: "Milvus 召回",
  postgres: "回查知识",
  rerank: "精排",
  total: "总计",
};

const diagnosticLabels: Record<EvaluationDiagnosticReason, string> = {
  miss: "未命中",
  state_filtered: "状态过滤",
  category_mismatch: "分类异常",
  rerank_dropped: "精排掉出前 10",
  failed: "执行失败",
};

const filterReasonLabels = {
  state_filtered: "未建库",
  category_mismatch: "分类不符",
  missing_knowledge: "知识记录缺失",
};

function FusionTrace({ scheme, result, expected }: {
  scheme: string;
  result: EvaluationCaseResult;
  expected: ReadonlySet<number>;
}) {
  const candidates = result.recall_candidates;
  if (!candidates) return null;
  if (candidates.length === 0) return <p className="evaluation-meta">融合返回 0 条候选</p>;
  const reranked = scheme === "rrf_rerank";
  const filtered = new Map(result.filtered_candidates?.map((candidate) => [candidate.knowledge_id, candidate]));

  return (
    <details className="evaluation-trace">
      <summary>融合轨迹 · {candidates.length} 条</summary>
      {!result.filtered_candidates && <p className="evaluation-meta">候选回查尚未完成。</p>}
      <div className="evaluation-table-container">
        <table className="evaluation-table" aria-label={`${SCHEME_NAMES[scheme]} 融合轨迹`}>
          <thead>
            <tr>
              <th scope="col">知识 ID</th>
              <th scope="col">融合排名</th>
              <th scope="col">过滤后排名</th>
              {reranked && <><th scope="col">精排排名</th><th scope="col">精排分数</th></>}
              <th scope="col">过滤原因</th>
            </tr>
          </thead>
          <tbody>
            {candidates.map((candidate) => {
              const retained = filtered.get(candidate.knowledge_id);
              return (
                <tr key={candidate.knowledge_id}>
                  <th scope="row">
                    #{candidate.knowledge_id}{expected.has(candidate.knowledge_id) && <small>标注知识</small>}
                  </th>
                  <td>{candidate.rank}</td>
                  <td>{retained?.rank ?? "—"}</td>
                  {reranked && (
                    <>
                      <td>{retained?.rerank_rank ?? "—"}</td>
                      <td>{retained?.rerank_score?.toFixed(4) ?? "—"}</td>
                    </>
                  )}
                  <td>{candidate.filter_reason ? filterReasonLabels[candidate.filter_reason] : "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </details>
  );
}

function CaseResult({ scheme, result, expected }: {
  scheme: string;
  result: EvaluationCaseResult;
  expected: ReadonlySet<number>;
}) {
  const name = SCHEME_NAMES[scheme] ?? scheme;
  const outcome = result.outcome ? outcomes[result.outcome] : result.status === "processing" ? "执行中" : "待执行";
  const usesFusion = scheme === "rrf" || scheme === "rrf_rerank";
  const knowledgeDiagnostics = result.diagnostics?.filter(({ knowledge_id }) => knowledge_id !== null);
  const timings = Object.entries(stageLabels).flatMap(([stage, label]) => {
    const time = result.timings_ms?.[stage];
    return time === undefined ? [] : [`${label} ${time.toFixed(2)} ms`];
  });
  return (
    <section className="evaluation-case-result" aria-label={name}>
      <h4>{name} <Tag color={result.outcome === "failed" ? "red" : undefined}>{outcome}</Tag></h4>
      {result.status === "failed" && (
        <p>{[result.error_stage && (stageLabels[result.error_stage] ?? result.error_stage), result.error_summary].filter(Boolean).join(" · ")}</p>
      )}
      {knowledgeDiagnostics?.length ? (
        <ul className="evaluation-diagnostics">
          {knowledgeDiagnostics.map(({ reason, knowledge_id }) => {
            const absentFromFusion = reason === "miss" && usesFusion &&
              result.recall_candidates?.every((candidate) => candidate.knowledge_id !== knowledge_id);
            return (
              <li key={`${reason}-${knowledge_id}`}>
                {absentFromFusion ? "未进入融合候选" : diagnosticLabels[reason]} · 知识 #{knowledge_id}
              </li>
            );
          })}
        </ul>
      ) : null}
      {result.status === "succeeded" && (result.results?.length ? (
        <ol className="evaluation-hits">
          {result.results.map((hit) => (
            <li key={hit.knowledge_id}>
              <strong>第 {hit.rank} 名 · 知识 #{hit.knowledge_id} · {hit.category}</strong>
              {hit.rerank_score != null && <small>精排分数 {hit.rerank_score.toFixed(4)}</small>}
              <span>{hit.questions.join(" / ")}</span>
              <span>{hit.answer}</span>
            </li>
          ))}
        </ol>
      ) : <p>返回 0 条</p>)}
      {usesFusion && <FusionTrace scheme={scheme} result={result} expected={expected} />}
      {timings.length > 0 && <p className="evaluation-meta">阶段耗时 · {timings.join(" · ")}</p>}
    </section>
  );
}

function CaseDetails({ item }: { item: EvaluationCaseReport }) {
  const [expanded, setExpanded] = useState(false);
  const expected = new Set(item.expected_knowledge_ids);
  return (
    <details className="evaluation-case" onToggle={(event) => {
      if (event.target === event.currentTarget) setExpanded(event.currentTarget.open);
    }}>
      <summary>{item.case_id} · {item.query}</summary>
      {expanded && (
        <>
          <p className="evaluation-meta">
            分类 {item.category ?? "全部"} · 标签 {item.tags.join("、") || "—"} · 标注 {item.expected_knowledge_ids.join("、") || "库外题"}
          </p>
          {Object.entries(item.results).map(([scheme, result]) => (
            <CaseResult key={scheme} scheme={scheme} result={result} expected={expected} />
          ))}
        </>
      )}
    </details>
  );
}

export function EvaluationCaseResults({ cases, outOfCorpus }: {
  cases: EvaluationCaseReport[];
  outOfCorpus?: EvaluationCaseReport[];
}) {
  const [filter, setFilter] = useState("");
  const answered = cases.filter((item) => item.expected_knowledge_ids.length > 0);
  const unannotated = outOfCorpus ?? cases.filter((item) => item.expected_knowledge_ids.length === 0);
  const matching = (items: EvaluationCaseReport[]) => filter ? items.filter((item) =>
    Object.values(item.results).some((result) => {
      if (result.diagnostics) return result.diagnostics.some(({ reason }) => reason === filter);
      return result.outcome === filter || (filter === "miss" && result.outcome === "empty");
    })) : items;
  const matchingAnswered = matching(answered);
  const matchingOutside = matching(unannotated);
  const count = matchingAnswered.length + matchingOutside.length;

  return (
    <div className="evaluation-fields">
      <div className="evaluation-form">
        <div className="evaluation-field">
          <label htmlFor="evaluation-diagnostic-filter">筛选诊断</label>
          <select id="evaluation-diagnostic-filter" value={filter} onChange={(event) => setFilter(event.target.value)}>
            <option value="">全部诊断</option>
            {Object.entries(diagnosticLabels).map(([reason, label]) => <option key={reason} value={reason}>{label}</option>)}
          </select>
        </div>
        <span className="evaluation-meta" aria-live="polite">显示 {count} / {answered.length + unannotated.length} 题</span>
      </div>
      {matchingAnswered.map((item) => <CaseDetails key={item.case_id} item={item} />)}
      {matchingOutside.length > 0 && (
        <section className="evaluation-fields" aria-labelledby="evaluation-outside-title">
          <h4 id="evaluation-outside-title">库外题</h4>
          {matchingOutside.map((item) => <CaseDetails key={item.case_id} item={item} />)}
        </section>
      )}
      {count === 0 && <p className="evaluation-meta">没有符合条件的题目。</p>}
    </div>
  );
}
