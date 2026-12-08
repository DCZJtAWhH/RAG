import { LosslessNumber, parse, stringify } from "lossless-json";
import { ApiError, request } from "./api";

const path = "/evaluation";

export interface EvaluationCase {
  case_id: string;
  query: string;
  category: string | null;
  tags: string[];
  expected_knowledge_ids: string[];
}

export interface EvaluationVersionSummary {
  id: number;
  version: number;
  created_at: string;
}

export interface EvaluationDataset {
  id: number;
  name: string;
  versions: EvaluationVersionSummary[];
}

export interface EvaluationVersion extends EvaluationVersionSummary {
  dataset_id: number;
  dataset_name: string;
  cases: EvaluationCase[];
}

export interface EvaluationRun {
  id: number;
  dataset_id: number;
  dataset_name: string;
  version: number;
  version_id: number;
  schemes: string[];
  status: "pending" | "processing" | "completed" | "completed_with_failures" | "failed";
  total_cases: number;
  completed_cases: number;
  failed_cases: number;
  error: string | null;
  created_at: string;
  finished_at: string | null;
  configuration: {
    models: Record<string, string>;
    top_k: Record<string, number>;
    code_version: string;
  };
}

export interface EvaluationMetric {
  value: number | null;
  sample_count: number;
}

export type EvaluationMetrics = Record<string, EvaluationMetric | undefined>;
export type EvaluationSchemes = Record<string, EvaluationMetrics>;

interface EvaluationReportScope {
  schemes: EvaluationSchemes;
  sample_case_ids?: Record<string, Record<string, string[] | undefined>>;
}

export interface EvaluationReport extends EvaluationReportScope {
  by_tag?: (EvaluationReportScope & { tag: string })[];
  out_of_corpus?: EvaluationCaseReport[];
}

export interface EvaluationParticipant {
  run_id: number;
  scheme: string;
}

export interface EvaluationComparisonResult {
  version_id: number;
  participants: { run: EvaluationRun; scheme: string; metrics: EvaluationMetrics }[];
  paired_case_ids: Record<string, string[] | undefined>;
}

export interface EvaluationHit {
  knowledge_id: string;
  rank: number;
  category: string;
  questions: string[];
  answer: string;
  rerank_score?: number | null;
}

export type EvaluationDiagnosticReason = "miss" | "state_filtered" | "category_mismatch" | "rerank_dropped" | "failed";

export interface EvaluationDiagnostic {
  reason: EvaluationDiagnosticReason;
  knowledge_id: string | null;
}

export interface EvaluationRecallCandidate {
  knowledge_id: string;
  rank: number;
  filter_reason?: "state_filtered" | "category_mismatch" | "missing_knowledge" | null;
}

export interface EvaluationFilteredCandidate {
  knowledge_id: string;
  rank: number;
  recall_rank: number;
  rerank_rank?: number | null;
  rerank_score?: number | null;
}

export interface EvaluationCaseResult {
  status: "pending" | "processing" | "succeeded" | "failed";
  outcome: "out_of_corpus" | "empty" | "hit" | "miss" | "failed" | null;
  error_stage: string | null;
  error_summary: string | null;
  results?: EvaluationHit[];
  timings_ms?: Record<string, number>;
  recall_candidates?: EvaluationRecallCandidate[];
  filtered_candidates?: EvaluationFilteredCandidate[];
  diagnostics?: EvaluationDiagnostic[];
}

export interface EvaluationCaseReport extends EvaluationCase {
  results: Record<string, EvaluationCaseResult>;
}

export const RUN_STATUSES: Record<EvaluationRun["status"], string> = {
  pending: "待执行",
  processing: "执行中",
  completed: "完成",
  completed_with_failures: "完成但有失败项",
  failed: "运行失败",
};

export const SCHEME_NAMES: Record<string, string> = {
  bm25: "BM25",
  dense: "向量",
  rrf: "RRF",
  rrf_rerank: "RRF + 精排",
};

function requestEvaluation<T>(url: string, options?: RequestInit) {
  return request<T>(url, options, async (response) => parse(await response.text(), (key, value) => {
    if (key === "knowledge_id" && value !== null) return String(value);
    if (key === "expected_knowledge_ids" && Array.isArray(value)) return value.map(String);
    return value;
  }, {
    // Retain integer text before JavaScript can round a knowledge ID.
    parseNumber(source) {
      const value = Number(source);
      return /^-?\d+$/.test(source) && !Number.isSafeInteger(value) ? source : value;
    },
  }));
}

export function listDatasets(signal?: AbortSignal) {
  return requestEvaluation<EvaluationDataset[]>(`${path}/datasets`, { signal });
}

export function importDataset(name: string, file: File) {
  const params = new URLSearchParams({ name });
  return requestEvaluation<EvaluationVersion>(`${path}/datasets/import?${params}`, {
    method: "POST",
    headers: { "Content-Type": "application/x-ndjson" },
    body: file,
  });
}

export function getVersion(datasetId: number, version: number, signal?: AbortSignal) {
  return requestEvaluation<EvaluationVersion>(`${path}/datasets/${datasetId}/versions/${version}`, { signal });
}

function post<T>(url: string, data: unknown, signal?: AbortSignal) {
  return requestEvaluation<T>(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: stringify(data),
    signal,
  });
}

export function saveVersion(datasetId: number, cases: EvaluationCase[]) {
  const payload = cases.map((item) => ({
    ...item,
    expected_knowledge_ids: item.expected_knowledge_ids.map((id) => {
      const digits = id.replace(/^0+(?=\d)/, "");
      return /^\d{1,19}$/.test(digits) ? new LosslessNumber(digits) : id;
    }),
  }));
  return post<EvaluationVersion>(`${path}/datasets/${datasetId}/versions`, { cases: payload });
}

export function createRun(versionId: number) {
  return post<EvaluationRun>(`${path}/runs`, { version_id: versionId });
}

export function listRuns(versionId: number, signal?: AbortSignal) {
  return requestEvaluation<EvaluationRun[]>(`${path}/runs?version_id=${versionId}`, { signal });
}

export function getRun(runId: number, signal?: AbortSignal) {
  return requestEvaluation<EvaluationRun>(`${path}/runs/${runId}`, { signal });
}

export function getReport(runId: number, signal?: AbortSignal) {
  return requestEvaluation<EvaluationReport>(`${path}/runs/${runId}/report`, { signal });
}

export function getCaseResults(runId: number, signal?: AbortSignal) {
  return requestEvaluation<EvaluationCaseReport[]>(`${path}/runs/${runId}/cases`, { signal });
}

export function compareEvaluation(participants: EvaluationParticipant[], signal?: AbortSignal) {
  return post<EvaluationComparisonResult>(`${path}/compare`, { participants }, signal);
}

export function evaluationMessage(error: unknown) {
  if (error instanceof ApiError) {
    const detail = error.detail;
    if (detail && typeof detail === "object" && "line" in detail && "message" in detail) {
      return `第 ${detail.line} 行：${detail.message}`;
    }
    if (Array.isArray(detail) && detail.every((item) => item?.case_id && "knowledge_id" in item)) {
      return detail.map(({ case_id, knowledge_id, reason }) =>
        `题目 ${case_id} 的知识 #${knowledge_id}${reason === "missing" ? "不存在" : "分类不符"}`
      ).join("。");
    }
    return error.message;
  }
  return "无法连接管理接口，请稍后重试。";
}
